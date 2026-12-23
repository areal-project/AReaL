"""Unit tests for pipeline-parallel weight sync with vLLM and SGLang.

The per-PP-rank weight-sync path (one NCCL group per inference PP stage) is
specific to SGLang. Archon and Megatron require matching PP sizes for this
path, while FSDP rank zero sends weights to every SGLang stage.
vLLM joins one flat group per training head spanning every inference worker, so a
Megatron/Archon actor may train with a different PP size than a vLLM rollout
(e.g. ``megatron:d1p4t2`` + ``vllm:d1p2t4``).

These tests lock in that behavior:

  1. ``VLLMBackend`` builds a single flat group regardless of its own PP size
     (no ``pp_rank`` in the payload, ``world_size`` counts all workers).
  2. Archon initializes and broadcasts to a flat group for vLLM with either
     matching or differing training and inference PP sizes.
  3. The same dispatcher still enforces the 1:1 mapping for SGLang PP>1, so the
     SGLang guarantees are unchanged.
  4. FSDP initializes and broadcasts to one flat group for vLLM and one group
     per inference stage for SGLang PP>1.

Runs without GPUs or a live inference server.
"""

from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
import torch.distributed as dist

from areal.api.alloc_mode import ModelAllocation
from areal.api.io_struct import ParamSpec, WeightUpdateMeta
from areal.infra.platforms.cpu import CpuPlatform

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_meta(backend, tp=1, pp=1, dp=1, group_name="update_weight_group_0"):
    """Build a WeightUpdateMeta whose rollout allocation uses ``backend``."""
    meta = WeightUpdateMeta(type="xccl")
    meta.gen_allocation = ModelAllocation.from_str(f"{backend}:d{dp}p{pp}t{tp}")
    meta.nccl_master_address = "127.0.0.1"
    meta.nccl_master_port = 12345
    meta.nccl_group_name = group_name
    return meta


def _mock_weight_sync(monkeypatch, module, engine, rank=0):
    """Keep the real bucketing code and replace rendezvous, RPCs and collectives."""
    groups = {}

    def init_group(
        *, group_name: str, rank: int, world_size: int, **kwargs
    ) -> dist.ProcessGroup:
        assert rank == 0
        group = dist.ProcessGroup(rank, world_size)
        groups[group_name] = group
        return group

    monkeypatch.setenv("TORCHELASTIC_USE_AGENT_STORE", "True")
    monkeypatch.setattr(module, "gethostip", lambda: "127.0.0.1")
    monkeypatch.setattr(module, "find_free_ports", lambda n: [40000 + len(groups)])
    monkeypatch.setattr(module, "init_custom_process_group", init_group)
    monkeypatch.setattr(module, "current_platform", CpuPlatform())
    fake_dist = Mock(spec=dist)
    fake_dist.get_rank.return_value = rank
    monkeypatch.setattr(module, "dist", fake_dist)
    engine.rollout_engine = Mock()
    engine.model = torch.nn.Linear(2, 1, bias=False, device="cpu", dtype=torch.float32)
    return groups, fake_dist.broadcast


def _assert_weight_broadcasts(engine, groups, broadcast, *, async_op):
    """Each group must receive both the parameter metadata and the actual weight."""
    init = engine.rollout_engine.init_weights_update_group
    update = engine.rollout_engine.update_weights_from_distributed
    assert [c.args[0].nccl_group_name for c in init.call_args_list] == list(groups)
    assert [c.args[0].nccl_group_name for c in update.call_args_list] == list(groups)
    assert broadcast.call_count == len(groups)
    for rpc, send in zip(update.call_args_list, broadcast.call_args_list, strict=True):
        meta, specs = rpc.args
        assert specs == [ParamSpec(name="weight", shape=(1, 2), dtype="float32")]
        assert send.kwargs == {
            "src": 0,
            "group": groups[meta.nccl_group_name],
            "async_op": async_op,
        }
        torch.testing.assert_close(send.args[0], engine.model.weight, rtol=0, atol=0)


# ===================================================================== #
#  vLLM rollout backend: single flat group regardless of PP             #
# ===================================================================== #


class TestVLLMBackendFlatGroup:
    """vLLM joins one group spanning all inference workers; its internal PP is
    just more flat workers and never appears as a per-PP group."""

    def test_pp2_single_flat_group_server0(self):
        from areal.engine.vllm_remote import VLLMBackend

        meta = _make_meta("vllm", tp=4, pp=2, dp=1)
        req = VLLMBackend().build_init_weights_group_request("addr", 0, meta)
        # world_size = dp*tp*pp + 1 = 1*4*2 + 1 = 9 (all workers + trainer)
        assert req.payload["world_size"] == 9
        # rank_offset = 1 + server_idx * tp * pp = 1 + 0 = 1
        assert req.payload["rank_offset"] == 1
        # vLLM has no per-PP path: pp_rank must never be emitted.
        assert "pp_rank" not in req.payload

    def test_pp2_flat_group_server_offset(self):
        from areal.engine.vllm_remote import VLLMBackend

        meta = _make_meta("vllm", tp=4, pp=2, dp=2)
        req = VLLMBackend().build_init_weights_group_request("addr", 1, meta)
        # world_size = 2*4*2 + 1 = 17
        assert req.payload["world_size"] == 17
        # rank_offset = 1 + server_idx * tp * pp = 1 + 1*8 = 9
        assert req.payload["rank_offset"] == 9
        assert "pp_rank" not in req.payload


# ===================================================================== #
#  Archon dispatcher: backend-gated routing                             #
# ===================================================================== #


class _FakeParallelDims:
    def __init__(self, pp):
        self.pp = pp


class _FakeEngine:
    """Minimal ArchonEngine stand-in for the weight-sync dispatcher."""

    def __init__(self, train_pp_size, train_pp_rank=0, is_head=False):
        self.parallel_dims = _FakeParallelDims(pp=train_pp_size)
        self._pp_rank = train_pp_rank
        self._is_head = is_head
        self.engine_lock = nullcontext()
        self.cpu_group = object()
        self.state_dict_adapter = None
        self.logger = Mock()

    def is_pipeline_parallel_head(self):
        return self._is_head

    def _get_model_name_parameters(self):
        return self.model.named_parameters()

    @property
    def pipeline_parallel_rank(self):
        return self._pp_rank


class TestArchonDispatcherBackendRouting:
    """``init_weight_update_group`` must select the per-PP-rank path only for
    SGLang PP>1, and fall back to the single-group path for vLLM."""

    def test_vllm_pp_mismatch_does_not_raise(self, monkeypatch):
        """archon:p4 actor + vllm:p2 rollout: differing PP sizes are valid.

        The dispatcher must route to the single-group path and skip the
        SGLang-only ``train_pp_size == gen_pp_size`` check.
        """
        import areal.experimental.engine.archon_weight_sync as aws

        monkeypatch.setattr(aws, "find_free_ports", lambda n: [40000])
        monkeypatch.setattr(aws, "gethostip", lambda: "127.0.0.1")

        meta = _make_meta("vllm", tp=4, pp=2, dp=1)
        engine = _FakeEngine(train_pp_size=4, is_head=False)
        state = aws.WeightSyncState(pp_rank=0)

        # Must NOT raise despite train_pp_size (4) != gen_pp_size (2).
        aws.init_weight_update_group(state, meta, engine)

        assert state.group_initialized is True
        # Single-group path => no per-PP groups recorded.
        assert state.groups == []
        assert state.group is None  # non-head does not create the group

    @pytest.mark.sglang
    def test_sglang_pp_mismatch_still_raises(self, monkeypatch):
        """SGLang PP>1 must still enforce the 1:1 training/inference mapping."""
        import areal.experimental.engine.archon_weight_sync as aws

        monkeypatch.setattr(aws, "find_free_ports", lambda n: [40000])
        monkeypatch.setattr(aws, "gethostip", lambda: "127.0.0.1")

        meta = _make_meta("sglang", tp=2, pp=2, dp=1)
        engine = _FakeEngine(train_pp_size=4, is_head=False)
        state = aws.WeightSyncState(pp_rank=0)

        with pytest.raises(ValueError, match="train_pp_size == gen_pp_size"):
            aws.init_weight_update_group(state, meta, engine)

    def test_vllm_pp_matched_uses_single_group(self, monkeypatch):
        """Routing is gated on backend, not PP size: vLLM with matching PP
        sizes still takes the single-group path (never per-PP)."""
        import areal.experimental.engine.archon_weight_sync as aws

        monkeypatch.setattr(aws, "find_free_ports", lambda n: [40000])
        monkeypatch.setattr(aws, "gethostip", lambda: "127.0.0.1")

        meta = _make_meta("vllm", tp=2, pp=2, dp=1)
        engine = _FakeEngine(train_pp_size=2, is_head=False)
        state = aws.WeightSyncState(pp_rank=0)

        aws.init_weight_update_group(state, meta, engine)

        assert state.group_initialized is True
        assert state.groups == []

    @pytest.mark.parametrize(
        "backend,train_pp_size,world_size",
        [
            ("vllm", 4, 9),
            ("vllm", 2, 9),
            pytest.param("sglang", 2, 5, marks=pytest.mark.sglang),
        ],
    )
    def test_pp_head_broadcasts_to_initialized_group(
        self, monkeypatch, backend, train_pp_size, world_size
    ):
        """A training head must send weights using the route selected at init."""
        import areal.experimental.engine.archon_weight_sync as aws

        pp_rank = train_pp_size - 1
        engine = _FakeEngine(train_pp_size, train_pp_rank=pp_rank, is_head=True)
        groups, broadcast = _mock_weight_sync(monkeypatch, aws, engine, rank=pp_rank)
        per_stage = Mock(wraps=aws._update_weights_per_stage)
        monkeypatch.setattr(aws, "_update_weights_per_stage", per_stage)
        state = aws.WeightSyncState(pp_rank)
        meta = _make_meta(backend, tp=2, pp=2, dp=2, group_name=None)

        aws.init_weight_update_group(state, meta.with_version(0), engine)
        aws.update_weights_from_distributed(state, meta.with_version(1), engine)

        assert groups == {f"update_weight_group_{pp_rank}": state.group}
        assert state.group.size() == world_size
        _assert_weight_broadcasts(engine, groups, broadcast, async_op=True)
        assert per_stage.called == (backend == "sglang")


class TestFSDPBackendRouting:
    """FSDP rank zero must join the same groups as the rollout workers."""

    @pytest.mark.parametrize(
        "backend", ["vllm", pytest.param("sglang", marks=pytest.mark.sglang)]
    )
    def test_pp_rollout_group_sizes_and_broadcasts(self, monkeypatch, backend):
        """Check the trainer's rendezvous sizes and the groups used by each bucket."""
        import areal.engine.fsdp_engine as fsdp

        engine = fsdp.FSDPEngine.__new__(fsdp.FSDPEngine)
        engine._initialized = True
        engine._cpu_group = object()
        engine.config = SimpleNamespace(use_lora=False, dtype="float32")
        engine.is_vision_model = False
        engine.logger = Mock()
        groups, broadcast = _mock_weight_sync(monkeypatch, fsdp, engine)
        meta = _make_meta(backend, tp=2, pp=2, dp=2, group_name=None)

        engine._init_weight_update_from_distributed(meta.with_version(0))
        engine._update_weights_from_distributed(meta.with_version(1))

        sizes = [group.size() for group in engine.weight_update_groups]
        if backend == "vllm":
            from areal.engine.vllm_remote import VLLMBackend

            init = engine.rollout_engine.init_weights_update_group
            req = VLLMBackend().build_init_weights_group_request(
                "addr", 0, init.call_args.args[0]
            )
            assert sizes == [req.payload["world_size"]]
            assert sizes == [meta.gen_allocation.parallel.world_size + 1]
            assert engine.weight_update_group_names == ["update_weight_group"]
        else:
            assert sizes == [5, 5]  # DP * TP workers plus the trainer at each stage.
            assert engine.weight_update_group_names == [
                "update_weight_group_0",
                "update_weight_group_1",
            ]
        _assert_weight_broadcasts(engine, groups, broadcast, async_op=backend == "vllm")
