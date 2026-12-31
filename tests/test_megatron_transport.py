from datetime import timedelta
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from areal.api.cli_args import MicroBatchSpec
from areal.engine.megatron_utils.transport import (
    nonempty_microbatch_target,
    validate_transport_padding,
)
from areal.utils.data import (
    TRANSPORT_DUMMY_KEY,
    MicroBatchList,
    split_padded_tensor_dict_into_mb_list,
)


@pytest.mark.parametrize(
    ("requested", "real_rows", "expected"),
    [(128, 112, 112), (128, 74, 72), (128, 64, 64), (96, 112, 96)],
)
def test_nonempty_microbatch_target_uses_real_rows_without_dummy(
    requested, real_rows, expected
):
    """A variable-size rollout batch uses the largest real pipeline schedule."""
    target = nonempty_microbatch_target(requested, real_rows, 4, 8)
    data = {
        "input_ids": torch.arange(real_rows).view(real_rows, 1),
        "attention_mask": torch.ones(real_rows, 1, dtype=torch.bool),
    }

    mb_list = split_padded_tensor_dict_into_mb_list(
        data,
        MicroBatchSpec(n_mbs=target, n_mbs_divisor=4, max_tokens_per_mb=2),
        allow_transport_padding=True,
    )

    assert target == expected
    assert len(mb_list.mbs) == expected
    assert mb_list.transport_dummy_count == 0


def test_nonempty_microbatch_target_preserves_minimum_when_rows_too_few():
    """The existing MoE transport guard diagnoses an undersized batch."""
    assert nonempty_microbatch_target(96, 7, 4, 8) == 96


def test_nonempty_microbatch_target_respects_pair_granularity():
    """A preference batch counts pairs rather than individual rows."""
    real_rows = 148
    granularity = 2
    assert nonempty_microbatch_target(128, real_rows // granularity, 4, 8) == 72


def _microbatches(has_dummy: bool) -> MicroBatchList:
    mbs = [{"input_ids": torch.tensor([1, 2])}]
    if has_dummy:
        mbs.append({"input_ids": torch.tensor([0, 0]), TRANSPORT_DUMMY_KEY: True})
    return MicroBatchList(
        data={}, mb_spec=MicroBatchSpec(), mbs=mbs, group_lens=[2] * len(mbs)
    )


def _check_transport_ranks(rank: int, rendezvous: str) -> None:
    dist.init_process_group(
        "gloo",
        init_method=rendezvous,
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=30),
    )
    try:
        from areal.utils.data import gather_microbatch_counts, prepacked_microbatches

        # Direct engine callers bypass the controller's batch check.
        for allow_padding in (False, True):
            with pytest.raises(ValueError, match="Cannot mix"):
                if rank == 0:
                    gather_microbatch_counts(None, dist.group.WORLD)
                else:
                    split_padded_tensor_dict_into_mb_list(
                        {
                            "input_ids": torch.ones(1, 2),
                            "attention_mask": torch.ones(1, 2),
                        },
                        MicroBatchSpec(n_mbs=1, max_tokens_per_mb=8),
                        group=dist.group.WORLD,
                        allow_transport_padding=allow_padding,
                    )

        rows = 2 - rank
        packs = prepacked_microbatches(
            {
                "segment_lengths": torch.ones(rows, 1, dtype=torch.long),
                "attention_mask": torch.ones(rows, 1),
            },
            MicroBatchSpec(),
            16,
            32,
        ).to("cpu")
        with pytest.raises(ValueError, match="Unequal prepacked"):
            validate_transport_padding(
                packs, has_internal_objectives=True, cpu_group=dist.group.WORLD
            )

        # The rank with the auxiliary head has no dummy. Both must still stop.
        for dummy_rank in (0, 1):
            with pytest.raises(ValueError, match="All training ranks stopped"):
                validate_transport_padding(
                    _microbatches(rank == dummy_rank),
                    has_internal_objectives=rank != dummy_rank,
                    cpu_group=dist.group.WORLD,
                )

        # Internal objectives remain supported when no rank needs padding.
        validate_transport_padding(
            _microbatches(False),
            has_internal_objectives=True,
            cpu_group=dist.group.WORLD,
        )
        # Dense models still accept uneven transport padding.
        validate_transport_padding(
            _microbatches(rank == 0),
            has_internal_objectives=False,
            cpu_group=dist.group.WORLD,
        )
    finally:
        dist.destroy_process_group()


@pytest.mark.slow
@pytest.mark.ci
def test_transport_rejection_is_coordinated_across_ranks(tmp_path):
    """Real Gloo peers must agree even when only one has dummy microbatches."""
    mp.spawn(
        _check_transport_ranks,
        args=(f"file://{tmp_path / 'rendezvous'}",),
        nprocs=2,
        join=True,
    )


@pytest.mark.parametrize("forward_only", [False, True])
@pytest.mark.parametrize("internal_objective", ["moe", "mtp"])
def test_engine_rejects_padding_before_pipeline_execution(
    monkeypatch, forward_only, internal_objective
):
    """Train and forward-only schedules must reject before invoking MCore."""
    pytest.importorskip("megatron.core")
    from areal.engine import megatron_engine as engine_module

    engine = engine_module.MegatronEngine.__new__(engine_module.MegatronEngine)
    engine._ensure_ready = lambda: None
    engine.tf_config = SimpleNamespace(
        num_moe_experts=2 if internal_objective == "moe" else None
    )
    engine.mcore_config = SimpleNamespace(
        enable_mtp_training=internal_objective == "mtp"
    )
    engine.process_group_initialized = True
    engine._cpu_group = object()

    def all_reduce(flags, op, group):
        assert group is engine.cpu_group
        assert op == dist.ReduceOp.MAX

    def unexpected_schedule():
        pytest.fail("MCore schedule must not start for unsupported transport padding")

    monkeypatch.setattr(dist, "all_reduce", all_reduce)
    monkeypatch.setattr(engine_module, "get_forward_backward_func", unexpected_schedule)

    with pytest.raises(ValueError, match="Megatron transport padding"):
        engine.forward_backward_batch(
            _microbatches(True), lambda *args: None, forward_only=forward_only
        )


@pytest.mark.parametrize(
    ("count", "group", "valid"),
    [
        (5, 4, False),
        (8, 4, True),
        (10, 6, True),
        (9, 6, False),
        (3, 4, False),
        (8, 2, False),
    ],
)
def test_prepacked_interleaved_schedule(count, group, valid):
    from areal.engine.megatron_utils.transport import validate_interleaved_schedule

    if valid:
        validate_interleaved_schedule(count, 4, group)
    else:
        with pytest.raises(ValueError, match="Invalid prepacked VPP"):
            validate_interleaved_schedule(count, 4, group)


@pytest.mark.parametrize(("dp", "vpp"), [(1, None), (1, 1), (1, 2), (2, 1)])
def test_partial_pipeline_with_full_length_rows(monkeypatch, dp, vpp):
    import logging

    from areal.engine import megatron_engine as m

    monkeypatch.setattr(m.mpu, "get_data_parallel_group", lambda: None)
    engine = SimpleNamespace(
        parallel_strategy=SimpleNamespace(
            pipeline_parallel_size=4,
            context_parallel_size=2,
            tensor_parallel_size=1,
            data_parallel_size=dp,
        ),
        mcore_config=SimpleNamespace(virtual_pipeline_parallel_size=vpp),
        enable_tree_training=False,
        bridge_cls="mbridge",
        is_vision_model=True,
        logger=logging.getLogger(__name__),
        enable_fp8=False,
        config=SimpleNamespace(
            mb_spec=MicroBatchSpec(n_mbs=8, max_tokens_per_mb=32), pad_to_maximum=False
        ),
        sequence_packing_mode=m.SequencePackingMode.MODEL_THD,
    )
    data = {
        "input_ids": torch.ones(9, 32, dtype=torch.long),
        "attention_mask": torch.ones(9, 32, dtype=torch.bool),
    }

    def prepare():
        return m.MegatronEngine._prepare_mb_list(
            engine, data, allow_transport_padding=True
        )

    if dp > 1 or vpp == 2:
        with pytest.raises(RuntimeError, match="Cannot allocate"):
            prepare()
        return
    batches = prepare()
    assert len(batches) == 9
    assert batches.transport_dummy_count == 0
    assert sorted(batches.forward_indices) == list(range(9))
