# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace

import pytest
import torch

from areal.engine.megatron_utils.weight_residency import MegatronWeightResidency


def test_mixed_ddp_rejected_before_any_offload(monkeypatch):
    from megatron.core import distributed

    class DDP(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.buffers = [
                SimpleNamespace(
                    param_data=torch.ones(4),
                    offload_to_cpu=lambda **kwargs: pytest.fail("unexpected offload"),
                )
            ]
            self.expert_parallel_buffers = []

    monkeypatch.setattr(distributed, "DistributedDataParallel", DDP)
    good = DDP()
    residency = MegatronWeightResidency(
        SimpleNamespace(model=[good, torch.nn.Linear(2, 2)])
    )
    with pytest.raises(RuntimeError, match="flat-buffer residency requires MCore DDP"):
        residency._offload_model_weights()


@pytest.mark.parametrize("weftmoe", [False, True])
def test_release_only_moves_unmanaged_flat_weights(monkeypatch, weftmoe):
    """Leave frozen parameters resident and let WeftMoE own its FP8 weights."""
    from megatron.core import distributed

    from areal.engine.megatron_utils import weight_residency as wr

    events = []

    def buffer(*, managed=False):
        return SimpleNamespace(
            param_data=torch.ones(2),
            _weftmoe_fp8_master_managed=managed,
            offload_to_cpu=lambda move_params: events.append(("release", move_params)),
            reload_from_cpu=lambda move_params, move_grads: events.append(
                ("resume", move_params)
            ),
        )

    class DDP(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.frozen = torch.nn.Parameter(torch.ones(4), requires_grad=False)
            self.buffers = [buffer()]
            self.expert_parallel_buffers = [buffer(managed=weftmoe)]

    monkeypatch.setattr(distributed, "DistributedDataParallel", DDP)
    monkeypatch.setattr(wr.current_platform, "clear_memory", lambda: None)
    monkeypatch.setattr(wr.current_platform, "synchronize", lambda: None)
    module = DDP()
    engine = SimpleNamespace(model=[module])
    if weftmoe:
        engine._weftmoe_adapter = SimpleNamespace(
            suspend=lambda: events.append("suspend")
        )
    residency = MegatronWeightResidency(engine)
    records = []
    monkeypatch.setattr(wr.logger, "info", lambda fmt, *args: records.append(args))
    residency.release_memory(["weights"])
    frozen_bytes = module.frozen.untyped_storage().nbytes()
    residency.resume_memory(["weights"])
    assert frozen_bytes == 16
    assert records[0] == ((1, 8) if weftmoe else (2, 16))
    assert events == (["suspend"] if weftmoe else []) + [
        ("release", True),
        ("release", not weftmoe),
        ("resume", True),
        ("resume", not weftmoe),
    ]


def test_release_retry_preserves_committed_optimizer(monkeypatch):
    from megatron.core import distributed

    from areal.engine.megatron_utils import weight_residency as wr

    attempts = []

    def offload(move_params):
        attempts.append(move_params)
        if len(attempts) == 1:
            raise RuntimeError("injected flat-buffer allocation failure")

    class DDP(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.expert_parallel_buffers = []
            self.buffers = [SimpleNamespace(param_data=None, offload_to_cpu=offload)]

    monkeypatch.setattr(distributed, "DistributedDataParallel", DDP)
    monkeypatch.setattr(wr.current_platform, "clear_memory", lambda: None)
    monkeypatch.setattr(wr.current_platform, "synchronize", lambda: None)
    module = DDP()
    residency = MegatronWeightResidency(SimpleNamespace(model=[module]))
    optimizer_calls = []
    monkeypatch.setattr(
        residency, "_offload_optimizer_states", lambda: optimizer_calls.append(True)
    )
    with pytest.raises(RuntimeError, match="allocation failure"):
        residency.release_memory()
    assert residency.released_tags == {"optimizer"}
    residency.release_memory()
    assert residency.released_tags == {"weights", "optimizer"}
    assert optimizer_calls == [True]
