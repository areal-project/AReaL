# SPDX-License-Identifier: Apache-2.0
"""Exercise the Ling packed loss through the Megatron forward-step callback."""

from types import SimpleNamespace

import pytest
import torch

pytest.importorskip("megatron.core")

from areal.utils.data import MicroBatchList, align_mb_list_sequences


def _pack():
    ids = torch.tensor([2, 4, 7, 0, 1, 3, 6, 7, 4, 2, 0, 7])
    valid = torch.tensor([0, 1, 0, 1, 0, 0, 1, 0, 0, 1, 1, 0], dtype=torch.bool)
    mb = dict(
        input_ids=ids,
        loss_mask=valid,
        cu_seqlens=torch.tensor([0, 3, 8, 12], dtype=torch.int32),
        max_seqlen=5,
    )
    batches = MicroBatchList(data={}, mb_spec=None, mbs=[mb], group_lens=[len(ids)])
    align_mb_list_sequences(batches, seq_align_to=4, pack_align_to=16)
    batches.padded_mbs[0]["sft_pack_indices"] = [0, 1, 2]
    return batches


def test_ling_sft_scalar_unpad_preserves_loss_and_vocab_stats(monkeypatch):
    pytest.importorskip("mbridge")
    from areal.dataset import packed_sft
    from areal.engine import megatron_engine as mod

    batches = _pack()
    item = next(iter(batches))
    padded = item.padded_mb
    inputs = item.orig_mb
    mask = inputs["loss_mask"]
    positions = torch.tensor([0, 1, 2, 4, 5, 6, 7, 8, 12, 13, 14, 15])
    logits = torch.randn(
        16, 8, requires_grad=True, generator=torch.Generator().manual_seed(21)
    )
    engine = mod.MegatronEngine.__new__(mod.MegatronEngine)
    engine._ensure_ready = lambda: None
    engine._r3_enabled = False
    engine._r3_pending_routed_experts = engine._r3_pending_valid = None
    engine._packed_sft_files = ()
    engine._plan_vision = None
    engine.tf_config = SimpleNamespace(num_moe_experts=8)
    engine.mcore_config = SimpleNamespace(
        enable_mtp_training=False,
        enable_chunked_logits=False,
        lm_head_loss_chunk_size=0,
        entropy_requires_grad=False,
    )
    engine.config = SimpleNamespace(
        is_critic=False, temperature=1.0, logprobs_chunk_size=16
    )
    engine.process_group_initialized = True
    engine._cpu_group = object()
    engine.is_vision_model = True
    engine.enable_tree_training = False
    engine.device = "cpu"
    engine.dtype = torch.bfloat16
    engine.model = [object()]
    engine.bridge_cls = "mbridge"
    engine.hf_config = SimpleNamespace(model_type="bailing_moe_v3_vl")
    engine.use_padded_seq = False
    engine.use_model_packed_seq = True
    monkeypatch.setattr(mod, "validate_transport_padding", lambda *a, **k: None)
    monkeypatch.setattr(mod.mpu, "get_context_parallel_world_size", lambda: 1)
    monkeypatch.setattr(mod.mpu, "get_context_parallel_rank", lambda: 0)
    monkeypatch.setattr(mod.mpu, "get_tensor_model_parallel_world_size", lambda: 1)
    monkeypatch.setattr(mod.mpu, "is_pipeline_last_stage", lambda **kw: True)
    monkeypatch.setattr(mod.mpu, "is_pipeline_first_stage", lambda **kw: False)
    monkeypatch.setattr(packed_sft, "load_pack_vision", lambda *a, **kw: {})
    monkeypatch.setattr(mod, "packed_context_parallel_forward", lambda *a, **kw: logits)

    def schedule(**kwargs):
        output, callback = kwargs["forward_step_func"](
            kwargs["data_iterator"], kwargs["model"]
        )
        assert output is logits
        loss, _ = callback(output)
        loss.backward()

    monkeypatch.setattr(mod, "get_forward_backward_func", lambda: schedule)
    reference = logits.detach().clone().requires_grad_()
    real = reference[positions]
    lp = real.log_softmax(-1)
    expected = -lp[mask, inputs["input_ids"].roll(-1)[mask]].mean()
    expected.backward()

    def loss_fn(logp, entropy, batch, **stats):
        assert logp.shape == mask.shape and not any(k.startswith("_cp_") for k in batch)
        torch.testing.assert_close(entropy, -(lp.exp() * lp).sum(-1))
        for name, tensor in zip(
            ("min", "max", "mean", "norm"),
            (real.amin(-1), real.amax(-1), real.mean(-1), real.norm(dim=-1)),
            strict=True,
        ):
            torch.testing.assert_close(stats[f"vocab_{name}_logits"], tensor)
        loss = -logp[mask].mean()
        torch.testing.assert_close(loss, expected)
        return loss

    engine.forward_backward_batch(
        batches,
        lambda out, inp: engine._compute_logprobs_and_loss(
            out, inp, loss_fn, lambda b: b["loss_mask"].sum(), mask.sum()
        ),
    )
    assert padded["sft_pack_indices"] == [0, 1, 2]
    torch.testing.assert_close(logits.grad, reference.grad, rtol=1e-5, atol=1e-7)
