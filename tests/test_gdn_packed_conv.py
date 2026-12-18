# SPDX-License-Identifier: Apache-2.0
"""Packed Qwen3.5 samples must not leak through the GatedDeltaNet short conv."""

import pytest
import torch
from torch.testing import assert_close

qwen3_5 = pytest.importorskip("transformers.models.qwen3_5.modeling_qwen3_5")

from areal.engine.fsdp_utils.gdn_packing import (  # noqa: E402
    isolate_packed_gated_delta_net_conv,
)


def _tiny_qwen3_5():
    torch.manual_seed(0)
    config = qwen3_5.Qwen3_5TextConfig(
        vocab_size=128,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        linear_conv_kernel_dim=4,
        linear_key_head_dim=16,
        linear_value_head_dim=16,
        linear_num_key_heads=2,
        linear_num_value_heads=4,
        layer_types=["linear_attention", "full_attention"],
    )
    model = qwen3_5.Qwen3_5ForCausalLM._from_config(config, attn_implementation="sdpa")
    model.eval()
    layers = [m for m in model.modules() if type(m).__name__ == "Qwen3_5GatedDeltaNet"]
    if not layers or not hasattr(layers[0], "causal_conv1d_fn"):
        pytest.skip("GatedDeltaNet layout of this transformers version is not patched")
    for layer in layers:
        # The flash-linear-attention kernel splits the recurrence at
        # ``cu_seqlens``; the CPU fallback ignores it. Emulate the kernel so
        # only the short conv can couple packed samples.
        layer.chunk_gated_delta_rule = _per_sequence(layer.chunk_gated_delta_rule)
        layer.causal_conv1d_fn = None
    return model, layers


def _per_sequence(rule):
    def wrapped(query, key, value, g, beta, cu_seqlens=None, **kwargs):
        if cu_seqlens is None:
            return rule(query, key, value, g=g, beta=beta, **kwargs)
        bounds = cu_seqlens.tolist()
        outputs = [
            rule(
                query[:, s:e],
                key[:, s:e],
                value[:, s:e],
                g=g[:, s:e],
                beta=beta[:, s:e],
                **kwargs,
            )[0]
            for s, e in zip(bounds[:-1], bounds[1:])
        ]
        return torch.cat(outputs, dim=1), None

    return wrapped


def _samples():
    g = torch.Generator().manual_seed(1)
    return [torch.randint(1, 128, (n,), generator=g) for n in (7, 5, 9)]


def _packed_logits(model, samples):
    input_ids = torch.cat(samples)[None]
    lengths = torch.tensor([0] + [s.numel() for s in samples])
    cu_seqlens = torch.cumsum(lengths, 0).to(torch.int32)
    position_ids = torch.cat([torch.arange(s.numel()) for s in samples])[None]
    with torch.no_grad():
        return model(
            input_ids=input_ids,
            position_ids=position_ids,
            attention_mask=None,
            cu_seq_lens_q=cu_seqlens,
            cu_seq_lens_k=cu_seqlens,
            max_length_q=int(lengths.max()),
            max_length_k=int(lengths.max()),
            use_cache=False,
        ).logits[0]


def _reference_logits(model, samples):
    with torch.no_grad():
        return [model(input_ids=s[None], use_cache=False).logits[0] for s in samples]


def test_packed_samples_match_single_sample_forward():
    model, layers = _tiny_qwen3_5()
    assert isolate_packed_gated_delta_net_conv(model) == len(layers)
    samples = _samples()

    packed = _packed_logits(model, samples)
    offset = 0
    for sample, reference in zip(samples, _reference_logits(model, samples)):
        assert_close(
            packed[offset : offset + sample.numel()], reference, rtol=1e-5, atol=1e-5
        )
        offset += sample.numel()


def test_without_isolation_the_conv_leaks():
    """Guards the test above: it must be able to see the leak."""
    model, _ = _tiny_qwen3_5()
    samples = _samples()

    packed = _packed_logits(model, samples)
    reference = _reference_logits(model, samples)
    first = samples[0].numel()
    assert_close(packed[:first], reference[0], rtol=1e-5, atol=1e-5)
    assert not torch.allclose(
        packed[first : first + samples[1].numel()], reference[1], atol=1e-5
    )


def test_kernel_path_gets_seq_idx():
    model, layers = _tiny_qwen3_5()
    isolate_packed_gated_delta_net_conv(model)
    seen = []

    def fake_causal_conv1d_fn(x, weight, bias=None, activation=None, seq_idx=None):
        seen.append(seq_idx)
        out = torch.nn.functional.conv1d(
            x,
            weight.unsqueeze(1),
            bias,
            padding=weight.shape[-1] - 1,
            groups=x.shape[1],
        )[..., : x.shape[-1]]
        return torch.nn.functional.silu(out)

    for layer in layers:
        layer.causal_conv1d_fn = fake_causal_conv1d_fn
    samples = _samples()
    _packed_logits(model, samples)

    expected = torch.repeat_interleave(
        torch.arange(len(samples), dtype=torch.int32),
        torch.tensor([s.numel() for s in samples]),
    )[None]
    assert len(seen) == len(layers)
    for seq_idx in seen:
        assert torch.equal(seq_idx, expected)


def test_isolation_is_idempotent():
    model, layers = _tiny_qwen3_5()
    assert isolate_packed_gated_delta_net_conv(model) == len(layers)
    assert isolate_packed_gated_delta_net_conv(model) == 0
