# SPDX-License-Identifier: Apache-2.0

"""Unit and CPU HF-parity tests for RoPE scaling in Archon models."""

from __future__ import annotations

import copy
import json
from types import SimpleNamespace

import pytest
import torch
import transformers as T
from torch.testing import assert_close
from transformers.models.qwen2.modeling_qwen2 import Qwen2RotaryEmbedding
from transformers.models.qwen3.modeling_qwen3 import Qwen3RotaryEmbedding

try:
    from transformers.models.qwen3_5.configuration_qwen3_5 import (
        Qwen3_5Config,
        Qwen3_5TextConfig,
    )
    from transformers.models.qwen3_5.modeling_qwen3_5 import (
        Qwen3_5TextRotaryEmbedding,
    )
    from transformers.models.qwen3_5.modeling_qwen3_5 import (
        apply_rotary_pos_emb as hf_qwen3_5_apply_rotary_pos_emb,
    )
    from transformers.models.qwen3_5_moe.configuration_qwen3_5_moe import (
        Qwen3_5MoeConfig,
        Qwen3_5MoeTextConfig,
    )

    HAS_QWEN3_5 = True
except ImportError:
    HAS_QWEN3_5 = False

import areal.experimental.models.archon.qwen2.spec  # noqa: F401 - register qwen2 spec
import areal.experimental.models.archon.qwen3.spec  # noqa: F401 - register qwen3 specs
import areal.experimental.models.archon.qwen3_5.spec  # noqa: F401 - register qwen3_5 specs
from areal.experimental.models.archon.model_spec import get_model_spec
from areal.experimental.models.archon.qwen2.model.args import Qwen2ModelArgs
from areal.experimental.models.archon.qwen2.model.model import Qwen2Model
from areal.experimental.models.archon.qwen2.model.rope import (
    precompute_rope_cache as qwen2_precompute_rope_cache,
)
from areal.experimental.models.archon.qwen2.model.state_dict_adapter import (
    Qwen2StateDictAdapter,
)
from areal.experimental.models.archon.qwen3.model.args import Qwen3ModelArgs
from areal.experimental.models.archon.qwen3.model.model import Qwen3Model
from areal.experimental.models.archon.qwen3.model.rope import (
    precompute_rope_cache as qwen3_precompute_rope_cache,
)
from areal.experimental.models.archon.qwen3.model.state_dict_adapter import (
    Qwen3StateDictAdapter,
)
from areal.experimental.models.archon.qwen3_5.model.args import Qwen3_5ModelArgs
from areal.experimental.models.archon.qwen3_5.model.model import Qwen3_5Model
from areal.experimental.models.archon.qwen3_5.model.rope import (
    apply_rotary_emb as qwen3_5_apply_rotary_emb,
)
from areal.experimental.models.archon.qwen3_5.model.rope import (
    precompute_rope_cache as qwen3_5_precompute_rope_cache,
)
from areal.experimental.models.archon.rope_utils import (
    build_rope_cache,
    compute_rope_inv_freq,
)

requires_qwen3_5 = pytest.mark.skipif(
    not HAS_QWEN3_5, reason="transformers>=5.2.0 required for Qwen3.5 configs"
)

BASE_CONFIG = dict(
    vocab_size=96,
    hidden_size=32,
    intermediate_size=64,
    num_hidden_layers=2,
    num_attention_heads=4,
    num_key_value_heads=4,
    max_position_embeddings=256,
)

LINEAR_SCALING = {"rope_type": "linear", "factor": 4.0}
YARN_SCALING = {
    "rope_type": "yarn",
    "factor": 4.0,
    "original_max_position_embeddings": 64,
}
LLAMA3_SCALING = {
    "rope_type": "llama3",
    "factor": 8.0,
    "low_freq_factor": 1.0,
    "high_freq_factor": 4.0,
    "original_max_position_embeddings": 64,
}


def _hf_rope_to_archon_cache(
    rotary_emb: torch.nn.Module, max_seq_len: int
) -> torch.Tensor:
    positions = torch.arange(max_seq_len, dtype=torch.long).unsqueeze(0)
    dummy_x = torch.zeros(1, max_seq_len, 1, dtype=torch.float32)
    with torch.no_grad():
        cos, sin = rotary_emb(dummy_x, positions)
    return torch.cat([cos.squeeze(0), sin.squeeze(0)], dim=-1)


def _init_random_weights(model: torch.nn.Module, vocab_size: int) -> None:
    gen = torch.Generator().manual_seed(0)
    with torch.no_grad():
        for p in model.parameters():
            if p.dim() > 1:
                std = 1.0 if p.shape[0] == vocab_size else p.shape[-1] ** -0.5
                p.normal_(0.0, std, generator=gen)


def _build_archon_model_from_hf(
    cfg: T.PretrainedConfig,
    hf_model: torch.nn.Module,
    archon_args_cls: type,
    archon_model_cls: type,
    adapter_cls: type,
) -> torch.nn.Module:
    archon_args = archon_args_cls.from_hf_config(cfg, attn_type="sdpa")
    with torch.device("meta"):
        archon_model = archon_model_cls(archon_args)
    archon_model.to_empty(device="cpu")
    adapter = adapter_cls(cfg)
    archon_model.load_state_dict(adapter.from_hf(hf_model.state_dict()), strict=False)
    archon_model.init_buffers("cpu")
    return archon_model.eval()


class TestArchonRopeScalingArgs:
    """Tests for extracting and normalizing rope_scaling across Archon ModelArgs."""

    def test_qwen2_plain_vs_yarn_differs(self):
        plain = T.Qwen2Config(**BASE_CONFIG)
        yarn = T.Qwen2Config(**BASE_CONFIG, rope_scaling=dict(YARN_SCALING))
        plain_args = Qwen2ModelArgs.from_hf_config(plain)
        yarn_args = Qwen2ModelArgs.from_hf_config(yarn)

        assert plain_args.rope_scaling is None
        assert yarn_args.rope_scaling == YARN_SCALING
        assert plain_args != yarn_args

    def test_qwen3_dense_and_moe_extract_rope_scaling(self):
        dense = T.Qwen3Config(
            **BASE_CONFIG, head_dim=8, rope_scaling=dict(YARN_SCALING)
        )
        moe = T.Qwen3MoeConfig(
            **BASE_CONFIG,
            head_dim=8,
            num_experts=4,
            num_experts_per_tok=2,
            moe_intermediate_size=32,
            rope_scaling=dict(YARN_SCALING),
        )
        assert Qwen3ModelArgs.from_hf_config(dense).rope_scaling == YARN_SCALING
        assert Qwen3ModelArgs.from_hf_config(moe).rope_scaling == YARN_SCALING
        assert (
            Qwen3ModelArgs.from_hf_config(
                T.Qwen3Config(**BASE_CONFIG, head_dim=8)
            ).rope_scaling
            is None
        )

    @requires_qwen3_5
    def test_qwen3_5_all_variants_and_mrope_metadata(self):
        plain_text = Qwen3_5TextConfig(
            **BASE_CONFIG,
            head_dim=16,
            partial_rotary_factor=0.5,
            layer_types=["linear_attention", "full_attention"],
            rope_parameters={
                "rope_type": "default",
                "rope_theta": 1_000_000.0,
                "partial_rotary_factor": 0.5,
                "mrope_section": [3, 3, 2],
                "mrope_interleaved": True,
            },
        )
        assert Qwen3_5ModelArgs.from_hf_config(plain_text).rope_scaling is None

        yarn_rope_params = {
            **YARN_SCALING,
            "rope_theta": 1_000_000.0,
            "partial_rotary_factor": 0.5,
            "mrope_section": [3, 3, 2],
            "mrope_interleaved": True,
        }
        yarn_text = Qwen3_5TextConfig(
            **BASE_CONFIG,
            head_dim=16,
            partial_rotary_factor=0.5,
            layer_types=["linear_attention", "full_attention"],
            rope_parameters=dict(yarn_rope_params),
        )
        args = Qwen3_5ModelArgs.from_hf_config(yarn_text)
        assert args.rope_theta == 1_000_000.0
        assert args.partial_rotary_factor == 0.5
        assert args.rope_scaling == {
            **YARN_SCALING,
            "mrope_section": [3, 3, 2],
            "mrope_interleaved": True,
        }

        # Composite VLM config (qwen3_5) unwraps text_config
        vlm_cfg = Qwen3_5Config(text_config=yarn_text.to_dict())
        assert (
            Qwen3_5ModelArgs.from_hf_config(vlm_cfg).rope_scaling == args.rope_scaling
        )

        # MoE text (qwen3_5_moe_text) and composite MoE VLM (qwen3_5_moe)
        moe_text = Qwen3_5MoeTextConfig(
            **BASE_CONFIG,
            head_dim=16,
            partial_rotary_factor=0.5,
            num_experts=4,
            num_experts_per_tok=2,
            moe_intermediate_size=32,
            shared_expert_intermediate_size=32,
            layer_types=["linear_attention", "full_attention"],
            rope_parameters=dict(yarn_rope_params),
        )
        moe_args = Qwen3_5ModelArgs.from_hf_config(moe_text)
        assert moe_args.moe_enabled is True
        assert moe_args.rope_scaling == args.rope_scaling

        moe_vlm_cfg = Qwen3_5MoeConfig(text_config=moe_text.to_dict())
        assert (
            Qwen3_5ModelArgs.from_hf_config(moe_vlm_cfg).rope_scaling
            == args.rope_scaling
        )

    def test_legacy_v4_type_key_top_level_orig_max_pos_and_fallback(self):
        mock_v4_linear = SimpleNamespace(
            **BASE_CONFIG,
            rms_norm_eps=1e-6,
            rope_theta=10000.0,
            rope_scaling={"type": "linear", "factor": 4.0},
        )
        assert (
            Qwen2ModelArgs.from_hf_config(mock_v4_linear).rope_scaling == LINEAR_SCALING
        )

        mock_v4_yarn = SimpleNamespace(
            **BASE_CONFIG,
            rms_norm_eps=1e-6,
            rope_theta=10000.0,
            original_max_position_embeddings=64,
            rope_scaling={"type": "yarn", "factor": 4.0},
        )
        assert Qwen2ModelArgs.from_hf_config(mock_v4_yarn).rope_scaling == YARN_SCALING

        # Custom config where rope_parameters only holds default/theta while
        # a separate rope_scaling dict carries scaling parameters.
        mock_dual = SimpleNamespace(
            **BASE_CONFIG,
            rms_norm_eps=1e-6,
            rope_parameters={"rope_theta": 1_000_000.0, "rope_type": "default"},
            rope_scaling=dict(YARN_SCALING),
        )
        dual_args = Qwen2ModelArgs.from_hf_config(mock_dual)
        assert dual_args.rope_theta == 1_000_000.0
        assert dual_args.rope_scaling == YARN_SCALING

    def test_direct_construction_normalizes_and_copies_dict(self):
        default_args = Qwen2ModelArgs(rope_scaling={"rope_type": "default"})
        assert default_args.rope_scaling is None
        assert default_args == Qwen2ModelArgs()

        raw = {"type": "linear", "factor": 2.0}
        args = Qwen3ModelArgs(rope_scaling=raw)
        raw["factor"] = 99.0
        assert args.rope_scaling == {"rope_type": "linear", "factor": 2.0}

    def test_max_seq_len_expands_for_unbumped_yarn_max_position_embeddings(self):
        # Matches Qwen2.5/Qwen3 model cards where rope_scaling is added without
        # bumping max_position_embeddings to original_max_position_embeddings * factor.
        cfg = T.Qwen3Config(
            **{**BASE_CONFIG, "max_position_embeddings": 64},
            head_dim=8,
            rope_scaling={
                "rope_type": "yarn",
                "factor": 4.0,
                "original_max_position_embeddings": 32,
            },
        )
        args = Qwen3ModelArgs.from_hf_config(cfg)
        assert args.max_seq_len == 128

        # Linear scaling ignores stray original_max_position_embeddings and explicit
        # max_position_embeddings=None falls back cleanly to the model default.
        mock_linear = SimpleNamespace(
            **{**BASE_CONFIG, "max_position_embeddings": None},
            rms_norm_eps=1e-6,
            rope_theta=10000.0,
            rope_scaling={
                "rope_type": "linear",
                "factor": 4.0,
                "original_max_position_embeddings": "ignored",
            },
        )
        assert Qwen2ModelArgs.from_hf_config(mock_linear).max_seq_len == 32768

    def test_auto_config_from_pretrained_and_model_spec_roundtrip(self, tmp_path):
        # Write v4-style config.json files and verify AutoConfig -> get_model_spec
        # -> save_pretrained -> reload across qwen2, qwen3, and qwen3_5_text.
        specs_to_test = [
            ("qwen2", {**BASE_CONFIG, "rms_norm_eps": 1e-6}),
            ("qwen3", {**BASE_CONFIG, "head_dim": 8, "rms_norm_eps": 1e-6}),
        ]
        if HAS_QWEN3_5:
            specs_to_test.append(
                (
                    "qwen3_5_text",
                    {
                        **BASE_CONFIG,
                        "head_dim": 16,
                        "partial_rotary_factor": 0.5,
                        "rms_norm_eps": 1e-6,
                        "layer_types": ["linear_attention", "full_attention"],
                    },
                )
            )

        for model_type, fields in specs_to_test:
            v4_dir = tmp_path / f"{model_type}_v4_yarn"
            v4_dir.mkdir()
            v4_config = {
                "model_type": model_type,
                **fields,
                "rope_theta": 1_000_000.0,
                "rope_scaling": dict(YARN_SCALING),
            }
            (v4_dir / "config.json").write_text(json.dumps(v4_config), encoding="utf-8")

            loaded_cfg = T.AutoConfig.from_pretrained(v4_dir)
            spec = get_model_spec(loaded_cfg.model_type)
            args = spec.model_args_class.from_hf_config(loaded_cfg, attn_type="sdpa")
            assert args.rope_scaling == YARN_SCALING

            # Round-trip save_pretrained (v5 rope_parameters format) -> reload
            v5_dir = tmp_path / f"{model_type}_v5_saved"
            loaded_cfg.save_pretrained(v5_dir)
            reloaded_cfg = T.AutoConfig.from_pretrained(v5_dir)
            reloaded_args = spec.model_args_class.from_hf_config(
                reloaded_cfg, attn_type="sdpa"
            )
            assert reloaded_args == args

    def test_compute_rope_inv_freq_matches_build_rope_cache_arg_order(self):
        inv_freq, attn_scale = compute_rope_inv_freq(
            16, 256, 1_000_000.0, rope_scaling=YARN_SCALING
        )
        cache = build_rope_cache(16, 256, 1_000_000.0, rope_scaling=YARN_SCALING)
        t = torch.arange(256, dtype=inv_freq.dtype)
        freqs = torch.cat([torch.outer(t, inv_freq), torch.outer(t, inv_freq)], dim=-1)
        expected = torch.cat(
            [freqs.cos() * attn_scale, freqs.sin() * attn_scale], dim=-1
        )
        assert_close(cache, expected, rtol=0.0, atol=0.0)


class TestRopeCacheHFParity:
    """Tests for exact precompute_rope_cache parity against HuggingFace."""

    @pytest.mark.parametrize(
        "rope_scaling",
        [
            None,
            {"rope_type": "default"},
            LINEAR_SCALING,
            YARN_SCALING,
            {"rope_type": "yarn", "factor": 4.0},
            {**YARN_SCALING, "mscale": 1.2, "mscale_all_dim": 0.8},
            {**YARN_SCALING, "attention_factor": 1.5},
            {**YARN_SCALING, "truncate": False, "beta_fast": 16, "beta_slow": 2},
            {**YARN_SCALING, "truncate": None},
            LLAMA3_SCALING,
        ],
    )
    def test_qwen2_and_qwen3_rope_cache_matches_hf(self, rope_scaling):
        cfg_kwargs = dict(**BASE_CONFIG, rope_theta=1_000_000.0)
        if rope_scaling is not None:
            cfg_kwargs["rope_scaling"] = dict(rope_scaling)

        qwen2_cfg = T.Qwen2Config(**cfg_kwargs)
        qwen2_args = Qwen2ModelArgs.from_hf_config(qwen2_cfg)
        archon_q2 = qwen2_precompute_rope_cache(
            qwen2_args.head_dim,
            qwen2_args.max_seq_len,
            qwen2_args.rope_theta,
            rope_scaling=qwen2_args.rope_scaling,
        )
        hf_q2 = _hf_rope_to_archon_cache(
            Qwen2RotaryEmbedding(qwen2_cfg), qwen2_args.max_seq_len
        )
        assert_close(archon_q2, hf_q2, rtol=1e-5, atol=1e-6)

        qwen3_cfg = T.Qwen3Config(**cfg_kwargs, head_dim=8)
        qwen3_args = Qwen3ModelArgs.from_hf_config(qwen3_cfg)
        archon_q3 = qwen3_precompute_rope_cache(
            qwen3_args.head_dim,
            qwen3_args.max_seq_len,
            qwen3_args.rope_theta,
            rope_scaling=qwen3_args.rope_scaling,
        )
        hf_q3 = _hf_rope_to_archon_cache(
            Qwen3RotaryEmbedding(qwen3_cfg), qwen3_args.max_seq_len
        )
        assert_close(archon_q3, hf_q3, rtol=1e-5, atol=1e-6)

    @requires_qwen3_5
    @pytest.mark.parametrize(
        "rope_params",
        [
            {"rope_type": "default", "rope_theta": 1_000_000.0},
            {**LINEAR_SCALING, "rope_theta": 1_000_000.0},
            {**YARN_SCALING, "rope_theta": 1_000_000.0},
            {**LLAMA3_SCALING, "rope_theta": 1_000_000.0},
        ],
    )
    def test_qwen3_5_partial_rope_cache_and_apply_match_hf(self, rope_params):
        cfg = Qwen3_5TextConfig(
            **BASE_CONFIG,
            head_dim=32,
            partial_rotary_factor=0.5,
            layer_types=["linear_attention", "full_attention"],
            rope_parameters={**rope_params, "partial_rotary_factor": 0.5},
        )
        args = Qwen3_5ModelArgs.from_hf_config(cfg)
        archon_cache = qwen3_5_precompute_rope_cache(
            args.head_dim,
            args.max_seq_len,
            args.partial_rotary_factor,
            args.rope_theta,
            rope_scaling=args.rope_scaling,
        )
        hf_rotary = Qwen3_5TextRotaryEmbedding(cfg)
        hf_cache = _hf_rope_to_archon_cache(hf_rotary, args.max_seq_len)
        assert_close(archon_cache, hf_cache, rtol=1e-5, atol=1e-6)

        # Verify partial apply_rotary_emb scales rotary dims and leaves passthrough dims unchanged.
        seq_len = 96
        gen = torch.Generator().manual_seed(3)
        xq = torch.randn(1, seq_len, 4, 32, generator=gen)
        xk = torch.randn(1, seq_len, 4, 32, generator=gen)
        positions = torch.arange(seq_len, dtype=torch.long).unsqueeze(0)

        archon_q, archon_k = qwen3_5_apply_rotary_emb(xq, xk, archon_cache, positions)
        cos, sin = hf_rotary(xq, positions)
        hf_q, hf_k = hf_qwen3_5_apply_rotary_pos_emb(
            xq.transpose(1, 2), xk.transpose(1, 2), cos, sin
        )
        assert_close(archon_q, hf_q.transpose(1, 2), rtol=1e-5, atol=1e-6)
        assert_close(archon_k, hf_k.transpose(1, 2), rtol=1e-5, atol=1e-6)
        # Passthrough slice [rotary_dim:] must be bit-exact even when attention_scaling != 1.
        rotary_dim = int(args.head_dim * args.partial_rotary_factor)
        assert torch.equal(archon_q[..., rotary_dim:], xq[..., rotary_dim:])
        assert torch.equal(archon_k[..., rotary_dim:], xk[..., rotary_dim:])

    def test_yarn_inferred_factor_when_factor_is_none(self):
        cache_inferred = qwen2_precompute_rope_cache(
            dim=16,
            max_seq_len=256,
            base=10000.0,
            rope_scaling={
                "rope_type": "yarn",
                "factor": None,
                "original_max_position_embeddings": 64,
            },
        )
        cache_explicit = qwen2_precompute_rope_cache(
            dim=16,
            max_seq_len=256,
            base=10000.0,
            rope_scaling=dict(YARN_SCALING),
        )
        assert_close(cache_inferred, cache_explicit, rtol=0.0, atol=0.0)

    @pytest.mark.parametrize(
        "rope_scaling", [LINEAR_SCALING, YARN_SCALING, LLAMA3_SCALING]
    )
    def test_meta_device_pp_deepcopy_and_materialize(self, rope_scaling):
        cfg = T.Qwen2Config(**BASE_CONFIG, rope_scaling=dict(rope_scaling))
        args = Qwen2ModelArgs.from_hf_config(cfg, attn_type="sdpa")
        with torch.device("meta"):
            model = Qwen2Model(args)
        model = model.to(torch.bfloat16)
        assert model.rope_cache.device.type == "meta"
        assert model.rope_cache.shape == (args.max_seq_len, args.head_dim * 2)

        # Simulate pipeline_module_split deepcopy on meta before materializing buffers.
        stage_part = copy.deepcopy(model)
        stage_part.to_empty(device="cpu")
        stage_part.init_buffers("cpu")
        assert stage_part.rope_cache.device.type == "cpu"
        assert stage_part.rope_cache.dtype == torch.float32
        hf_cache = _hf_rope_to_archon_cache(Qwen2RotaryEmbedding(cfg), args.max_seq_len)
        assert_close(stage_part.rope_cache, hf_cache, rtol=1e-5, atol=1e-6)


class TestArchonForwardHFParity:
    """End-to-end CPU forward logit and log-prob parity against HuggingFace."""

    @pytest.mark.parametrize(
        "model_kind,hf_cfg_cls,hf_model_cls,archon_args_cls,archon_model_cls,adapter_cls,extra_cfg",
        [
            (
                "qwen2",
                T.Qwen2Config,
                T.Qwen2ForCausalLM,
                Qwen2ModelArgs,
                Qwen2Model,
                Qwen2StateDictAdapter,
                {},
            ),
            (
                "qwen3",
                T.Qwen3Config,
                T.Qwen3ForCausalLM,
                Qwen3ModelArgs,
                Qwen3Model,
                Qwen3StateDictAdapter,
                {"head_dim": 8},
            ),
        ],
    )
    @pytest.mark.parametrize(
        "rope_params",
        [
            {"rope_type": "default", "rope_theta": 1_000_000.0},
            {**YARN_SCALING, "rope_theta": 1_000_000.0},
            {**LINEAR_SCALING, "rope_theta": 1_000_000.0},
            {**LLAMA3_SCALING, "rope_theta": 1_000_000.0},
        ],
    )
    def test_end_to_end_logits_and_logprobs_match_hf(
        self,
        model_kind,
        hf_cfg_cls,
        hf_model_cls,
        archon_args_cls,
        archon_model_cls,
        adapter_cls,
        extra_cfg,
        rope_params,
    ):
        cfg = hf_cfg_cls(**BASE_CONFIG, **extra_cfg, rope_parameters=dict(rope_params))
        hf_model = hf_model_cls(cfg).eval()
        _init_random_weights(hf_model, BASE_CONFIG["vocab_size"])
        archon_model = _build_archon_model_from_hf(
            cfg, hf_model, archon_args_cls, archon_model_cls, adapter_cls
        )

        # seq_len=96 exceeds original_max_position_embeddings=64 to exercise extended context.
        seq_len = 96
        input_ids = torch.randint(
            3,
            BASE_CONFIG["vocab_size"],
            (1, seq_len),
            generator=torch.Generator().manual_seed(1),
        )
        positions = torch.arange(seq_len, dtype=torch.long).unsqueeze(0)
        cu_seqlens = torch.tensor([0, seq_len], dtype=torch.int32)

        with torch.no_grad():
            hf_logits = hf_model(input_ids).logits[0]
            archon_logits = archon_model(
                input_ids, positions, cu_seqlens, seq_len
            ).reshape(seq_len, -1)

        max_logit_diff = (hf_logits - archon_logits).abs().max().item()
        hf_lp = torch.log_softmax(hf_logits.float(), -1)[:-1].gather(
            1, input_ids[0, 1:, None]
        )[:, 0]
        archon_lp = torch.log_softmax(archon_logits.float(), -1)[:-1].gather(
            1, input_ids[0, 1:, None]
        )[:, 0]
        mean_lp_diff = (hf_lp - archon_lp).abs().mean().item()

        assert max_logit_diff < 1e-4, (
            f"{model_kind} ({rope_params['rope_type']}): max_logit_diff={max_logit_diff}"
        )
        assert mean_lp_diff < 1e-5, (
            f"{model_kind} ({rope_params['rope_type']}): mean_lp_diff={mean_lp_diff}"
        )

    def test_qwen3_yarn_extended_context_beyond_unbumped_max_position_embeddings(self):
        cfg = T.Qwen3Config(
            **{**BASE_CONFIG, "max_position_embeddings": 64},
            head_dim=8,
            rope_parameters={
                "rope_type": "yarn",
                "factor": 4.0,
                "original_max_position_embeddings": 32,
                "rope_theta": 1_000_000.0,
            },
        )
        hf_model = T.Qwen3ForCausalLM(cfg).eval()
        _init_random_weights(hf_model, BASE_CONFIG["vocab_size"])
        archon_model = _build_archon_model_from_hf(
            cfg, hf_model, Qwen3ModelArgs, Qwen3Model, Qwen3StateDictAdapter
        )

        # Exceeds max_position_embeddings=64 while staying within orig*factor=128.
        seq_len = 96
        input_ids = torch.randint(
            3,
            BASE_CONFIG["vocab_size"],
            (1, seq_len),
            generator=torch.Generator().manual_seed(5),
        )
        positions = torch.arange(seq_len, dtype=torch.long).unsqueeze(0)
        cu_seqlens = torch.tensor([0, seq_len], dtype=torch.int32)

        with torch.no_grad():
            hf_logits = hf_model(input_ids).logits[0]
            archon_logits = archon_model(
                input_ids, positions, cu_seqlens, seq_len
            ).reshape(seq_len, -1)

        assert_close(archon_logits, hf_logits, rtol=1e-4, atol=1e-4)

    @pytest.mark.parametrize(
        "rope_params",
        [
            {**YARN_SCALING, "rope_theta": 1_000_000.0},
            {**LINEAR_SCALING, "rope_theta": 1_000_000.0},
            {**LLAMA3_SCALING, "rope_theta": 1_000_000.0},
        ],
    )
    def test_qwen3_moe_rope_cache_and_attention_match_hf(self, rope_params):
        # Test attention layer directly on CPU because TokenChoiceTopKRouter uses
        # torch.histc on Long tensors, which PyTorch implements for CUDA only.
        cfg = T.Qwen3MoeConfig(
            **BASE_CONFIG,
            head_dim=8,
            num_experts=4,
            num_experts_per_tok=2,
            moe_intermediate_size=32,
            rope_parameters=dict(rope_params),
        )
        hf_model = T.Qwen3MoeForCausalLM(cfg).eval()
        _init_random_weights(hf_model, BASE_CONFIG["vocab_size"])
        archon_model = _build_archon_model_from_hf(
            cfg, hf_model, Qwen3ModelArgs, Qwen3Model, Qwen3StateDictAdapter
        )

        hf_cache = _hf_rope_to_archon_cache(
            hf_model.model.rotary_emb, archon_model.model_args.max_seq_len
        )
        assert_close(archon_model.rope_cache, hf_cache, rtol=1e-5, atol=1e-6)

        seq_len = 96
        x = torch.randn(
            1,
            seq_len,
            BASE_CONFIG["hidden_size"],
            generator=torch.Generator().manual_seed(7),
        )
        positions = torch.arange(seq_len, dtype=torch.long).unsqueeze(0)
        cu_seqlens = torch.tensor([0, seq_len], dtype=torch.int32)
        with torch.no_grad():
            pos_emb = hf_model.model.rotary_emb(x, positions)
            hf_attn_out, _ = hf_model.model.layers[0].self_attn(
                hidden_states=x,
                position_embeddings=pos_emb,
                attention_mask=None,
            )
            archon_attn_out = archon_model.layers["0"].attention(
                x, archon_model.rope_cache, positions, cu_seqlens, seq_len
            )
        assert_close(archon_attn_out, hf_attn_out, rtol=1e-4, atol=1e-5)

    @requires_qwen3_5
    def test_qwen3_5_model_meta_init_and_rope_cache_match_hf(self):
        cfg = Qwen3_5TextConfig(
            **BASE_CONFIG,
            head_dim=32,
            partial_rotary_factor=0.5,
            layer_types=["full_attention", "full_attention"],
            rope_parameters={
                **YARN_SCALING,
                "rope_theta": 1_000_000.0,
                "partial_rotary_factor": 0.5,
            },
        )
        args = Qwen3_5ModelArgs.from_hf_config(cfg, attn_type="sdpa")
        with torch.device("meta"):
            model = Qwen3_5Model(args)
        assert model.rope_cache.device.type == "meta"
        model.to_empty(device="cpu")
        model.init_buffers("cpu")

        hf_cache = _hf_rope_to_archon_cache(
            Qwen3_5TextRotaryEmbedding(cfg), args.max_seq_len
        )
        assert_close(model.rope_cache, hf_cache, rtol=1e-5, atol=1e-6)


class TestRopeScalingValidation:
    """Fail-fast validation for unsupported or invalid rope_scaling configs."""

    @pytest.mark.parametrize(
        "unsupported",
        [
            {"rope_type": "dynamic", "factor": 4.0},
            {
                "rope_type": "longrope",
                "short_factor": [1.0, 1.0, 1.0, 1.0],
                "long_factor": [2.0, 2.0, 2.0, 2.0],
                "original_max_position_embeddings": 64,
            },
            {"rope_type": "proportional", "factor": 2.0},
            {"rope_type": "unknown_scaling", "factor": 2.0},
        ],
    )
    def test_unsupported_rope_type_raises_value_error(self, unsupported):
        mock_cfg = SimpleNamespace(
            **BASE_CONFIG,
            rms_norm_eps=1e-6,
            rope_theta=10000.0,
            rope_scaling=unsupported,
        )
        with pytest.raises(ValueError, match="Unsupported rope_scaling type"):
            Qwen2ModelArgs.from_hf_config(mock_cfg)

        with pytest.raises(ValueError, match="Unsupported rope_scaling type"):
            Qwen3ModelArgs(rope_scaling=unsupported)

        with pytest.raises(ValueError, match="Unsupported rope_scaling type"):
            qwen2_precompute_rope_cache(8, 64, 10000.0, rope_scaling=unsupported)

    def test_per_layer_nested_rope_parameters_raises_value_error(self):
        mock_cfg = SimpleNamespace(
            **BASE_CONFIG,
            rms_norm_eps=1e-6,
            rope_theta=10000.0,
            rope_parameters={
                "full_attention": {"rope_type": "yarn", "factor": 4.0},
                "sliding_attention": {"rope_type": "default"},
            },
        )
        with pytest.raises(ValueError, match="Per-layer"):
            Qwen2ModelArgs.from_hf_config(mock_cfg)

    @pytest.mark.parametrize("bad_type", ["yarn", "", [], 0, False, 123])
    def test_non_dict_rope_scaling_raises_type_error(self, bad_type):
        with pytest.raises(TypeError, match="must be a dict or None"):
            Qwen2ModelArgs(rope_scaling=bad_type)  # type: ignore[arg-type]
        with pytest.raises(TypeError, match="must be a dict or None"):
            qwen2_precompute_rope_cache(8, 64, 10000.0, rope_scaling=bad_type)  # type: ignore[arg-type]

    @pytest.mark.parametrize(
        "invalid",
        [
            {"rope_type": 123},
            {"rope_type": "linear"},
            {"rope_type": "linear", "factor": 0.0},
            {"rope_type": "linear", "factor": -2.0},
            {"rope_type": "linear", "factor": True},
            {"rope_type": "yarn"},
            {"rope_type": "yarn", "factor": 0.0},
            {"rope_type": "yarn", "factor": 4.0, "original_max_position_embeddings": 0},
            {"rope_type": "yarn", "factor": 4.0, "attention_factor": -1.0},
            {"rope_type": "yarn", "factor": 4.0, "beta_fast": 0.5},
            {"rope_type": "yarn", "factor": 4.0, "beta_fast": 2, "beta_slow": 4},
            {"rope_type": "yarn", "factor": 4.0, "mscale": -1.0},
            {"rope_type": "yarn", "factor": 4.0, "mscale_all_dim": float("nan")},
            {"rope_type": "yarn", "factor": 4.0, "mscale": True},
            {"rope_type": "yarn", "factor": 4.0, "truncate": "false"},
            {"rope_type": "llama3", "factor": 8.0},
            {
                "rope_type": "llama3",
                "factor": 8.0,
                "low_freq_factor": 4.0,
                "high_freq_factor": 4.0,
            },
            {
                "rope_type": "llama3",
                "factor": 8.0,
                "low_freq_factor": 0.0,
                "high_freq_factor": 4.0,
            },
        ],
    )
    def test_invalid_rope_scaling_parameters_raise_value_error(self, invalid):
        with pytest.raises(ValueError):
            Qwen2ModelArgs(rope_scaling=invalid)
        with pytest.raises(ValueError):
            qwen2_precompute_rope_cache(8, 64, 10000.0, rope_scaling=invalid)

    @pytest.mark.parametrize(
        "dim,max_seq_len,base,rope_scaling",
        [
            (5, 64, 10000.0, None),
            (0, 64, 10000.0, None),
            (8, 0, 10000.0, None),
            (8, 64, 0.0, None),
            (8, 64, 1.0, YARN_SCALING),
        ],
    )
    def test_invalid_rope_cache_domain_raises_value_error(
        self, dim, max_seq_len, base, rope_scaling
    ):
        with pytest.raises(ValueError):
            qwen2_precompute_rope_cache(
                dim, max_seq_len, base, rope_scaling=rope_scaling
            )
