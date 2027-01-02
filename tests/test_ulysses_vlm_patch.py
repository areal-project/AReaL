# SPDX-License-Identifier: Apache-2.0

from contextlib import contextmanager
from unittest.mock import patch

import pytest
import torch
import torch.nn as nn
from transformers.models.qwen3_vl.configuration_qwen3_vl import Qwen3VLConfig
from transformers.models.qwen3_vl.modeling_qwen3_vl import (
    Qwen3VLModel,
    Qwen3VLTextAttention,
    Qwen3VLTextModel,
)

from areal.models.transformers.ulyssess_patch import (
    patch_vlm_for_ulysses_input_slicing,
)


@contextmanager
def _ulysses_sp_context(sp_rank: int, sp_size: int):
    """Simulate Ulysses SP rank/world_size on CPU without initializing torch.distributed."""
    with (
        patch(
            "areal.models.transformers.ulyssess_patch.get_ulysses_sequence_parallel_world_size",
            return_value=sp_size,
        ),
        patch(
            "areal.models.transformers.ulyssess_patch.get_ulysses_sequence_parallel_rank",
            return_value=sp_rank,
        ),
        patch(
            "areal.models.fsdp.ulysses.dist.get_world_size",
            return_value=sp_size,
        ),
        patch(
            "areal.models.fsdp.ulysses.get_ulysses_sequence_parallel_rank",
            return_value=sp_rank,
        ),
    ):
        yield


def _make_patched_capture_model() -> nn.Module:
    class _CaptureTextModel(nn.Module):
        def forward(
            self,
            inputs_embeds=None,
            visual_pos_masks=None,
            deepstack_visual_embeds=None,
            **kwargs,
        ):
            return inputs_embeds, visual_pos_masks, deepstack_visual_embeds

    patch_vlm_for_ulysses_input_slicing(_CaptureTextModel)
    return _CaptureTextModel()


def _make_patched_deepstack_model(num_layers: int) -> nn.Module:
    """Minimal decoder applying HF Qwen3VLTextModel._deepstack_process per layer."""

    class _DeepstackTextModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.scales = nn.ParameterList(
                [nn.Parameter(torch.tensor(1.0 + 0.1 * i)) for i in range(num_layers)]
            )

        def forward(
            self,
            inputs_embeds=None,
            visual_pos_masks=None,
            deepstack_visual_embeds=None,
        ):
            self.last_sliced_deepstack = deepstack_visual_embeds
            hidden_states = inputs_embeds
            for layer_idx, scale in enumerate(self.scales):
                hidden_states = hidden_states * scale
                if (
                    deepstack_visual_embeds is not None
                    and visual_pos_masks is not None
                    and layer_idx < len(deepstack_visual_embeds)
                ):
                    hidden_states = Qwen3VLTextModel._deepstack_process(
                        self,
                        hidden_states,
                        visual_pos_masks,
                        deepstack_visual_embeds[layer_idx],
                    )
            return hidden_states

    patch_vlm_for_ulysses_input_slicing(_DeepstackTextModel)
    return _DeepstackTextModel()


class TestUlyssesDeepstackSlicing:
    def test_multibatch_repro_exact_indices_all_ranks(self):
        """Regression test for #2305: B=2, S=8, SP=2 must select per-sample shard rows."""
        model = _make_patched_capture_model()
        visual_mask = torch.tensor(
            [
                [False, True, True, False, False, True, True, False],
                [True, True, False, False, False, False, True, True],
            ],
            dtype=torch.bool,
        )
        # Flattened row-major order:
        # sample 0: (0,1)->0, (0,2)->1, (0,5)->2, (0,6)->3
        # sample 1: (1,0)->4, (1,1)->5, (1,6)->6, (1,7)->7
        embeds = [
            torch.arange(8, dtype=torch.float32).unsqueeze(-1).expand(8, 4).clone()
        ]
        inputs_embeds = torch.zeros(2, 8, 4)

        expected_by_rank = {
            0: [0.0, 1.0, 4.0, 5.0],
            1: [2.0, 3.0, 6.0, 7.0],
        }
        for rank, expected in expected_by_rank.items():
            with _ulysses_sp_context(rank, sp_size=2):
                _, sliced_mask, sliced_ds = model(
                    inputs_embeds=inputs_embeds,
                    visual_pos_masks=visual_mask,
                    deepstack_visual_embeds=embeds,
                )
            assert sliced_mask.shape == (2, 4)
            assert sliced_ds[0][:, 0].tolist() == expected

    @pytest.mark.parametrize(
        "batch_size,seq_len,sp_size,dtype",
        [
            (1, 12, 2, torch.float32),
            (1, 12, 3, torch.bfloat16),
            (2, 12, 2, torch.float32),
            (2, 12, 3, torch.float32),
            (3, 16, 4, torch.float32),
            (4, 12, 4, torch.bfloat16),
        ],
        ids=[
            "b1-s12-sp2-fp32",
            "b1-s12-sp3-bf16",
            "b2-s12-sp2-fp32",
            "b2-s12-sp3-fp32",
            "b3-s16-sp4-fp32",
            "b4-s12-sp4-bf16",
        ],
    )
    def test_deepstack_forward_and_backward_parity_with_unsharded(
        self, batch_size, seq_len, sp_size, dtype
    ):
        """Sharded forward & summed backward gradients match unsharded Qwen3VLTextModel._deepstack_process."""
        torch.manual_seed(42 + batch_size * 10 + sp_size)
        hidden_dim = 6
        num_layers = 3
        model = _make_patched_deepstack_model(num_layers)

        # Build diverse visual masks: ensure >=2 vision samples when B>=2 so
        # multi-batch non-contiguity is always exercised, and mix in a text-only
        # sample when B>=3.
        visual_mask = torch.rand(batch_size, seq_len) > 0.6
        if batch_size >= 3:
            visual_mask[0, :] = False  # text-only sample mixed with vision samples
            visual_mask[1, 0] = True
            visual_mask[1, -1] = True
            visual_mask[2, 0] = True
            visual_mask[2, -1] = True
        elif batch_size == 2:
            visual_mask[0, 0] = True
            visual_mask[0, -1] = True
            visual_mask[1, 0] = True
            visual_mask[1, -1] = True
        elif not visual_mask.any():
            visual_mask[0, 0] = True
            visual_mask[0, -1] = True

        num_visual = int(visual_mask.sum().item())
        base_inputs = torch.randn(batch_size, seq_len, hidden_dim, dtype=dtype)
        base_deepstack = [
            torch.randn(num_visual, hidden_dim, dtype=dtype) for _ in range(num_layers)
        ]
        grad_out = torch.randn(batch_size, seq_len, hidden_dim, dtype=dtype)

        # Unsharded reference (sp_size=1)
        ref_inputs = base_inputs.clone().requires_grad_(True)
        ref_deepstack = [t.clone().requires_grad_(True) for t in base_deepstack]
        with _ulysses_sp_context(0, sp_size=1):
            ref_out = model(
                inputs_embeds=ref_inputs,
                visual_pos_masks=visual_mask,
                deepstack_visual_embeds=ref_deepstack,
            )
        (ref_out * grad_out).sum().backward()

        # Ulysses SP sharded execution across all ranks
        local_seq = seq_len // sp_size
        sharded_outs = []
        sharded_input_grads = []
        summed_ds_grads = [torch.zeros_like(t) for t in base_deepstack]

        for rank in range(sp_size):
            start = rank * local_seq
            end = start + local_seq
            rank_inputs = base_inputs.clone().requires_grad_(True)
            rank_ds = [t.clone().requires_grad_(True) for t in base_deepstack]

            with _ulysses_sp_context(rank, sp_size=sp_size):
                out_shard = model(
                    inputs_embeds=rank_inputs,
                    visual_pos_masks=visual_mask,
                    deepstack_visual_embeds=rank_ds,
                )

            assert out_shard.shape == (batch_size, local_seq, hidden_dim)
            (out_shard * grad_out[:, start:end, :]).sum().backward()

            sharded_outs.append(out_shard.detach())
            sharded_input_grads.append(rank_inputs.grad[:, start:end, :].detach())
            for layer_idx, ds_tensor in enumerate(rank_ds):
                assert ds_tensor.grad is not None, (
                    f"Rank {rank} layer {layer_idx} lost gradient flow"
                )
                summed_ds_grads[layer_idx] = summed_ds_grads[layer_idx] + ds_tensor.grad

        full_sharded_out = torch.cat(sharded_outs, dim=1)
        full_sharded_input_grad = torch.cat(sharded_input_grads, dim=1)

        torch.testing.assert_close(full_sharded_out, ref_out, rtol=0, atol=0)
        torch.testing.assert_close(
            full_sharded_input_grad, ref_inputs.grad, rtol=0, atol=0
        )
        for layer_idx in range(num_layers):
            torch.testing.assert_close(
                summed_ds_grads[layer_idx],
                ref_deepstack[layer_idx].grad,
                rtol=0,
                atol=0,
            )

    def test_empty_shard_preserves_shape_dtype_and_autograd_flow(self):
        """A rank with 0 visual tokens receives shape (0, D) and still backpropagates zeros."""
        model = _make_patched_deepstack_model(num_layers=2)
        # All visual tokens live in shard 0 ([0:4]); shard 1 ([4:8]) has 0 visual tokens.
        visual_mask = torch.tensor(
            [
                [True, False, True, False, False, False, False, False],
                [False, True, False, False, False, False, False, False],
            ],
            dtype=torch.bool,
        )
        inputs_embeds = torch.randn(2, 8, 5, requires_grad=True)
        ds = [
            torch.randn(3, 5, dtype=torch.bfloat16, requires_grad=True)
            for _ in range(2)
        ]

        with _ulysses_sp_context(sp_rank=1, sp_size=2):
            out = model(
                inputs_embeds=inputs_embeds,
                visual_pos_masks=visual_mask,
                deepstack_visual_embeds=ds,
            )

        assert len(model.last_sliced_deepstack) == 2
        for sliced in model.last_sliced_deepstack:
            assert sliced.shape == (0, 5)
            assert sliced.dtype == torch.bfloat16

        out.sum().backward()

        for t in ds:
            assert t.grad is not None
            assert t.grad.shape == (3, 5)
            assert t.grad.dtype == torch.bfloat16
            assert torch.equal(t.grad, torch.zeros_like(t))

    def test_all_text_batch_zero_visual_tokens_globally(self):
        """All-False visual_pos_masks with empty deepstack embeds runs backward cleanly."""
        model = _make_patched_deepstack_model(num_layers=1)
        visual_mask = torch.zeros(2, 8, dtype=torch.bool)
        inputs_embeds = torch.randn(2, 8, 4, requires_grad=True)
        ds = [torch.empty(0, 4, requires_grad=True)]

        with _ulysses_sp_context(sp_rank=0, sp_size=2):
            out = model(
                inputs_embeds=inputs_embeds,
                visual_pos_masks=visual_mask,
                deepstack_visual_embeds=ds,
            )

        assert model.last_sliced_deepstack[0].shape == (0, 4)
        out.sum().backward()
        assert ds[0].grad is not None
        assert ds[0].grad.shape == (0, 4)

    def test_real_qwen3_vl_model_mixed_image_video_e2e_parity(self, monkeypatch):
        """Real HF Qwen3VLModel with multi-image + video B=2, SP=2 matches unsharded fwd/bwd."""
        torch.manual_seed(0)
        cfg = Qwen3VLConfig(
            text_config={
                "vocab_size": 128,
                "hidden_size": 16,
                "intermediate_size": 32,
                "num_hidden_layers": 2,
                "num_attention_heads": 2,
                "num_key_value_heads": 2,
                "head_dim": 8,
                "max_position_embeddings": 64,
                "rope_parameters": {
                    "rope_type": "default",
                    "rope_theta": 10000.0,
                    "mrope_section": [2, 1, 1],
                },
            },
            vision_config={
                "depth": 2,
                "hidden_size": 16,
                "out_hidden_size": 16,
                "intermediate_size": 32,
                "num_heads": 2,
                "patch_size": 2,
                "temporal_patch_size": 2,
                "spatial_merge_size": 2,
                "in_channels": 3,
                "deepstack_visual_indexes": [0, 1],
            },
            image_token_id=100,
            video_token_id=101,
            vision_start_token_id=102,
            vision_end_token_id=103,
        )
        vlm = Qwen3VLModel(cfg).eval()

        # Zero-residual attention isolates deepstack + MLP per-token computation so
        # SP sharding without distributed all-to-all has exact tokenwise parity.
        def _zero_attn(self, hidden_states, *args, **kwargs):
            return torch.zeros_like(hidden_states), None

        monkeypatch.setattr(Qwen3VLTextAttention, "forward", _zero_attn)
        # Register original forward with monkeypatch so teardown undoes the in-place patch.
        monkeypatch.setattr(Qwen3VLTextModel, "forward", Qwen3VLTextModel.forward)
        patch_vlm_for_ulysses_input_slicing(Qwen3VLTextModel)

        # B=2, S=8, SP=2: sample 0 has 2 images + 1 video across both shards;
        # sample 1 has 1 video + 2 images across both shards.
        input_ids = torch.tensor(
            [
                [1, 100, 2, 101, 3, 100, 4, 5],
                [101, 6, 100, 7, 8, 9, 100, 10],
            ]
        )
        mm_token_type_ids = torch.where(
            input_ids == 100,
            1,
            torch.where(input_ids == 101, 2, 0),
        )
        image_grid_thw = torch.tensor([[1, 2, 2]] * 4)
        video_grid_thw = torch.tensor([[1, 2, 2]] * 2)
        base_pix = torch.randn(16, 24)
        base_vid = torch.randn(8, 24)
        grad_out = torch.randn(2, 8, 16)

        ref_pix = base_pix.clone().requires_grad_(True)
        ref_vid = base_vid.clone().requires_grad_(True)
        with _ulysses_sp_context(0, sp_size=1):
            ref_out = vlm(
                input_ids=input_ids,
                mm_token_type_ids=mm_token_type_ids,
                pixel_values=ref_pix,
                image_grid_thw=image_grid_thw,
                pixel_values_videos=ref_vid,
                video_grid_thw=video_grid_thw,
            ).last_hidden_state
        (ref_out * grad_out).sum().backward()

        sharded_outs = []
        summed_pix_grad = torch.zeros_like(base_pix)
        summed_vid_grad = torch.zeros_like(base_vid)
        for rank in range(2):
            vlm.zero_grad(set_to_none=True)
            rank_pix = base_pix.clone().requires_grad_(True)
            rank_vid = base_vid.clone().requires_grad_(True)
            with _ulysses_sp_context(rank, sp_size=2):
                out_shard = vlm(
                    input_ids=input_ids,
                    mm_token_type_ids=mm_token_type_ids,
                    pixel_values=rank_pix,
                    image_grid_thw=image_grid_thw,
                    pixel_values_videos=rank_vid,
                    video_grid_thw=video_grid_thw,
                ).last_hidden_state
            (out_shard * grad_out[:, rank * 4 : (rank + 1) * 4, :]).sum().backward()
            sharded_outs.append(out_shard.detach())
            summed_pix_grad = summed_pix_grad + rank_pix.grad
            summed_vid_grad = summed_vid_grad + rank_vid.grad

        torch.testing.assert_close(
            torch.cat(sharded_outs, dim=1), ref_out, rtol=1e-5, atol=1e-5
        )
        torch.testing.assert_close(summed_pix_grad, ref_pix.grad, rtol=1e-5, atol=1e-5)
        torch.testing.assert_close(summed_vid_grad, ref_vid.grad, rtol=1e-5, atol=1e-5)

    def test_stacked_tensor_tuple_all_true_short_seq_and_inference_mode(self):
        """Handles stacked 3D tensor/tuple deepstack, all-True mask, S < SP, and inference_mode."""
        model = _make_patched_capture_model()

        # Stacked 3D tensor (L=2, N=4, D=3) and tuple input with all-True B=2, S=2 mask
        all_true = torch.ones(2, 2, dtype=torch.bool)
        stacked = torch.arange(24, dtype=torch.float32).reshape(2, 4, 3)
        with _ulysses_sp_context(sp_rank=1, sp_size=2):
            _, _, sliced_from_tensor = model(
                inputs_embeds=torch.zeros(2, 2, 3),
                visual_pos_masks=all_true,
                deepstack_visual_embeds=stacked,
            )
            _, _, sliced_from_tuple = model(
                inputs_embeds=torch.zeros(2, 2, 3),
                visual_pos_masks=all_true,
                deepstack_visual_embeds=(stacked[0], stacked[1]),
            )
        # All-True (2, 2) -> flat indices: (0,0)=0, (0,1)=1, (1,0)=2, (1,1)=3; rank 1 gets [1, 3]
        assert len(sliced_from_tensor) == 2
        torch.testing.assert_close(sliced_from_tensor[0], stacked[0, [1, 3]])
        torch.testing.assert_close(sliced_from_tensor[1], stacked[1, [1, 3]])
        torch.testing.assert_close(sliced_from_tuple[0], sliced_from_tensor[0])
        torch.testing.assert_close(sliced_from_tuple[1], sliced_from_tensor[1])

        # S < SP (local_seq_len == 0) inside torch.inference_mode()
        short_mask = torch.tensor([[True, False], [False, True]], dtype=torch.bool)
        embeds = [torch.randn(2, 3)]
        with torch.inference_mode(), _ulysses_sp_context(sp_rank=0, sp_size=4):
            _, sliced_mask, sliced_short = model(
                inputs_embeds=torch.zeros(2, 2, 3),
                visual_pos_masks=short_mask,
                deepstack_visual_embeds=embeds,
            )
        assert sliced_mask.shape == (2, 0)
        assert sliced_short[0].shape == (0, 3)

    def test_non_bool_mask_and_non_contiguous_inputs(self):
        """uint8 0/1 masks and transposed/expanded tensors slice identically to contiguous bool."""
        model = _make_patched_capture_model()
        # Non-contiguous transposed mask with uint8 dtype
        base_mask = torch.tensor(
            [
                [0, 1],
                [1, 1],
                [1, 0],
                [0, 0],
                [0, 0],
                [1, 0],
                [1, 1],
                [0, 1],
            ],
            dtype=torch.uint8,
        ).T
        assert not base_mask.is_contiguous()

        # Non-contiguous expanded deepstack tensor
        non_contig_embed = (
            torch.arange(8, dtype=torch.float32).unsqueeze(-1).expand(8, 4)
        )
        assert not non_contig_embed.is_contiguous()

        with _ulysses_sp_context(sp_rank=0, sp_size=2):
            _, _, sliced_ds = model(
                inputs_embeds=torch.zeros(2, 8, 4),
                visual_pos_masks=base_mask,
                deepstack_visual_embeds=[non_contig_embed],
            )
        assert sliced_ds[0][:, 0].tolist() == [0.0, 1.0, 4.0, 5.0]

    def test_non_divisible_seq_len_matches_slice_input_tensor_window(self):
        """When seq_len % sp_size != 0, deepstack selection matches slice_input_tensor(padding=False)."""
        model = _make_patched_capture_model()
        # B=2, S=5, SP=2 -> local_seq=2; rank 0 gets [0:2], rank 1 gets [2:4], col 4 dropped
        visual_mask = torch.tensor(
            [
                [True, False, True, False, True],  # indices 0, 1, 2
                [False, True, False, True, True],  # indices 3, 4, 5
            ],
            dtype=torch.bool,
        )
        embeds = [torch.arange(6, dtype=torch.float32).unsqueeze(-1).expand(6, 3)]

        for rank, expected in [(0, [0.0, 3.0]), (1, [1.0, 4.0])]:
            with _ulysses_sp_context(rank, sp_size=2):
                _, sliced_mask, sliced_ds = model(
                    inputs_embeds=torch.zeros(2, 5, 3),
                    visual_pos_masks=visual_mask,
                    deepstack_visual_embeds=embeds,
                )
            assert sliced_ds[0].shape[0] == int(sliced_mask.sum().item())
            assert sliced_ds[0][:, 0].tolist() == expected

    def test_passthrough_when_sp_size_is_one_or_deepstack_empty_or_none(self):
        """sp_size=1 leaves inputs untouched; empty list returns []; None stays None."""
        model = _make_patched_capture_model()
        visual_mask = torch.tensor(
            [[True, False, True, False], [False, True, False, True]]
        )
        inputs_embeds = torch.randn(2, 4, 3)
        embeds = [torch.randn(4, 3)]

        with _ulysses_sp_context(0, sp_size=1):
            out_in, out_mask, out_ds = model(
                inputs_embeds=inputs_embeds,
                visual_pos_masks=visual_mask,
                deepstack_visual_embeds=embeds,
            )
        assert out_in is inputs_embeds
        assert out_mask is visual_mask
        assert out_ds is embeds

        with _ulysses_sp_context(0, sp_size=2):
            _, _, empty_ds = model(
                inputs_embeds=inputs_embeds,
                visual_pos_masks=visual_mask,
                deepstack_visual_embeds=[],
            )
            _, _, none_ds = model(
                inputs_embeds=inputs_embeds,
                visual_pos_masks=visual_mask,
                deepstack_visual_embeds=None,
            )
        assert empty_ds == []
        assert none_ds is None

    def test_mismatched_embed_count_raises_value_error(self):
        """Mismatch between deepstack embed rows and visual_pos_masks True count fails fast."""
        model = _make_patched_capture_model()
        visual_mask = torch.tensor(
            [[True, False, True, False], [False, True, False, True]], dtype=torch.bool
        )
        # visual_mask has 4 True entries, but embed only has 3 rows
        bad_embeds = [torch.randn(3, 4)]

        with _ulysses_sp_context(0, sp_size=2):
            with pytest.raises(
                ValueError, match="does not match visual_pos_masks count"
            ):
                model(
                    inputs_embeds=torch.zeros(2, 4, 4),
                    visual_pos_masks=visual_mask,
                    deepstack_visual_embeds=bad_embeds,
                )

    def test_needs_initial_slice_resets_after_exception(self):
        """If the wrapped forward raises, _needs_initial_slice resets so subsequent calls still slice."""

        class _FlakyModel(nn.Module):
            def __init__(self):
                super().__init__()
                self.fail_next = True

            def forward(
                self,
                inputs_embeds=None,
                visual_pos_masks=None,
                deepstack_visual_embeds=None,
            ):
                if self.fail_next:
                    self.fail_next = False
                    raise RuntimeError("transient error")
                return inputs_embeds, visual_pos_masks, deepstack_visual_embeds

        patch_vlm_for_ulysses_input_slicing(_FlakyModel)
        model = _FlakyModel()
        visual_mask = torch.tensor(
            [[True, False, True, False], [False, True, False, True]], dtype=torch.bool
        )
        embeds = [torch.arange(4, dtype=torch.float32).unsqueeze(-1).expand(4, 2)]

        with _ulysses_sp_context(0, sp_size=2):
            with pytest.raises(RuntimeError, match="transient error"):
                model(
                    inputs_embeds=torch.zeros(2, 4, 2),
                    visual_pos_masks=visual_mask,
                    deepstack_visual_embeds=embeds,
                )
            _, sliced_mask, sliced_ds = model(
                inputs_embeds=torch.zeros(2, 4, 2),
                visual_pos_masks=visual_mask,
                deepstack_visual_embeds=embeds,
            )
        assert sliced_mask.shape == (2, 2)
        assert sliced_ds[0][:, 0].tolist() == [0.0, 2.0]
