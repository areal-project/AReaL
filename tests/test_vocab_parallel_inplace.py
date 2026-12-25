# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from areal.utils.functional import vocab_parallel
from areal.utils.functional.vocab_parallel import (
    _inplace_vocab_parallel_logprobs_entropy,
    gather_logprobs_entropy,
)
from areal.utils.functional.vocab_parallel_kernels import (
    TRITON_AVAILABLE,
    reusable_vocab_parallel_logits,
)

CUDA_AVAILABLE = torch.cuda.is_available()


def test_gather_logprobs_forwards_explicit_chunk_size(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The public helper must honor its explicit chunk-size argument."""
    captured: dict[str, int] = {}
    expected = torch.zeros(5)

    def fake_chunked_gather(
        logits: torch.Tensor,
        labels: torch.Tensor,
        temperature: float,
        chunk_size: int,
    ) -> torch.Tensor:
        del logits, labels, temperature
        captured["chunk_size"] = chunk_size
        return expected

    monkeypatch.setattr(
        vocab_parallel,
        "_chunked_gather_logprobs",
        fake_chunked_gather,
    )

    result = vocab_parallel.gather_logprobs(
        torch.randn(5, 7),
        torch.arange(5),
        chunk_size=3,
    )

    assert result is expected
    assert captured == {"chunk_size": 3}


def _reference(
    logits: torch.Tensor, labels: torch.Tensor, temperature: float
) -> tuple[torch.Tensor, torch.Tensor]:
    log_probs = torch.log_softmax(logits / temperature, dim=-1)
    probabilities = log_probs.exp()
    selected = log_probs.gather(-1, labels.unsqueeze(-1)).squeeze(-1)
    entropy = -(probabilities * log_probs).sum(dim=-1)
    return selected, entropy


def _autograd_node_names(output: torch.Tensor) -> set[str]:
    names: set[str] = set()
    pending = [output.grad_fn]
    while pending:
        node = pending.pop()
        if node is None or type(node).__name__ in names:
            continue
        names.add(type(node).__name__)
        pending.extend(next_node for next_node, _ in node.next_functions)
    return names


def test_regular_entropy_path_remains_differentiable():
    """The safe fallback must preserve entropy-only loss gradients."""
    torch.manual_seed(456)
    logits = torch.randn(7, 31, dtype=torch.float32, requires_grad=True)
    labels = torch.randint(0, logits.size(-1), (7,))
    reference_logits = logits.detach().clone().requires_grad_(True)

    _, entropy = gather_logprobs_entropy(logits, labels, reuse_logits=False)
    _, reference_entropy = _reference(reference_logits, labels, temperature=1.0)

    assert entropy.requires_grad
    entropy.sum().backward()
    reference_entropy.sum().backward()
    torch.testing.assert_close(
        logits.grad,
        reference_logits.grad,
        rtol=1e-5,
        atol=1e-6,
    )


@pytest.mark.parametrize("enabled", [True, False])
def test_fsdp_forwards_fused_logprobs_entropy_config(enabled: bool):
    """The regular actor path forwards the default and the explicit opt-out."""
    from areal.api.cli_args import TrainEngineConfig
    from areal.engine import fsdp_engine

    engine = fsdp_engine.FSDPEngine.__new__(fsdp_engine.FSDPEngine)
    engine.config = TrainEngineConfig(logprobs_chunk_size=3, temperature=0.7)
    if not enabled:
        engine.config.enable_fused_logprobs_entropy = False
    engine.parallel_helper = SimpleNamespace(tp_size=1, sp_size=1)
    torch.manual_seed(76)
    logits = torch.randn(7, 33, requires_grad=True)
    tokens = torch.arange(7)
    reference = logits.detach().clone().requires_grad_()
    expected = _reference(reference, tokens.roll(-1), 0.7)

    with patch.object(
        fsdp_engine, "gather_logprobs_entropy", wraps=gather_logprobs_entropy
    ) as gather:
        actual = engine._compute_logprobs_entropy(logits, {"input_ids": tokens[None]})
    assert gather.call_args.kwargs["enable_fused_logprobs_entropy"] is enabled
    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=2e-5)
    for lp, entropy in (actual, expected):
        (lp + entropy).sum().backward()
    torch.testing.assert_close(logits.grad, reference.grad, rtol=1e-5, atol=2e-5)


@pytest.mark.skipif(not CUDA_AVAILABLE, reason="CUDA is required for Triton kernels")
@pytest.mark.parametrize("temperature", [0.7, 1.0, 1.5])
def test_inplace_vocab_parallel_matches_reference_and_reuses_storage(
    temperature: float,
):
    """The fused path should preserve results while reusing logits storage."""
    torch.manual_seed(123)
    device = torch.device("cuda")
    original = torch.randn(17, 1537, dtype=torch.float32, device=device)
    labels = torch.randint(0, original.size(-1), (17,), device=device)
    logprob_weights = torch.randn(17, device=device)
    logprob_weights[::3] = 0.0

    reference_logits = original.clone().requires_grad_(True)
    expected_logprobs, expected_entropy = _reference(
        reference_logits, labels, temperature
    )
    expected_loss = (expected_logprobs * logprob_weights).sum()
    expected_loss.backward()

    logits_leaf = original.clone().requires_grad_(True)
    logits = logits_leaf + 0.0
    storage_ptr = logits.data_ptr()
    logprobs, entropy = _inplace_vocab_parallel_logprobs_entropy(
        logits,
        labels,
        tp_group=None,
        temperature=temperature,
        chunk_size=5,
    )

    assert logits.data_ptr() == storage_ptr
    torch.testing.assert_close(
        logits.sum(dim=-1),
        torch.ones(17, device=device),
        rtol=1e-6,
        atol=1e-6,
    )
    torch.testing.assert_close(logprobs, expected_logprobs, rtol=1e-5, atol=2e-5)
    torch.testing.assert_close(entropy, expected_entropy, rtol=1e-5, atol=2e-5)
    assert not entropy.requires_grad
    assert "SliceBackward0" not in _autograd_node_names(logprobs)

    loss = (logprobs * logprob_weights).sum()
    loss.backward()

    torch.testing.assert_close(
        logits_leaf.grad, reference_logits.grad, rtol=1e-5, atol=2e-5
    )
    torch.testing.assert_close(
        logits_leaf.grad[::3],
        torch.zeros_like(logits_leaf.grad[::3]),
        rtol=0.0,
        atol=0.0,
    )


@pytest.mark.skipif(not CUDA_AVAILABLE, reason="CUDA is required for Triton kernels")
@pytest.mark.parametrize("temperature", [0.0, -1.0, float("inf"), float("nan")])
def test_inplace_vocab_parallel_rejects_invalid_temperature(temperature: float):
    """Temperature must define a valid softmax distribution."""
    logits = torch.randn(2, 8, device="cuda")
    labels = torch.tensor([0, 1], device="cuda")

    with pytest.raises(ValueError, match="temperature must be positive"):
        _inplace_vocab_parallel_logprobs_entropy(
            logits, labels, tp_group=None, temperature=temperature
        )


@pytest.mark.skipif(not CUDA_AVAILABLE, reason="CUDA is required for Triton kernels")
@pytest.mark.parametrize("enabled", [True, False])
def test_reuse_logits_accepts_full_storage_squeeze_view(enabled: bool):
    """Megatron's full-storage squeeze view should reuse its owning FP32 buffer."""
    torch.manual_seed(321)
    leaf = torch.randn(1, 7, 33, device="cuda", requires_grad=True)
    owner = leaf + 0.0
    logits = owner.squeeze(0)
    labels = torch.randint(0, 33, (7,), device="cuda")
    original = logits.detach().clone()

    assert reusable_vocab_parallel_logits(logits) is owner
    logprobs, entropy = gather_logprobs_entropy(
        logits,
        labels,
        reuse_logits=True,
        chunk_size=3,
        enable_fused_logprobs_entropy=enabled,
    )

    expected_logprobs, expected_entropy = _reference(original, labels, 1.0)
    torch.testing.assert_close(logprobs, expected_logprobs, rtol=1e-5, atol=2e-5)
    torch.testing.assert_close(entropy, expected_entropy, rtol=1e-5, atol=2e-5)
    assert owner.data_ptr() == logits.data_ptr()
    assert not entropy.requires_grad
    logprobs.sum().backward()
    assert leaf.grad is not None


@pytest.mark.skipif(not CUDA_AVAILABLE, reason="CUDA is required for Triton kernels")
def test_reuse_logits_rejects_partial_view():
    """A partial view must not be mutated through the destructive fast path."""
    leaf = torch.randn(1, 7, 33, device="cuda", requires_grad=True)
    owner = leaf + 0.0
    partial_view = owner[:, :-1].squeeze(0)

    assert reusable_vocab_parallel_logits(partial_view) is None


@pytest.mark.gpu
@pytest.mark.skipif(
    not CUDA_AVAILABLE or torch.version.cuda is None,
    reason="NVIDIA CUDA is required for Triton kernels",
)
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
@pytest.mark.parametrize("chunk_size", [1, 5, 17, 32])
def test_chunked_cuda_training_preserves_logits_and_entropy_gradients(
    dtype, chunk_size
):
    """One graph node must cover every chunk, including partial vocabulary tiles."""
    pytest.importorskip("triton")
    torch.manual_seed(73)
    original = torch.randn(17, 1537, dtype=dtype, device="cuda")
    original[0, 0] = 1000
    original[1, 0] = -1000
    labels = torch.arange(34, device="cuda")[::2]
    labels[-1] = original.shape[-1] - 1
    logits = original.clone().requires_grad_()
    reference = original.clone().requires_grad_()
    expected = _reference(reference.float(), labels, 0.7)
    actual = gather_logprobs_entropy(
        logits, labels, temperature=0.7, chunk_size=chunk_size
    )
    assert "SliceBackward0" not in _autograd_node_names(actual[0])
    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=2e-5)

    # Exercise each absent output gradient, non-contiguous loss weights and
    # repeated backwards through a graph shared with other logits consumers.
    weights = torch.randn(17, 2, device="cuda")
    weights[::3] = 0
    for indices in ((0,), (1,), (0, 1)):

        def gradient(outputs, inputs):
            loss = sum((outputs[i] * weights[:, i]).sum() for i in indices)
            return torch.autograd.grad(loss, inputs, retain_graph=True)[0]

        torch.testing.assert_close(
            gradient(actual, logits),
            gradient(expected, reference),
            rtol=1e-5 if dtype == torch.float32 else 1e-2,
            atol=2e-5,
        )
    torch.testing.assert_close(logits, original, rtol=0, atol=0)


@pytest.mark.multi_gpu
@pytest.mark.skipif(
    torch.version.cuda is None or torch.cuda.device_count() < 2,
    reason="Two NVIDIA GPUs are required",
)
def test_gather_logprobs_entropy_uses_logits_device():
    """Triton must use the input device and restore the caller's current device."""
    pytest.importorskip("triton")
    torch.manual_seed(74)
    with torch.cuda.device(0):
        logits = torch.randn(7, 1537, device="cuda:1", requires_grad=True)
        labels = torch.arange(7, device=logits.device)
        reference = logits.detach().clone().requires_grad_()
        expected = _reference(reference, labels, 1.0)

        actual = gather_logprobs_entropy(logits, labels, chunk_size=3)
        assert torch.cuda.current_device() == 0
        assert "_FusedVocabParallelLogProbsEntropyBackward" in _autograd_node_names(
            actual[0]
        )
        torch.testing.assert_close(actual, expected, rtol=1e-5, atol=2e-5)
        (actual[0] + actual[1]).sum().backward()
        assert torch.cuda.current_device() == 0
        (expected[0] + expected[1]).sum().backward()
        torch.testing.assert_close(logits.grad, reference.grad, rtol=1e-5, atol=2e-5)


@pytest.mark.gpu
@pytest.mark.skipif(
    not CUDA_AVAILABLE or torch.version.cuda is None, reason="NVIDIA CUDA is required"
)
def test_gather_logprobs_entropy_allows_inplace_masking():
    """Direct callers can mask both fresh outputs in place before backward."""
    pytest.importorskip("triton")
    torch.manual_seed(75)
    logits = torch.randn(7, 33, device="cuda", requires_grad=True)
    labels = torch.arange(7, device=logits.device)
    reference = logits.detach().clone().requires_grad_()
    expected_lp, expected_entropy = _reference(reference, labels, 1.0)
    lp_mask, entropy_mask = labels % 2 == 0, labels % 3 == 0

    logprobs, entropy = gather_logprobs_entropy(logits, labels, chunk_size=3)
    assert "_FusedVocabParallelLogProbsEntropyBackward" in _autograd_node_names(
        logprobs
    )
    logprobs.masked_fill_(lp_mask, 0)
    entropy.masked_fill_(entropy_mask, 0)
    expected_lp = expected_lp.masked_fill(lp_mask, 0)
    expected_entropy = expected_entropy.masked_fill(entropy_mask, 0)
    torch.testing.assert_close(logprobs, expected_lp, rtol=1e-5, atol=2e-5)
    torch.testing.assert_close(entropy, expected_entropy, rtol=1e-5, atol=2e-5)
    (logprobs + entropy).sum().backward()
    (expected_lp + expected_entropy).sum().backward()
    torch.testing.assert_close(logits.grad, reference.grad, rtol=1e-5, atol=2e-5)


@pytest.mark.gpu
@pytest.mark.skipif(
    not CUDA_AVAILABLE or torch.version.cuda is None, reason="NVIDIA CUDA is required"
)
@pytest.mark.parametrize("enabled", [True, False])
def test_strided_cuda_logits_preserve_gradients(enabled: bool):
    """A non-contiguous vocabulary view stays differentiable and read-only."""
    torch.manual_seed(37)
    base = torch.randn(11, 130, device="cuda", requires_grad=True)
    logits = base[:, ::2]
    reference = logits.detach().clone().requires_grad_()
    labels = torch.arange(11, device="cuda", dtype=torch.int32)
    expected = _reference(reference, labels.long(), 1.0)
    actual = gather_logprobs_entropy(
        logits, labels, chunk_size=4, enable_fused_logprobs_entropy=enabled
    )
    nodes = _autograd_node_names(actual[0])
    assert ("_FusedVocabParallelLogProbsEntropyBackward" in nodes) is (
        enabled and TRITON_AVAILABLE
    )
    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=2e-5)
    sum(t.sum() for t in actual).backward()
    sum(t.sum() for t in expected).backward()
    torch.testing.assert_close(base.grad[:, ::2], reference.grad, rtol=1e-5, atol=2e-5)
    torch.testing.assert_close(logits, reference, rtol=0, atol=0)


@pytest.mark.gpu
@pytest.mark.skipif(
    not CUDA_AVAILABLE or torch.version.cuda is None, reason="NVIDIA CUDA is required"
)
@pytest.mark.parametrize("reuse_logits", [False, True])
def test_masked_logits_have_zero_entropy_contribution(reuse_logits):
    """Masked words have zero mass, even with only one valid word in a row."""
    pytest.importorskip("triton")
    torch.manual_seed(92)
    original = torch.randn(5, 1537, device="cuda")
    original[0, 8:] = -torch.inf
    original[1, :-1] = -torch.inf
    original[2:, 1::2] = -torch.inf
    labels = torch.tensor([0, 1536, 4, 6, 8], device="cuda")
    mask = original.isneginf()
    # A finite sentinel underflows to exactly zero probability in FP32.
    reference = original.masked_fill(mask, -1e4).requires_grad_()
    expected = _reference(reference, labels, 0.7)
    leaf = original.clone().requires_grad_()
    actual = gather_logprobs_entropy(
        leaf + 0.0, labels, temperature=0.7, chunk_size=3, reuse_logits=reuse_logits
    )
    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=2e-5)
    for lp, entropy in (actual, expected):
        loss = lp.sum() if reuse_logits else lp.sum() + entropy.sum()
        loss.backward()
    torch.testing.assert_close(leaf.grad, reference.grad, rtol=1e-5, atol=2e-5)
    torch.testing.assert_close(
        leaf.grad[mask], torch.zeros_like(leaf.grad[mask]), rtol=0, atol=0
    )


@pytest.mark.gpu
@pytest.mark.skipif(not CUDA_AVAILABLE, reason="CUDA is required")
def test_compiled_gather_logprobs_entropy():
    """An outer compiled loss should retain the graph-friendly PyTorch path."""
    torch.manual_seed(93)
    logits = torch.randn(7, 33, device="cuda", requires_grad=True)
    labels = torch.arange(7, device="cuda")
    reference = logits.detach().clone().requires_grad_()
    compiled = torch.compile(
        gather_logprobs_entropy, backend="aot_eager", fullgraph=True
    )
    actual = compiled(logits, labels, temperature=0.7, chunk_size=3)
    expected = _reference(reference, labels, 0.7)
    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=2e-5)
    for lp, entropy in (actual, expected):
        (lp + entropy).sum().backward()
    torch.testing.assert_close(logits.grad, reference.grad, rtol=1e-5, atol=2e-5)
