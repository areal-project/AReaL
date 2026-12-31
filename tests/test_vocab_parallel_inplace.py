# SPDX-License-Identifier: Apache-2.0

import pytest
import torch

from areal.utils.functional import vocab_parallel
from areal.utils.functional.vocab_parallel import (
    _inplace_vocab_parallel_logprobs_entropy,
    gather_logprobs_entropy,
)
from areal.utils.functional.vocab_parallel_kernels import (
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


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float64])
@pytest.mark.parametrize("temperature", [0.7, 1.0, 1.5])
def test_regular_entropy_ignores_neginf_logits(dtype: torch.dtype, temperature: float):
    """Masked -inf vocabulary logits must match dropping those columns."""
    base_values = torch.tensor([[1.0, 2.0, -0.5], [0.2, -1.3, 0.7]], dtype=dtype)
    padded_values = torch.cat(
        [base_values, torch.full((2, 1), -float("inf"), dtype=dtype)], dim=-1
    )
    labels = torch.tensor([0, 2])

    base_logits = base_values.clone().requires_grad_(True)
    base_lp, base_ent = gather_logprobs_entropy(
        base_logits, labels, temperature=temperature, reuse_logits=False
    )
    (base_lp.sum() + base_ent.sum()).backward()

    padded_logits = padded_values.clone().requires_grad_(True)
    padded_lp, padded_ent = gather_logprobs_entropy(
        padded_logits, labels, temperature=temperature, reuse_logits=False
    )
    (padded_lp.sum() + padded_ent.sum()).backward()

    assert torch.isfinite(padded_lp).all()
    assert torch.isfinite(padded_ent).all()
    assert torch.isfinite(padded_logits.grad).all()
    torch.testing.assert_close(padded_lp, base_lp, rtol=1e-6, atol=1e-6)
    torch.testing.assert_close(padded_ent, base_ent, rtol=1e-6, atol=1e-6)
    torch.testing.assert_close(
        padded_logits.grad[:, :3], base_logits.grad, rtol=1e-6, atol=1e-6
    )
    assert torch.all(padded_logits.grad[:, 3] == 0)


def test_regular_entropy_propagates_nan_logits():
    """Real NaN logits must not be silently replaced with zero entropy."""
    logits = torch.tensor([[1.0, float("nan"), 2.0]])
    labels = torch.tensor([0])
    _, entropy = gather_logprobs_entropy(logits, labels, reuse_logits=False)
    assert torch.isnan(entropy).all()


def test_vocab_parallel_entropy_ignores_neginf_logits(monkeypatch: pytest.MonkeyPatch):
    """_VocabParallelLogProbsEntropy must match dropping -inf vocab entries."""
    monkeypatch.setattr(vocab_parallel.dist, "get_rank", lambda group=None: 0)
    monkeypatch.setattr(
        vocab_parallel.dist, "all_reduce", lambda tensor, op=None, group=None: None
    )

    base_values = torch.tensor(
        [[1.0, 2.0, -0.5], [0.2, -1.3, 0.7]], dtype=torch.float32
    )
    padded_values = torch.cat(
        [base_values, torch.full((2, 1), -float("inf"), dtype=torch.float32)], dim=-1
    )
    labels = torch.tensor([0, 2])

    base_logits = base_values.clone().requires_grad_(True)
    base_lp, base_ent = vocab_parallel._VocabParallelLogProbsEntropy.apply(
        base_logits, labels, None
    )
    (base_lp.sum() + base_ent.sum()).backward()

    padded_logits = padded_values.clone().requires_grad_(True)
    padded_lp, padded_ent = vocab_parallel._VocabParallelLogProbsEntropy.apply(
        padded_logits, labels, None
    )
    (padded_lp.sum() + padded_ent.sum()).backward()

    assert torch.isfinite(padded_lp).all()
    assert torch.isfinite(padded_ent).all()
    assert torch.isfinite(padded_logits.grad).all()
    torch.testing.assert_close(padded_lp, base_lp, rtol=1e-6, atol=1e-6)
    torch.testing.assert_close(padded_ent, base_ent, rtol=1e-6, atol=1e-6)
    torch.testing.assert_close(
        padded_logits.grad[:, :3], base_logits.grad, rtol=1e-6, atol=1e-6
    )
    assert torch.all(padded_logits.grad[:, 3] == 0)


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
def test_reuse_logits_accepts_full_storage_squeeze_view():
    """Megatron's full-storage squeeze view should reuse its owning FP32 buffer."""
    torch.manual_seed(321)
    leaf = torch.randn(1, 7, 33, device="cuda", requires_grad=True)
    owner = leaf + 0.0
    logits = owner.squeeze(0)
    labels = torch.randint(0, 33, (7,), device="cuda")
    original = logits.detach().clone()

    assert reusable_vocab_parallel_logits(logits) is owner
    logprobs, entropy = gather_logprobs_entropy(
        logits, labels, reuse_logits=True, chunk_size=3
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
