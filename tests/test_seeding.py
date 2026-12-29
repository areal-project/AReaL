# SPDX-License-Identifier: Apache-2.0

import os
from unittest.mock import Mock

import numpy as np
import pytest

from areal.utils import seeding


@pytest.mark.parametrize(
    ("combined_seed", "expected"),
    [(2**32 - 1, 2**32 - 1), (2**32, 0), (2**32 + 7, 7)],
)
def test_set_random_seed_wraps_after_adding_rank_offset(
    monkeypatch, combined_seed: int, expected: int
) -> None:
    """Keep the NumPy seed and the seed inherited by child processes in sync."""
    monkeypatch.setenv("PYTHONHASHSEED", "0")
    monkeypatch.setattr(seeding, "_SEED", None)
    monkeypatch.setattr(seeding, "_BASE_SEED", None)
    for backend in ("random", "torch", "transformers", "current_platform"):
        monkeypatch.setattr(seeding, backend, Mock())
    rng = np.random.RandomState()
    monkeypatch.setattr(np.random, "seed", rng.seed)

    key = "trainer2"
    seeding.set_random_seed(combined_seed - seeding._seed_from_key(key), key)

    assert seeding.get_seed() == expected
    assert os.environ["PYTHONHASHSEED"] == str(expected)
    seeding.transformers.set_seed.assert_called_once_with(expected)
    assert rng.random_sample() == np.random.RandomState(expected).random_sample()
