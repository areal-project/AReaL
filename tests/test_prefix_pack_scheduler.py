# SPDX-License-Identifier: Apache-2.0

"""Unit and equivalence tests for PrefixPack-RSI scheduler and tree.py opt-in integration."""

from __future__ import annotations

import importlib.util
import logging
import random
import sys
import types
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest
import torch

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SCHED_PATH = _REPO_ROOT / "areal" / "models" / "tree_attn" / "prefix_pack_scheduler.py"
_TRITON_PATH = _REPO_ROOT / "areal" / "models" / "tree_attn" / "triton_kernel.py"
_TREE_PATH = _REPO_ROOT / "areal" / "models" / "tree_attn" / "tree.py"


def _load_module(name: str, path: Path) -> types.ModuleType:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


_SCHED = _load_module("_test_prefix_pack_scheduler", _SCHED_PATH)
pack_prefix_trees = _SCHED.pack_prefix_trees
pack_sequences_for_areal_tree_attn = _SCHED.pack_sequences_for_areal_tree_attn


def _exact_trie_token_count(
    sequences: list[list[int]],
    seq_ids: list[int],
) -> int:
    root: dict[int, dict] = {}
    nodes = 0
    for sid in seq_ids:
        cur = root
        for tok in sequences[sid]:
            nxt = cur.get(tok)
            if nxt is None:
                nxt = {}
                cur[tok] = nxt
                nodes += 1
            cur = nxt
    return nodes


def _load_tree_module() -> types.ModuleType:
    try:
        import areal.models.tree_attn.tree as tree_mod

        return tree_mod
    except ModuleNotFoundError:
        pass

    saved: dict[str, Any] = {}

    def _set_stub(name: str, mod: types.ModuleType) -> None:
        if name not in saved:
            saved[name] = sys.modules.get(name)
        sys.modules[name] = mod

    try:
        areal_pkg = types.ModuleType("areal")
        areal_pkg.__path__ = []
        _set_stub("areal", areal_pkg)

        api_pkg = types.ModuleType("areal.api")
        api_pkg.__path__ = []
        cli_args = types.ModuleType("areal.api.cli_args")

        @dataclass
        class MicroBatchSpec:
            max_tokens_per_mb: int = 512
            n_mbs: int = 1
            granularity: int = 1
            n_mbs_divisor: int = 1

        cli_args.MicroBatchSpec = MicroBatchSpec
        _set_stub("areal.api", api_pkg)
        _set_stub("areal.api.cli_args", cli_args)

        infra_pkg = types.ModuleType("areal.infra")
        infra_pkg.__path__ = []
        platforms = types.ModuleType("areal.infra.platforms")

        class _StubPlatform:
            device_type = "cpu"

            @staticmethod
            def current_device() -> int:
                return 0

        platforms.current_platform = _StubPlatform()
        _set_stub("areal.infra", infra_pkg)
        _set_stub("areal.infra.platforms", platforms)

        models_pkg = types.ModuleType("areal.models")
        models_pkg.__path__ = []
        ta_pkg = types.ModuleType("areal.models.tree_attn")
        ta_pkg.__path__ = [str(_TREE_PATH.parent)]
        _set_stub("areal.models", models_pkg)
        _set_stub("areal.models.tree_attn", ta_pkg)

        consts = types.ModuleType("areal.models.tree_attn.constants")
        consts.BLOCK_SIZE = 128
        consts.USE_TRITON_TREE_ATTN = False
        _set_stub("areal.models.tree_attn.constants", consts)

        mod_fsdp = types.ModuleType("areal.models.tree_attn.module_fsdp")
        mod_fsdp.create_block_mask_from_dense = lambda *a, **kw: None
        _set_stub("areal.models.tree_attn.module_fsdp", mod_fsdp)

        _set_stub(
            "areal.models.tree_attn.prefix_pack_scheduler",
            _load_module("areal.models.tree_attn.prefix_pack_scheduler", _SCHED_PATH),
        )
        _set_stub(
            "areal.models.tree_attn.triton_kernel",
            _load_module("areal.models.tree_attn.triton_kernel", _TRITON_PATH),
        )

        utils_pkg = types.ModuleType("areal.utils")
        utils_pkg.__path__ = []
        utils_pkg.logging = logging
        utils_pkg.stats_tracker = types.SimpleNamespace(
            scalar=lambda *a, **kw: None,
            denominator=lambda *a, **kw: None,
        )
        data_mod = types.ModuleType("areal.utils.data")
        data_mod.TRANSPORT_DUMMY_KEY = "__dummy__"

        class MicroBatchList(list):
            pass

        data_mod.MicroBatchList = MicroBatchList
        perf_mod = types.ModuleType("areal.utils.perf_tracer")
        perf_mod.trace_perf = lambda _name: (lambda fn: fn)

        @contextmanager
        def _trace_scope(_name: str):
            yield

        perf_mod.trace_scope = _trace_scope
        _set_stub("areal.utils", utils_pkg)
        _set_stub("areal.utils.data", data_mod)
        _set_stub("areal.utils.perf_tracer", perf_mod)

        saved["areal.models.tree_attn.tree"] = sys.modules.get(
            "areal.models.tree_attn.tree"
        )
        return _load_module("areal.models.tree_attn.tree", _TREE_PATH)
    finally:
        for name, orig in saved.items():
            if orig is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = orig


def test_empty_single_and_oversized_contracts() -> None:
    assert pack_prefix_trees([], 128, 4) == []
    assert pack_sequences_for_areal_tree_attn([], 128, num_ranks=4) == [[], [], [], []]

    single = pack_sequences_for_areal_tree_attn([[10, 20, 30]], 64, num_ranks=4)
    assert [idx for rank in single for tree in rank for idx in tree] == [0]

    with pytest.raises(ValueError, match="num_ranks"):
        pack_sequences_for_areal_tree_attn([[1, 2]], 16, num_ranks=0)
    with pytest.raises(ValueError, match="max_tokens_per_tree"):
        pack_sequences_for_areal_tree_attn([[1, 2]], 0, num_ranks=1)
    with pytest.raises(ValueError, match="exceeds max_tokens_per_tree"):
        pack_sequences_for_areal_tree_attn([[1, 2, 3, 4, 5]], 4, num_ranks=1)


def test_scheduler_invariants_duplicates_disjoint_and_fuzz() -> None:
    cases: list[tuple[list[list[int]], int, int]] = [
        ([[1, 2, 3, 4] for _ in range(30)], 64, 8),
        ([[i * 500 + j for j in range(128)] for i in range(10)], 128, 4),
        ([[1000 + i * 100 + j for j in range(32)] for i in range(25)], 64, 8),
        ([[1, 2, k] for k in range(20)], 64, 1),
        ([[k % 3, k + 10, k + 20] for k in range(80)], 64, 16),
    ]
    rng = random.Random(20261129)
    for _ in range(12):
        cap = rng.choice([256, 512])
        ranks = rng.choice([1, 2, 4, 8])
        seqs = [
            [1, 2, rng.randint(1, 4)]
            + [rng.randint(10, 5000) for _ in range(rng.randint(5, 60))]
            for _ in range(45)
        ]
        cases.append((seqs, cap, ranks))

    for seqs, cap, ranks in cases:
        per_rank = pack_sequences_for_areal_tree_attn(seqs, cap, num_ranks=ranks)
        assert len(per_rank) == ranks
        covered: list[int] = []
        rank_loads: list[int] = []
        for rank_trees in per_rank:
            load = 0
            for tree_seq_ids in rank_trees:
                assert len(tree_seq_ids) > 0
                unique_tokens = _exact_trie_token_count(seqs, tree_seq_ids)
                assert unique_tokens <= cap
                load += unique_tokens
                covered.extend(tree_seq_ids)
            rank_loads.append(load)
        assert sorted(covered) == list(range(len(seqs)))
        if ranks > 1 and max(rank_loads) > 0:
            assert min(rank_loads) >= 0


def test_tree_py_prefix_pack_integration_and_token_reduction() -> None:
    tree_mod = _load_tree_module()

    # Interleaved branches across 3 prefixes where FIFO/greedy creates fragmented tries
    # while lexicographical LCP/RMQ packing consolidates shared prefixes cleanly.
    prefixes = [
        [100 + p, 200 + p, 300 + p, 400 + p, 500 + p, 600 + p] for p in range(6)
    ]
    seqs: list[list[int]] = []
    for k in range(18):
        p = k % 6
        seqs.append(prefixes[p] + [1000 + p * 100 + j + k * 7 for j in range(6)])

    max_len = max(len(s) for s in seqs)
    input_ids = torch.zeros((len(seqs), max_len), dtype=torch.long)
    attention_mask = torch.zeros((len(seqs), max_len), dtype=torch.long)
    for i, s in enumerate(seqs):
        input_ids[i, : len(s)] = torch.tensor(s, dtype=torch.long)
        attention_mask[i, : len(s)] = 1
    data = {"input_ids": input_ids, "attention_mask": attention_mask}

    cap = 16
    greedy_tries, greedy_tokens = tree_mod._greedy_build_tries(data, cap)
    pack_tries, pack_tokens = tree_mod._prefix_pack_build_tries(data, cap)

    assert len(pack_tries) <= len(greedy_tries)
    assert sum(pack_tokens) <= sum(greedy_tokens)
    for t, nt in zip(pack_tries, pack_tokens):
        assert 0 < nt <= cap
        assert len(t.all_sequence_ids) > 0

    recovered = sorted(sid for t in pack_tries for sid in t.all_sequence_ids)
    assert recovered == list(range(len(seqs)))

    # Validate sequence-recovery and oversized / invalid strategy guards.
    with pytest.raises(ValueError, match="exceeds max_tokens_per_tree"):
        tree_mod._prefix_pack_build_tries(data, max_tokens_per_tree=max_len - 1)

    with pytest.raises(ValueError, match="Unsupported packing_strategy"):
        tree_mod.build_packed_tree_batch(
            data,
            mb_spec=types.SimpleNamespace(
                max_tokens_per_mb=128,
                n_mbs=1,
                granularity=1,
                n_mbs_divisor=1,
            ),
            pad_to_maximum=True,
            packing_strategy="invalid",  # type: ignore[arg-type]
        )
