# SPDX-License-Identifier: Apache-2.0

import multiprocessing
from concurrent.futures import ThreadPoolExecutor
from threading import Event
from types import SimpleNamespace
from unittest.mock import patch

import pytest
from filelock import FileLock, Timeout

from areal.utils import hf_utils


def _copy_module(cache, copying, finish):
    # Simulate a rank that has created the destination, but not yet copied its body.
    with patch.object(hf_utils.transformers.utils, "HF_MODULES_CACHE", str(cache)):
        with hf_utils.hf_module_lock():
            with (cache / "configuration_test.py").open("w") as f:
                copying.set()
                assert finish.wait(30)
                f.write("class TestConfig: pass\n")


@pytest.fixture
def cache(tmp_path, monkeypatch):
    path = tmp_path / "modules"
    monkeypatch.setattr(hf_utils.transformers.utils, "HF_MODULES_CACHE", str(path))
    yield path
    hf_utils.load_hf_tokenizer.cache_clear()
    hf_utils.load_hf_processor_and_tokenizer.cache_clear()


def test_tokenizer_cannot_import_another_ranks_partial_config(cache, monkeypatch):
    ctx = multiprocessing.get_context("spawn")
    copying, finish = ctx.Event(), ctx.Event()
    writer = ctx.Process(target=_copy_module, args=(cache, copying, finish))
    entered = Event()
    started = Event()

    def load(*args, **kwargs):
        entered.set()
        assert "class TestConfig" in (cache / "configuration_test.py").read_text()
        return SimpleNamespace(pad_token_id=1)

    def reader():
        started.set()
        return hf_utils.load_hf_tokenizer(str(cache))

    monkeypatch.setattr(hf_utils.transformers.AutoTokenizer, "from_pretrained", load)
    writer.start()
    try:
        with ThreadPoolExecutor(max_workers=1) as pool:
            try:
                assert copying.wait(60)
                future = pool.submit(reader)
                assert started.wait(5)
                assert not entered.wait(0.5)
            finally:
                finish.set()
            assert future.result(timeout=10).pad_token_id == 1
    finally:
        finish.set()
        writer.join(15)
        if writer.is_alive():
            writer.kill()
            writer.join()
    assert writer.exitcode == 0


def test_tokenizer_failure_releases_lock_for_retry(cache):
    tokenizer = SimpleNamespace(pad_token_id=1)
    with patch.object(
        hf_utils.transformers.AutoTokenizer,
        "from_pretrained",
        side_effect=[ValueError("incomplete config"), tokenizer],
    ):
        with pytest.raises(ValueError, match="incomplete config"):
            hf_utils.load_hf_tokenizer(str(cache))
        # Probe with a separate lock, so reentrancy cannot hide a leaked lock.
        with FileLock(cache / "areal-hf-modules.lock", timeout=1):
            pass
        assert hf_utils.load_hf_tokenizer(str(cache)) is tokenizer


def test_processor_shares_tokenizer_lock_and_supports_nested_loads(cache):
    def check_lock(*args, **kwargs):
        # A second, independent lock must be excluded for both calls.
        with (
            pytest.raises(Timeout),
            FileLock(cache / "areal-hf-modules.lock", timeout=0),
        ):
            pass
        with hf_utils.hf_module_lock():
            return SimpleNamespace(pad_token_id=1)

    with (
        patch.object(
            hf_utils.transformers.AutoTokenizer, "from_pretrained", check_lock
        ),
        patch.object(
            hf_utils.transformers.AutoProcessor, "from_pretrained", check_lock
        ),
    ):
        processor, tokenizer = hf_utils.load_hf_processor_and_tokenizer(str(cache))
    assert processor is not None and tokenizer is not None


def test_read_only_cache_does_not_mask_loader_errors(cache):
    import errno

    cache.mkdir()
    with patch.object(
        FileLock, "acquire", side_effect=OSError(errno.EROFS, "read-only")
    ):
        with pytest.raises(PermissionError, match="loader"):
            with hf_utils.hf_module_lock():
                raise PermissionError("loader")


def test_remote_config_uses_module_lock(cache):
    def load(path, trust_remote_code):
        assert trust_remote_code
        with pytest.raises(Timeout):
            FileLock(cache / "areal-hf-modules.lock").acquire(timeout=0)
        return path

    with patch.object(hf_utils.transformers.AutoConfig, "from_pretrained", load):
        assert hf_utils.load_hf_config("model") == "model"
