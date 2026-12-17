# SPDX-License-Identifier: Apache-2.0

import huggingface_hub
import pytest
import torch
from safetensors.torch import save_file

from areal.utils.save_load import get_state_dict_from_repo_id_or_path


def _no_download(*args, **kwargs):
    raise AssertionError("an existing local path must not be downloaded")


@pytest.mark.parametrize("path", ["outputs/ckpt", "ckpt"])
def test_relative_local_path_is_loaded_from_disk(tmp_path, monkeypatch, path):
    # "outputs/ckpt" is also a syntactically valid Hub repo id.
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(huggingface_hub, "snapshot_download", _no_download)
    (tmp_path / path).mkdir(parents=True)
    save_file({"w": torch.ones(2)}, str(tmp_path / path / "model.safetensors"))

    state_dict = get_state_dict_from_repo_id_or_path(path)

    assert torch.equal(state_dict["w"], torch.ones(2))


def test_absolute_local_path_is_loaded_from_disk(tmp_path, monkeypatch):
    monkeypatch.setattr(huggingface_hub, "snapshot_download", _no_download)
    save_file({"w": torch.zeros(3)}, str(tmp_path / "model.safetensors"))

    state_dict = get_state_dict_from_repo_id_or_path(str(tmp_path))

    assert torch.equal(state_dict["w"], torch.zeros(3))
