# SPDX-License-Identifier: Apache-2.0

import stat

from areal.models.mcore.mcore_bridge_checkpoint import _preserve_hf_auxiliary_files


def test_read_only_processor_asset_can_be_updated_by_trainer(tmp_path):
    source = tmp_path / "preprocessor_config.json"
    source.write_text("{}")
    source.chmod(0o444)
    output = tmp_path / "export"
    output.mkdir()

    _preserve_hf_auxiliary_files(str(tmp_path), str(output))
    asset = output / source.name
    assert asset.stat().st_mode & stat.S_IWUSR
    assert asset.read_text() == "{}"
    asset.write_text('{"updated": true}')
    _preserve_hf_auxiliary_files(str(tmp_path), str(output))
    assert asset.read_text() == '{"updated": true}'
    assert source.read_text() == "{}"
