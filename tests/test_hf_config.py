# SPDX-License-Identifier: Apache-2.0

import json

import pytest
from transformers import AutoConfig, PretrainedConfig

from areal.utils.hf_utils import finalize_hf_export, save_hf_config


class RuntimeModelTypeConfig(PretrainedConfig):
    """Config that deliberately inherits the empty class-level model_type."""


def test_save_hf_config_preserves_instance_model_type_without_source(tmp_path):
    """Runtime model_type survives even when no local base model is available."""
    config = RuntimeModelTypeConfig(architectures=["RuntimeModel"])
    config.model_type = "runtime_only"

    save_path = tmp_path / "saved"
    save_hf_config(config, save_path)

    with (save_path / "config.json").open() as f:
        saved_config = json.load(f)
    assert saved_config["model_type"] == "runtime_only"
    assert saved_config["architectures"] == ["RuntimeModel"]


def test_save_hf_config_supports_remote_config_round_trip(tmp_path):
    """A config with no class model_type remains loadable through AutoConfig."""
    source_path = tmp_path / "source"
    source_path.mkdir()
    module_name = "configuration_runtime_only.py"
    (source_path / module_name).write_text(
        "from transformers import PretrainedConfig\n\n"
        "class RuntimeOnlyConfig(PretrainedConfig):\n"
        "    pass\n"
    )
    with (source_path / "config.json").open("w") as f:
        json.dump(
            {
                "architectures": ["RuntimeOnlyModel"],
                "auto_map": {
                    "AutoConfig": "configuration_runtime_only.RuntimeOnlyConfig"
                },
                "model_type": "runtime_only",
                "torch_dtype": "bfloat16",
            },
            f,
        )

    config = PretrainedConfig.from_pretrained(source_path)
    save_path = tmp_path / "saved"
    (source_path / "generation_config.json").write_text('{"max_new_tokens": 1}')
    (source_path / "chat_template.jinja").write_text("{{ messages }}")
    finalize_hf_export(config, save_path, source_model_path=source_path)

    loaded = AutoConfig.from_pretrained(save_path, trust_remote_code=True)

    assert type(loaded).__name__ == "RuntimeOnlyConfig"
    assert loaded.model_type == "runtime_only"
    assert (save_path / module_name).is_file()
    assert (save_path / "generation_config.json").is_file()
    assert (save_path / "chat_template.jinja").is_file()
    with (save_path / "config.json").open() as f:
        saved_config = json.load(f)
    assert saved_config["torch_dtype"] == "bfloat16"


def test_finalize_hf_export_snapshots_same_directory_config(tmp_path):
    """In-place finalization preserves fields before save_pretrained overwrites them."""
    config = RuntimeModelTypeConfig(architectures=["RuntimeModel"])
    config.model_type = "runtime_only"
    with (tmp_path / "config.json").open("w") as f:
        json.dump(
            {"model_type": "runtime_only", "torch_dtype": "bfloat16"},
            f,
        )

    finalize_hf_export(config, tmp_path, source_model_path=tmp_path)

    with (tmp_path / "config.json").open() as f:
        saved_config = json.load(f)
    assert saved_config["model_type"] == "runtime_only"
    assert saved_config["torch_dtype"] == "bfloat16"


@pytest.mark.parametrize(
    "model_type,source_indexes,has_deepstack,expected",
    [
        ("bailing_moe_v3_vl", None, False, []),
        ("bailing_moe_v3_vl", [8, 16, 24], False, []),
        ("bailing_moe_v3_vl", [8, 16, 24], True, [8, 16, 24]),
        ("bailing_moe_v3_vl", None, None, []),
        ("bailing_moe_v3_vl", [8, 16, 24], None, [8, 16, 24]),
        ("qwen3_vl", None, False, [8, 16, 24]),
    ],
)
def test_export_deepstack_indexes(
    tmp_path, model_type, source_indexes, has_deepstack, expected
):
    # Ling's remote config inherits Qwen's default even when the source omits it.
    config = RuntimeModelTypeConfig(
        vision_config={"deepstack_visual_indexes": [8, 16, 24], "hidden_size": 128}
    )
    config.model_type = model_type
    source_vision = {"hidden_size": 128}
    if source_indexes is not None:
        source_vision["deepstack_visual_indexes"] = source_indexes
    if has_deepstack is not None:
        weights = {"model.visual.merger.norm.weight": "vision.safetensors"}
        if has_deepstack:
            for i in range(3):
                for param in ("weight", "bias"):
                    weights[f"model.visual.deepstack_merger_list.{i}.norm.{param}"] = (
                        "vision.safetensors"
                    )
        (tmp_path / "model.safetensors.index.json").write_text(
            json.dumps({"weight_map": weights})
        )

    finalize_hf_export(config, tmp_path, source_config={"vision_config": source_vision})

    saved = json.loads((tmp_path / "config.json").read_text())
    assert saved["vision_config"]["deepstack_visual_indexes"] == expected
    assert saved["vision_config"]["hidden_size"] == 128
    assert config.vision_config["deepstack_visual_indexes"] == [8, 16, 24]


def test_ling_assets_follow_source_model_type_when_runtime_type_is_empty(tmp_path):
    from areal.models import ling32

    source = tmp_path / "source"
    source.mkdir()
    (source / "config.json").write_text(json.dumps({"model_type": ling32.MODEL_TYPE}))
    (source / "bailingmm_utils.py").write_text("# vision")
    output = tmp_path / "export"
    finalize_hf_export(RuntimeModelTypeConfig(), output, source_model_path=source)

    assert (
        json.loads((output / "config.json").read_text())["model_type"]
        == ling32.MODEL_TYPE
    )
    assert (output / "bailingmm_utils.py").read_text() == "# vision"


def test_ling_export_uses_in_memory_index_and_model_assets(tmp_path):
    from areal.models import ling32

    source = tmp_path / "source"
    source.mkdir()
    (source / "bailingmm_utils.py").write_text("# vision")
    (source / "config.json").write_text("{}")
    for model_type in (ling32.MODEL_TYPE, "qwen3_vl"):
        output = tmp_path / model_type
        output.mkdir()
        (output / "model.safetensors.index.json").write_text("not read")
        config = RuntimeModelTypeConfig(vision_config={"deepstack_visual_indexes": [8]})
        config.model_type = model_type
        finalize_hf_export(
            config,
            output,
            source_model_path=source,
            weight_map={"model.visual.merger.weight": "a.safetensors"},
        )
        saved = json.loads((output / "config.json").read_text())
        assert saved["vision_config"]["deepstack_visual_indexes"] == (
            [] if model_type == ling32.MODEL_TYPE else [8]
        )
        assert (output / "bailingmm_utils.py").exists() == (
            model_type == ling32.MODEL_TYPE
        )
