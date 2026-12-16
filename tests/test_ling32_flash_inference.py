# SPDX-License-Identifier: Apache-2.0

import os

import pytest


@pytest.fixture(scope="module")
def server():
    """Opt-in GPU integration test against an already running Ling server."""
    model = os.environ.get("LING32_TEST_MODEL")
    address = os.environ.get("LING32_TEST_ADDRESS")
    if not model or not address:
        pytest.skip("Set LING32_TEST_MODEL and LING32_TEST_ADDRESS for live inference")

    return model, address


def test_ling32_flash_areal_rollout(server):
    from examples.vlm.ling32_flash.request import generate

    model, address = server

    result = generate(model, address, "What is 17 + 25? Reply with the number only.")
    assert result["text"].strip() == "42"
    assert result["stop_reason"] == "stop"


@pytest.mark.parametrize("color", ["blue", "red"])
def test_ling32_flash_visual_input(server, tmp_path, color):
    from PIL import Image

    from examples.vlm.ling32_flash.request import generate

    path = tmp_path / "input.png"
    Image.new("RGB", (256, 256), color=color).save(path)
    result = generate(
        *server,
        "What is the solid color in this image? Reply with one lowercase English word.",
        image=path,
    )
    assert result["text"].strip().lower().rstrip(".") == color
    assert result["stop_reason"] == "stop"


@pytest.mark.skipif(
    os.environ.get("LING32_TEST_256K") != "1", reason="requires a 256K service"
)
def test_ling32_flash_256k_retrieval(server):
    from transformers import AutoTokenizer

    from examples.vlm.ling32_flash.request import generate_request

    from areal.api import ModelRequest
    from areal.api.cli_args import GenerationHyperparameters

    model, address = server
    tokenizer = AutoTokenizer.from_pretrained(model, trust_remote_code=True)
    template = tokenizer.apply_chat_template(
        [
            {
                "role": "user",
                "content": "Remember the archive code: COBALT.\n<FILL>\nWhat was the archive code? Reply with just the code.",
            }
        ],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    prefix, suffix = (
        tokenizer.encode(x, add_special_tokens=False) for x in template.split("<FILL>")
    )
    filler = tokenizer.encode(
        "The shelves contain records from the annual survey.\n",
        add_special_tokens=False,
    )
    context = 262144
    output_budget = 16
    draft_reserve = int(os.environ.get("LING32_TEST_DRAFT_TOKENS", "0"))
    input_len = context - output_budget - draft_reserve
    remaining = input_len - len(prefix) - len(suffix)
    copies, tail = divmod(remaining, len(filler))
    ids = prefix + filler * copies + filler[:tail] + suffix
    request = ModelRequest(
        input_ids=ids,
        tokenizer=tokenizer,
        gconfig=GenerationHyperparameters(
            greedy=True, max_new_tokens=output_budget, max_tokens=context
        ),
    )
    result = generate_request(model, address, request)
    assert result["input_token_count"] == input_len
    assert result["text"].strip() == "COBALT"
    assert result["stop_reason"] == "stop"


def test_ling32_flash_preserves_loaded_linear_weight():
    import torch
    from transformers import AutoConfig

    from areal.models.transformers.ling3_2 import load_model_class

    path = os.environ.get("LING32_TEST_MODEL")
    if not path:
        pytest.skip("Set LING32_TEST_MODEL to the local Ling checkpoint")
    config = AutoConfig.from_pretrained(path, trust_remote_code=True)
    cls = load_model_class(path, config)
    # Exercise the Transformers missing-key initialization pass on a loaded
    # linear module without materializing the entire decoder.
    model = cls.__new__(cls)
    torch.nn.Module.__init__(model)
    model.config = config
    linear = torch.nn.Linear(4, 4, bias=False)
    linear.weight._is_hf_initialized = True
    expected = linear.weight.detach().clone()
    model._initialize_weights(linear, is_remote_code=cls.is_remote_code())
    torch.testing.assert_close(linear.weight, expected, atol=0, rtol=0)


def test_ling32_refreshes_cached_module_directory(tmp_path, monkeypatch):
    import sys
    from types import SimpleNamespace

    from areal.models.transformers import ling3_2

    # Simulate a peer writing the module while this rank still has a cache miss.
    cache = str(tmp_path / "modules")
    config = SimpleNamespace(auto_map={"AutoModelForCausalLM": "modeling.Ling"})

    def prepare(path, filename):
        assert (path, filename) == (str(tmp_path), "modeling.py")
        monkeypatch.setitem(sys.path_importer_cache, cache, None)

    class Imported(Exception):
        pass

    def load(ref, path):
        assert (ref, path) == ("modeling.Ling", str(tmp_path))
        assert cache not in sys.path_importer_cache
        raise Imported

    monkeypatch.setattr(ling3_2, "get_cached_module_file", prepare)
    monkeypatch.setattr(ling3_2, "get_class_from_dynamic_module", load)
    with pytest.raises(Imported):
        ling3_2.load_model_class(tmp_path, config)
