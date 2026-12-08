"""Tests for RPC serialization utilities."""

import gc
import importlib
import json
import sys
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image
from transformers import AutoProcessor, AutoTokenizer

from tests.utils import get_model_path

from areal.infra.rpc.serialization import deserialize_value, serialize_value
from areal.infra.workflow_executor import WorkflowContractFailure


@dataclass
class SampleData:
    name: str
    value: int
    tensor: torch.Tensor


class TestSerializationRoundTrip:
    """Test serialization/deserialization for all supported types."""

    def test_primitives_and_collections(self):
        """Test primitives and basic collections."""
        payload = {
            "str": "hello",
            "int": 42,
            "float": 3.14,
            "bool": True,
            "none": None,
            "list": [1, 2, 3],
            "nested": {"a": 1, "b": [2, 3]},
        }
        serialized = serialize_value(payload)
        deserialized = deserialize_value(serialized)
        assert deserialized == payload

    def test_tensors(self):
        """Test torch tensors including special dtypes."""
        tensors = {
            "int": torch.tensor([1, 2, 3], dtype=torch.int64),
            "float32": torch.randn(3, 4, dtype=torch.float32),
            "bfloat16": torch.randn(2, 3, dtype=torch.bfloat16),
            "meta": torch.empty(5, 10, dtype=torch.float32, device="meta"),
        }

        for name, original in tensors.items():
            serialized = serialize_value(original)
            assert serialized["type"] == "tensor"
            deserialized = deserialize_value(serialized)

            if original.is_meta:
                assert deserialized.is_meta
            else:
                assert torch.equal(deserialized, original)
            assert deserialized.dtype == original.dtype
            assert deserialized.shape == original.shape

    def test_numpy_arrays(self):
        """Test NumPy array serialization."""
        arrays = {
            "int": np.array([1, 2, 3], dtype=np.int32),
            "float": np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float64),
            "bool": np.array([True, False], dtype=np.bool_),
        }

        for name, original in arrays.items():
            serialized = serialize_value(original)
            assert serialized["type"] == "ndarray"
            deserialized = deserialize_value(serialized)
            np.testing.assert_array_equal(deserialized, original, strict=True)
            assert deserialized.dtype == original.dtype

    def test_numpy_object_array_rejected(self):
        """Object arrays should be rejected."""
        array = np.array([{"a": 1}], dtype=object)
        with pytest.raises(ValueError, match="Object or void dtype"):
            serialize_value(array)

    def test_pil_image_roundtrip(self):
        """Test PIL image serialization for VLM RPC payloads."""
        original = Image.new("RGB", (8, 6), color=(12, 34, 56))

        serialized = serialize_value(original)
        assert serialized["type"] == "pil_image"

        deserialized = deserialize_value(serialized)
        assert isinstance(deserialized, Image.Image)
        assert deserialized.size == original.size
        assert deserialized.mode == original.mode

        # Validate pixel content with a deterministic byte compare
        with BytesIO() as o_buf, BytesIO() as d_buf:
            original.save(o_buf, format="PNG")
            deserialized.save(d_buf, format="PNG")
            assert o_buf.getvalue() == d_buf.getvalue()

    def test_dataclass(self):
        """Test dataclass serialization with nested tensors."""
        original = SampleData(
            name="test",
            value=42,
            tensor=torch.tensor([[1.0, 2.0], [3.0, 4.0]]),
        )

        serialized = serialize_value(original)
        assert serialized["type"] == "dataclass"
        assert serialized["class_path"].endswith("SampleData")

        deserialized = deserialize_value(serialized)
        assert isinstance(deserialized, SampleData)
        assert deserialized.name == original.name
        assert deserialized.value == original.value
        assert torch.equal(deserialized.tensor, original.tensor)

    def test_workflow_contract_failure(self):
        """Workflow contract failures retain their terminal error identity."""
        original = WorkflowContractFailure(message="invalid group shape")

        deserialized = deserialize_value(serialize_value(original))

        assert deserialized == original

    def test_tokenizer(self):
        """Test Hugging Face tokenizer serialization."""
        original = AutoTokenizer.from_pretrained(
            get_model_path(
                "/storage/openpsi/models/Qwen__Qwen3-0.6B", "Qwen/Qwen3-0.6B"
            )
        )

        serialized = serialize_value(original)
        assert serialized["type"] == "tokenizer"

        deserialized = deserialize_value(serialized)
        assert deserialized.vocab_size == original.vocab_size
        assert deserialized.encode("test") == original.encode("test")

    def test_processor(self):
        """Test Hugging Face processor serialization."""
        from transformers import AutoProcessor

        original = AutoProcessor.from_pretrained(
            get_model_path(
                "/storage/openpsi/models/Qwen__Qwen2.5-VL-3B-Instruct",
                "Qwen/Qwen2.5-VL-3B-Instruct",
            )
        )

        serialized = serialize_value(original)
        assert serialized["type"] == "processor"

        deserialized = deserialize_value(serialized)
        assert deserialized.tokenizer.vocab_size == original.tokenizer.vocab_size
        assert deserialized.tokenizer.encode("test") == original.tokenizer.encode(
            "test"
        )

    def test_nested_structure(self):
        """Test complex nested structure with multiple types."""
        payload = {
            "tensor": torch.tensor([1.0, 2.0, 3.0]),
            "array": np.array([4, 5, 6]),
            "dataclass": SampleData(
                name="nested",
                value=7,
                tensor=torch.zeros(2, 2),
            ),
            "list": [torch.ones(3), np.zeros(2)],
            "meta": {"text": "value"},
        }

        serialized = serialize_value(payload)
        deserialized = deserialize_value(serialized)

        assert torch.equal(deserialized["tensor"], payload["tensor"])
        np.testing.assert_array_equal(deserialized["array"], payload["array"])
        assert isinstance(deserialized["dataclass"], SampleData)
        assert deserialized["dataclass"].name == "nested"
        assert torch.equal(deserialized["list"][0], payload["list"][0])
        assert deserialized["meta"]["text"] == "value"

    @pytest.mark.skipif(
        not hasattr(torch, "cuda") or not torch.cuda.is_available(),
        reason="CUDA not available",
    )
    def test_cuda_tensors_moved_to_cpu(self):
        """CUDA tensors should be serialized as CPU tensors."""
        original = torch.randn(3, 3).cuda()
        serialized = serialize_value(original)
        deserialized = deserialize_value(serialized)

        assert deserialized.device.type == "cpu"
        assert torch.equal(deserialized, original.cpu())


def _create_custom_hf_repo(repo_dir: Path) -> Path:
    """Create a minimal trust_remote_code HF repo with sibling Python modules."""
    repo_dir.mkdir(parents=True, exist_ok=True)
    (repo_dir / "dummy.vocab").write_text(
        "hello 0\nworld 1\n<unk> 2\n", encoding="utf-8"
    )

    (repo_dir / "encoding_dummy.py").write_text(
        '"""Helper module imported via relative import by DummyCustomTokenizer."""\n'
        "\n"
        "def load_vocab(path: str) -> dict[str, int]:\n"
        "    vocab: dict[str, int] = {}\n"
        '    with open(path, encoding="utf-8") as f:\n'
        "        for line in f:\n"
        "            token, idx = line.strip().split()\n"
        "            vocab[token] = int(idx)\n"
        "    return vocab\n",
        encoding="utf-8",
    )

    (repo_dir / "tokenization_dummy.py").write_text(
        "import os\n"
        "from shutil import copyfile\n"
        "from transformers import PreTrainedTokenizer\n"
        "from .encoding_dummy import load_vocab\n"
        "\n"
        "class DummyCustomTokenizer(PreTrainedTokenizer):\n"
        '    vocab_files_names = {"vocab_file": "dummy.vocab"}\n'
        "\n"
        "    def __init__(self, vocab_file, **kwargs):\n"
        "        self.vocab_file = vocab_file\n"
        "        self._vocab = load_vocab(vocab_file)\n"
        "        self._id_to_token = {v: k for k, v in self._vocab.items()}\n"
        "        super().__init__(**kwargs)\n"
        "\n"
        "    @property\n"
        "    def vocab_size(self) -> int:\n"
        "        return len(self._vocab)\n"
        "\n"
        "    def get_vocab(self) -> dict[str, int]:\n"
        "        return dict(self._vocab)\n"
        "\n"
        "    def _tokenize(self, text: str) -> list[str]:\n"
        "        return text.split()\n"
        "\n"
        "    def _convert_token_to_id(self, token: str) -> int:\n"
        '        return self._vocab.get(token, self._vocab["<unk>"])\n'
        "\n"
        "    def _convert_id_to_token(self, index: int) -> str:\n"
        '        return self._id_to_token.get(index, "<unk>")\n'
        "\n"
        "    def save_vocabulary(self, save_directory, filename_prefix=None):\n"
        "        os.makedirs(save_directory, exist_ok=True)\n"
        '        filename = "dummy.vocab"\n'
        "        if filename_prefix:\n"
        '            filename = f"{filename_prefix}-{filename}"\n'
        "        out_path = os.path.join(save_directory, filename)\n"
        "        if os.path.abspath(self.vocab_file) != os.path.abspath(out_path):\n"
        "            copyfile(self.vocab_file, out_path)\n"
        "        return (out_path,)\n",
        encoding="utf-8",
    )

    (repo_dir / "processing_dummy.py").write_text(
        "from transformers import ProcessorMixin\n"
        "\n"
        "class DummyCustomProcessor(ProcessorMixin):\n"
        '    attributes = ["tokenizer"]\n'
        '    tokenizer_class = "AutoTokenizer"\n'
        "\n"
        "    def __init__(self, tokenizer=None, **kwargs):\n"
        "        super().__init__(tokenizer=tokenizer)\n",
        encoding="utf-8",
    )

    (repo_dir / "tokenizer_config.json").write_text(
        json.dumps(
            {
                "auto_map": {
                    "AutoTokenizer": ["tokenization_dummy.DummyCustomTokenizer", None]
                },
                "tokenizer_class": "DummyCustomTokenizer",
            }
        ),
        encoding="utf-8",
    )
    (repo_dir / "processor_config.json").write_text(
        json.dumps(
            {
                "auto_map": {"AutoProcessor": "processing_dummy.DummyCustomProcessor"},
                "processor_class": "DummyCustomProcessor",
            }
        ),
        encoding="utf-8",
    )
    return repo_dir


class TestTrustRemoteCodeSerialization:
    """Test RPC serialization of trust_remote_code HF tokenizers and processors."""

    @pytest.fixture(autouse=True)
    def _isolate_hf_modules_cache(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ):
        import transformers.dynamic_module_utils as dmu

        cache_dir = str(tmp_path / "hf_modules")
        monkeypatch.setattr(dmu, "HF_MODULES_CACHE", cache_dir)
        for name in list(sys.modules):
            if name == "transformers_modules" or name.startswith(
                "transformers_modules."
            ):
                sys.modules.pop(name, None)
        importlib.invalidate_caches()
        yield
        for name in list(sys.modules):
            if name == "transformers_modules" or name.startswith(
                "transformers_modules."
            ):
                sys.modules.pop(name, None)
        while cache_dir in sys.path:
            sys.path.remove(cache_dir)
        importlib.invalidate_caches()

    def test_custom_code_tokenizer_roundtrip_and_save_pretrained(self, tmp_path: Path):
        """Custom-code tokenizers preserve sibling modules and vocab_file for re-saving."""
        repo_dir = _create_custom_hf_repo(tmp_path / "custom_repo")
        original = AutoTokenizer.from_pretrained(str(repo_dir), trust_remote_code=True)

        serialized = serialize_value(original)
        assert serialized["type"] == "tokenizer"

        deserialized = deserialize_value(serialized)
        assert not isinstance(deserialized, dict)
        assert type(deserialized).__name__ == "DummyCustomTokenizer"
        assert deserialized.name_or_path == str(repo_dir)
        assert deserialized.encode("hello world") == original.encode("hello world")

        export_dir = tmp_path / "exported_tokenizer"
        deserialized.save_pretrained(str(export_dir))
        assert (export_dir / "dummy.vocab").read_text(encoding="utf-8") == (
            repo_dir / "dummy.vocab"
        ).read_text(encoding="utf-8")

        extracted_dir = Path(deserialized.vocab_file).parent
        assert extracted_dir.is_dir()
        del deserialized
        gc.collect()
        assert not extracted_dir.exists()

    def test_custom_code_processor_roundtrip_and_save_pretrained(self, tmp_path: Path):
        """Custom-code processors preserve sibling modules and vocab_file for re-saving."""
        repo_dir = _create_custom_hf_repo(tmp_path / "custom_repo")
        original = AutoProcessor.from_pretrained(str(repo_dir), trust_remote_code=True)

        serialized = serialize_value(original)
        assert serialized["type"] == "processor"

        deserialized = deserialize_value(serialized)
        assert not isinstance(deserialized, dict)
        assert type(deserialized).__name__ == "DummyCustomProcessor"
        assert deserialized.tokenizer.name_or_path == str(repo_dir)
        assert deserialized.tokenizer.encode(
            "hello world"
        ) == original.tokenizer.encode("hello world")

        export_dir = tmp_path / "exported_processor"
        deserialized.save_pretrained(str(export_dir))
        assert (export_dir / "dummy.vocab").read_text(encoding="utf-8") == (
            repo_dir / "dummy.vocab"
        ).read_text(encoding="utf-8")

        extracted_dir = Path(deserialized.tokenizer.vocab_file).parent
        assert extracted_dir.is_dir()
        del deserialized
        gc.collect()
        assert not extracted_dir.exists()

    def test_custom_code_tokenizer_and_processor_in_same_payload(self, tmp_path: Path):
        """Deserializing both tokenizer and processor in one payload succeeds (SaveLoadMeta path)."""
        repo_dir = _create_custom_hf_repo(tmp_path / "custom_repo")
        original_tok = AutoTokenizer.from_pretrained(
            str(repo_dir), trust_remote_code=True
        )
        original_proc = AutoProcessor.from_pretrained(
            str(repo_dir), trust_remote_code=True
        )

        payload = {"tokenizer": original_tok, "processor": original_proc}
        deserialized = deserialize_value(serialize_value(payload))

        tok = deserialized["tokenizer"]
        proc = deserialized["processor"]
        assert type(tok).__name__ == "DummyCustomTokenizer"
        assert type(proc).__name__ == "DummyCustomProcessor"

        export_dir = tmp_path / "exported_checkpoint"
        tok.save_pretrained(str(export_dir))
        proc.save_pretrained(str(export_dir))
        assert (export_dir / "dummy.vocab").is_file()
