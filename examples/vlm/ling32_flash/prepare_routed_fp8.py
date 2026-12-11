"""Prepare a routed-expert FP8 checkpoint from matching released and BF16 shards."""

import argparse
import json
import struct
import tempfile
from collections import defaultdict
from pathlib import Path


def header(stream):
    (size,) = struct.unpack("<Q", stream.read(8))
    return json.loads(stream.read(size)), size + 8


def configure_precision(cfg):
    text = cfg["text_config"]
    ignored = cfg["quantization_config"]["modules_to_not_convert"]
    for i in range(text["num_hidden_layers"]):
        layer = f"model.layers.{i}"
        # Native Bailing constructs KDA under self_attn and its FFN directly
        # under the layer. Checkpoint keys use attention and mlp respectively.
        suffixes = (
            [""]
            if i < text["first_k_dense_replace"]
            else [
                ".attention",
                ".self_attn",
                ".mlp.shared_experts",
                ".shared_experts",
                ".mlp.gate",
                ".gate",
            ]
        )
        ignored.extend(layer + suffix for suffix in suffixes)
    cfg["quantization_config"]["modules_to_not_convert"] = list(dict.fromkeys(ignored))


def prepare(source, bf16, destination):
    index_file = "model.safetensors.index.json"
    index = json.loads((source / index_file).read_text())
    shards = defaultdict(list)
    for key, shard in index["weight_map"].items():
        shards[shard].append(key)
    if destination.exists():
        raise FileExistsError(destination)
    with tempfile.TemporaryDirectory(dir=destination.parent) as tmp:
        out = Path(tmp) / "checkpoint"
        out.mkdir()
        for path in source.iterdir():
            if path.is_file() and path.name not in {"config.json", index_file, *shards}:
                (out / path.name).symlink_to(path.resolve())
        total = 0
        for shard, keys in shards.items():
            dequant = {
                k.removesuffix("_scale_inv")
                for k in keys
                if k.endswith(".weight_scale_inv") and ".experts." not in k
            }
            dropped = {k + "_scale_inv" for k in dequant}
            for k in dropped:
                del index["weight_map"][k]
            with (source / shard).open("rb") as orig, (bf16 / shard).open("rb") as full:
                src, orig_base = header(orig)
                hp, full_base = header(full)
                keep = set(keys) - dropped
                if not dequant or keep == hp.keys() - {"__metadata__"}:
                    path = bf16 / shard if dequant else source / shard
                    metadata = hp if dequant else src
                    (out / shard).symlink_to(path.resolve())
                    total += sum(
                        metadata[k]["data_offsets"][1] - metadata[k]["data_offsets"][0]
                        for k in keep
                    )
                    continue
                metadata = {"__metadata__": {"format": "pt"}}
                spans = []
                offset = 0
                for key in keys:
                    if key in dropped:
                        continue
                    entry = hp[key] if key in dequant else src[key]
                    lo, hi = entry["data_offsets"]
                    stream, base = (
                        (full, full_base) if key in dequant else (orig, orig_base)
                    )
                    spans.append((stream, base + lo, hi - lo))
                    metadata[key] = dict(entry, data_offsets=[offset, offset + hi - lo])
                    offset += hi - lo
                total += offset
                raw = json.dumps(metadata, separators=(",", ":")).encode()
                raw += b" " * (-len(raw) % 8)
                with (out / shard).open("wb") as output:
                    output.write(struct.pack("<Q", len(raw)) + raw)
                    for stream, start, size in spans:
                        stream.seek(start)
                        while size:
                            chunk = stream.read(min(size, 8 << 20))
                            if not chunk:
                                raise EOFError(shard)
                            output.write(chunk)
                            size -= len(chunk)
        index["metadata"]["total_size"] = total
        (out / index_file).write_text(json.dumps(index, indent=2) + "\n")
        cfg = json.loads((source / "config.json").read_text())
        configure_precision(cfg)
        (out / "config.json").write_text(json.dumps(cfg, indent=2) + "\n")
        out.rename(destination)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("source", "bf16", "destination"):
        parser.add_argument(arg, type=Path)
    args = parser.parse_args()
    prepare(args.source.resolve(), args.bf16.resolve(), args.destination.resolve())
