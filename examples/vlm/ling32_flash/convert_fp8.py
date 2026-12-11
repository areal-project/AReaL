"""Prepare a BF16 Ling training checkpoint from the released block-FP8 weights."""

import argparse
import json
import os
import shutil
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file


def convert_shard(source, destination, block):
    if destination.exists():
        return
    tensors = {}
    with safe_open(source, framework="pt", device="cpu") as reader:
        for key in reader.keys():
            if key.endswith("_scale_inv"):
                continue
            value = reader.get_tensor(key)
            if value.dtype == torch.float8_e4m3fn:
                scale = reader.get_tensor(key + "_scale_inv").cuda()
                rows, cols = value.shape
                expanded = scale.repeat_interleave(block[0], 0).repeat_interleave(
                    block[1], 1
                )
                value = (value.cuda().float() * expanded[:rows, :cols]).bfloat16().cpu()
            tensors[key] = value
    tmp = destination.with_suffix(f".{os.getpid()}.tmp")
    save_file(tensors, tmp, metadata={"format": "pt"})
    tmp.replace(destination)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--rank", type=int, default=0)
    parser.add_argument("--world-size", type=int, default=1)
    parser.add_argument("--finalize", action="store_true")
    args = parser.parse_args()
    source, dest = args.source, args.destination
    dest.mkdir(parents=True, exist_ok=True)
    config = json.loads((source / "config.json").read_text())
    block = config.pop("quantization_config")["weight_block_size"]
    index_name = "model.safetensors.index.json"
    mapping = json.loads((source / index_name).read_text())["weight_map"]
    shards = sorted(set(mapping.values()))
    if not args.finalize:
        for shard in shards[args.rank :: args.world_size]:
            convert_shard(source / shard, dest / shard, block)
            print(shard, flush=True)
        return
    expected = {k: v for k, v in mapping.items() if not k.endswith("_scale_inv")}
    size = 0
    for shard in shards:
        with safe_open(dest / shard, framework="pt") as reader:
            if set(reader.keys()) != {k for k, v in expected.items() if v == shard}:
                raise ValueError(f"Incomplete conversion of {shard}")
            for key in reader.keys():
                view = reader.get_slice(key)
                if view.get_dtype().startswith("F8"):
                    raise ValueError(f"FP8 tensor remains: {key}")
        with (dest / shard).open("rb") as stream:
            header_len = int.from_bytes(stream.read(8), "little")
        size += (dest / shard).stat().st_size - header_len - 8
    for path in source.iterdir():
        if (
            path.is_file()
            and path.suffix in {".py", ".json", ".jinja"}
            and path.name not in {index_name, "config.json"}
        ):
            shutil.copyfile(path, dest / path.name)
    (dest / "config.json").write_text(json.dumps(config, indent=2))
    (dest / index_name).write_text(
        json.dumps({"metadata": {"total_size": size}, "weight_map": expected})
    )


if __name__ == "__main__":
    main()
