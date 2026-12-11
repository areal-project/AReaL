"""Compare SGLang routing and sampled-token logps with a BF16 Ling actor."""

import argparse
import base64
import io
import json
from pathlib import Path

import numpy as np
import torch
from transformers import AutoConfig, AutoTokenizer


def capture(args):
    import requests

    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    prompts = [
        "Explain how to find the area of a right triangle with legs 7 and 24.",
        "Solve for x if two angles of a triangle are 2x and 3x and the third angle is 80 degrees.",
        "A circle has circumference 18 pi. Find its area and explain your reasoning.",
        "Prove that opposite sides of a parallelogram have equal lengths.",
    ]
    cases = []
    samples = [(prompt, None) for prompt in prompts]
    if args.geometry_parquet:
        import pyarrow.parquet as pq
        from PIL import Image
        from transformers import AutoProcessor

        processor = AutoProcessor.from_pretrained(args.model, trust_remote_code=True)
        batch = next(pq.ParquetFile(args.geometry_parquet).iter_batches(batch_size=4))
        samples = []
        for row in batch.to_pylist():
            image = Image.open(io.BytesIO(row["images"][0]["bytes"])).convert("RGB")
            image.thumbnail((448, 448))
            with io.BytesIO() as buffer:
                image.save(buffer, format="PNG")
                image_b64 = base64.b64encode(buffer.getvalue()).decode()
            samples.append((row["problem"].replace("<image>", "").strip(), image_b64))
    for prompt, image_b64 in samples:
        content = [{"type": "text", "text": prompt}]
        if image_b64:
            content.insert(0, {"type": "image"})
        rendered = tokenizer.apply_chat_template(
            [{"role": "user", "content": content}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        request_ids = tokenizer.encode(rendered, add_special_tokens=False)
        ids = request_ids
        extra = {}
        if image_b64:
            image = Image.open(io.BytesIO(base64.b64decode(image_b64))).convert("RGB")
            images, _, _ = processor.process_vision_info(
                [{"content": [{"type": "image", "image": image}]}]
            )
            features = processor(text=[rendered], images=images, return_tensors="pt")
            ids = features["input_ids"][0].tolist()
            extra["image_data"] = ["data:image/png;base64," + image_b64]
        response = requests.post(
            args.address + "/generate",
            json={
                "input_ids": request_ids,
                **extra,
                "return_logprob": True,
                "return_routed_experts": True,
                "sampling_params": {"temperature": 0, "max_new_tokens": 64},
            },
            timeout=300,
        )
        response.raise_for_status()
        data = response.json()
        meta = data["meta_info"]
        generated = [pair[1] for pair in meta["output_token_logprobs"]]
        routed = np.frombuffer(
            base64.b64decode(meta["routed_experts"]), dtype=np.int32
        ).reshape(-1, 72, 8)
        assert len(routed) == len(ids) + len(generated) - 1
        cases.append(
            {
                "input_ids": list(ids),
                "prompt": rendered,
                "image": image_b64,
                "output_ids": generated,
                "logp": [x[0] for x in meta["output_token_logprobs"]],
                "experts": routed[len(ids) - 1 :, 4:].tolist(),
            }
        )
    encoded = json.dumps(cases)
    if args.cases.is_fifo():
        args.cases.with_suffix(".archive.json").write_text(encoded)
    args.cases.write_text(encoded)


def load_actor(model_path):
    from areal.models.transformers.ling3_2 import (
        load_model_class,
        prepare_ling_model,
    )

    config = AutoConfig.from_pretrained(model_path, trust_remote_code=True)
    cls = load_model_class(model_path, config)
    # Keep whole decoder layers on each device, including all its routed experts.
    device_map = {
        "model.word_embeddings": 0,
        "model.visual": 0,
        "model.rotary_emb": 0,
        "model.norm": 7,
        "linear_proj": 0,
        "lm_head": 7,
    }
    for layer in range(
        config.text_config.num_hidden_layers
        + config.text_config.num_nextn_predict_layers
    ):
        device_map[f"model.layers.{layer}"] = min(layer // 9, 7)
    model, info = cls.from_pretrained(
        model_path,
        config=config,
        device_map=device_map,
        dtype="auto",
        attn_implementation="eager",
        output_loading_info=True,
    )
    for field in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs"):
        if info.get(field):
            raise RuntimeError(f"{field}: {str(info[field])[:1000]}")
    prepare_ling_model(model)
    print("Loaded BF16 checkpoint", flush=True)
    model.eval()
    return model, config


def measure(args):
    model, config = load_actor(args.model)
    compare_cases(model, config, args.model, args.cases, args.result)
    for path in args.additional_cases:
        compare_cases(
            model, config, args.model, path, path.with_suffix(".alignment.json")
        )


def compare_cases(model, config, model_path, case_path, result_path):
    overlap, diffs = [], []
    with torch.no_grad():
        for case in json.loads(case_path.read_text()):
            ids = case["input_ids"] + case["output_ids"]
            x = torch.tensor([ids[:-1]], device="cuda:0")
            extra = {}
            if case.get("image"):
                from PIL import Image
                from transformers import AutoProcessor

                processor = AutoProcessor.from_pretrained(
                    model_path, trust_remote_code=True
                )
                image = Image.open(io.BytesIO(base64.b64decode(case["image"]))).convert(
                    "RGB"
                )
                images, _, _ = processor.process_vision_info(
                    [{"content": [{"type": "image", "image": image}]}]
                )
                features = processor(
                    text=[case["prompt"]], images=images, return_tensors="pt"
                )
                assert features["input_ids"][0].tolist() == case["input_ids"]
                extra = {
                    key: features[key].to(x.device)
                    for key in ("pixel_values", "image_grid_thw")
                }
                extra["mm_token_type_ids"] = (x == config.image_token_id).int()
            outputs = model(
                input_ids=x, use_cache=False, output_router_logits=True, **extra
            )
            start = len(case["input_ids"]) - 1
            logits = outputs.logits[0, start:].float()
            labels = torch.tensor(case["output_ids"], device=logits.device)
            actor = (
                logits.log_softmax(-1)
                .gather(-1, labels[:, None])
                .flatten()
                .cpu()
                .numpy()
            )
            diffs.extend(np.abs(actor - np.array(case["logp"])).tolist())
            ranks = np.stack(
                [entry[1][0, start:].cpu().numpy() for entry in outputs.router_logits],
                axis=1,
            )
            reference = np.array(case["experts"])
            assert ranks.shape == reference.shape
            overlap.extend(
                (ranks[:, :, :, None] == reference[:, :, None, :])
                .any(axis=-1)
                .sum(axis=-1)
            )
    result = {
        "tokens": len(diffs),
        "first_moe_layer": 4,
        "layer_overlap": np.mean(overlap, axis=0).tolist(),
        "logp_abs_diff": float(np.mean(diffs)),
        "logp_abs_diff_p95": float(np.percentile(diffs, 95)),
    }
    print(json.dumps(result), flush=True)
    result_path.write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("operation", choices=["capture", "measure"])
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--address", default="http://127.0.0.1:31873")
    parser.add_argument("--cases", type=Path, required=True)
    parser.add_argument("--result", type=Path)
    parser.add_argument("--geometry-parquet", type=Path)
    parser.add_argument("--additional-cases", nargs="*", type=Path, default=[])
    args = parser.parse_args()
    (capture if args.operation == "capture" else measure)(args)
