# SPDX-License-Identifier: Apache-2.0

"""Send a token-level inference request through AReaL to a Ling SGLang server."""

import argparse
import asyncio
import base64
import io
import json
import math
from pathlib import Path

from PIL import Image
from transformers import AutoTokenizer

from areal.api import ModelRequest
from areal.api.cli_args import GenerationHyperparameters
from areal.engine.sglang_remote import RemoteSGLangEngine


def generate(
    model_path: str, address: str, prompt_text: str, image: Path | None = None
) -> dict:
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    content = [{"type": "text", "text": prompt_text}]
    images = []
    if image is not None:
        with Image.open(image) as source, io.BytesIO() as buffer:
            source.convert("RGB").save(buffer, format="PNG")
            encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
        images.append("data:image/png;base64," + encoded)
        content.insert(0, {"type": "image"})
    prompt = tokenizer.apply_chat_template(
        [{"role": "user", "content": content}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    request = ModelRequest(
        input_ids=tokenizer.encode(prompt, add_special_tokens=False),
        gconfig=GenerationHyperparameters(greedy=True, max_new_tokens=64),
        tokenizer=tokenizer,
        image_data=images,
    )
    return generate_request(model_path, address, request)


def generate_request(model_path: str, address: str, request: ModelRequest) -> dict:
    engine = RemoteSGLangEngine.from_pretrained(
        tokenizer_path=model_path, max_concurrent_rollouts=1, setup_timeout=1200
    )
    engine.initialize(addr=address)
    try:
        result = asyncio.run(engine.agenerate(request))
        if not result.output_tokens or len(result.output_logprobs) != len(
            result.output_tokens
        ):
            raise RuntimeError(
                "Missing generated tokens or per-token log probabilities"
            )
        if not all(math.isfinite(value) for value in result.output_logprobs):
            raise RuntimeError("Non-finite output log probability")
        return {
            "text": request.tokenizer.decode(
                result.output_tokens, skip_special_tokens=True
            ),
            "input_token_count": len(result.input_tokens),
            "stop_reason": result.stop_reason,
            "output_tokens": result.output_tokens,
            "output_logprobs": result.output_logprobs,
        }
    finally:
        engine.destroy()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--address", default="127.0.0.1:30000")
    parser.add_argument(
        "--prompt", default="What is 17 + 25? Reply with the number only."
    )
    parser.add_argument("--image", type=Path, help="Image to send with the prompt")
    args = parser.parse_args()
    print(
        json.dumps(
            generate(args.model_path, args.address, args.prompt, args.image),
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
