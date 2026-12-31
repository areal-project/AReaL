# Ling-3.2-flash with AReaL

## Using a running SGLang service

Set `MODEL_PATH` to the local Ling checkpoint. The client uses
`RemoteSGLangEngine.agenerate` and checks that each generated token has a finite log
probability. Use the address of your running server.

From the same node, use the AReaL Python environment to send a request. Pass `--prompt`
to change the question. The server stays running after the request.

```bash
python -m examples.vlm.ling32_flash.request \
  --model-path "$MODEL_PATH" --address 127.0.0.1:30000
```

Pass `--image /path/to/input.png --prompt "What is shown in the image?"` to send an
image through the same AReaL client.

## Checkpoints and training data

To export a Megatron checkpoint for inference, follow the
[DCP to Hugging Face guide](DCP_EXPORT.md). For multimodal SFT, follow the
[Bailing data preparation guide](../../bailing/sft/README.md).
