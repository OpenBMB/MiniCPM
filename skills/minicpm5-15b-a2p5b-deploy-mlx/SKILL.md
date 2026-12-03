---
name: minicpm5-15b-a2p5b-deploy-mlx
description: Run MiniCPM5-15B-A2.5B with MLX-VLM on Apple Silicon. Use for MLX affine 4-bit generation, local Chat Completions, MiniCPM5 tool calling and DSpark.
---

# Run MiniCPM5-15B-A2.5B with MLX-VLM

## Prepare the model and environment

Use an Apple Silicon Mac. Ask for a local MLX snapshot if the user already has one, or use `openbmb/MiniCPM5-15B-A2.5B-MLX`. The affine 4-bit target (group size 128) saves unified memory and may improve decoding speed at some cost to accuracy. Leave space for the KV cache and, when requested, the DSpark draft.

1. Install MLX-VLM from upstream `main` for the MiniCPM5 MoE loader and DSpark. If the user needs the updated tool parser, apply the parser branch on top of upstream before launching. See [installation](../../docs/deployment/minicpm5-15b-a2.5b/mlx.md#install-mlx-vlm) and [tool calling](../../docs/deployment/minicpm5-15b-a2.5b/mlx.md#tool-calling).
2. Confirm that the active interpreter can import the model loader and select the checkpoint.

```bash
python -c 'import platform; from mlx_vlm.models.minicpm5_moe import Model; print(platform.machine(), Model.__module__)'
export MODEL=openbmb/MiniCPM5-15B-A2.5B-MLX
```

For an existing local snapshot, set `MODEL` to its absolute path. Inspect `config.json` for `model_type: minicpm5_moe` and 4-bit affine quantization with group size 128. Keep the tokenizer, chat template and weight file together.

## Choose the entry point

- **Interactive prompt or basic load check.** Run `python -m mlx_vlm.generate --model "$MODEL" --prompt "Say hello."`. For direct token comparisons use [the Python example](../../docs/deployment/minicpm5-15b-a2.5b/mlx.md#stream-in-python) to tokenize the chat template once.
- **Chat API.** Run `python -m mlx_vlm.server --model "$MODEL"`. In another terminal query `curl -fsS http://127.0.0.1:8080/v1/models`. Send the loaded target ID and a user message to `/v1/chat/completions`; check for an assistant reply.
- **Tool calling.** Use the same chat server with the updated parser. Check `loaded_tool_parser` in `/health`, send the guide's function schema, then pass the returned call ID with the tool result in the next request. For SSE, assemble each call's argument fragments before decoding JSON.
- **DSpark.** Restart the server with `--draft-model openbmb/MiniCPM5-15B-A2.5B-DSpark`. Keep the target ID in client requests. The optional `--draft-block-size` includes one target position, so 8 allows up to seven proposals. Compare target-only and draft-assisted decoding with the same prompt and sampling settings. [Draft-length selection](../../docs/deployment/minicpm5-15b-a2.5b/dspark.md)

## Common issues

- If the loader import fails, check that the active interpreter uses an upstream build with `minicpm5_moe` support.
- If a local model loads but a request fails, use the path or ID reported for the loaded model by the server. Verify the request uses the same instance and port.
- If `loaded_tool_parser` is missing or tool markup appears as text, verify the checkpoint includes its chat template, the parser update is present alongside the model loader, and the server has restarted.
