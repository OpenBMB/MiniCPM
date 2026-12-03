---
name: minicpm5-15b-a2p5b-deploy-llama-cpp
description: Run MiniCPM5-15B-A2.5B GGUF weights with llama.cpp on CUDA, Metal, or CPU. Use to build llama.cpp, choose and download a GGUF file, start llama-server or llama-cli, enable DSpark speculative decoding, or set up the MiniCPM5 tool parser for OpenAI tool calls and Codex.
---

# Deploy MiniCPM5-15B-A2.5B with llama.cpp

## 1. Build llama.cpp

Requires a `llama.cpp` build that includes `minicpm5_moe` ([PR #32644](https://github.com/ggml-org/llama.cpp/pull/32644)):

```bash
git clone https://github.com/ggml-org/llama.cpp.git
cd llama.cpp

# with CUDA toolkit
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=ON

# Apple Silicon (Metal is enabled by default) or CPU only
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release

cmake --build build --config Release --target llama-server llama-cli -j
LLAMA_SERVER="$PWD/build/bin/llama-server"
```

Add `llama-quantize` to the `--target` list if you plan to quantize weights yourself.

When using Visual Studio on Windows, the executables are placed in `build\bin\Release\`.

## 2. Choose and download a GGUF file

Pick a file from `openbmb/MiniCPM5-15B-A2.5B-GGUF` and leave extra memory for the KV cache, compute buffers, and (if used) the DSpark draft model:

| File | Disk size | Notes |
| --- | ---: | --- |
| `MiniCPM5-15B-A2.5B-BF16.gguf` | 27.97 GiB | Original BF16 weights. |
| `MiniCPM5-15B-A2.5B-Q8_0.gguf` | 14.87 GiB | 8-bit quantized weights, roughly half the size of BF16. |
| `MiniCPM5-15B-A2.5B-Q4_K_M.gguf` | 8.49 GiB | Smallest weights; try this first if your hardware is memory-constrained. |

To download a single GGUF file (using `Q4_K_M` as an example):

```bash
hf download openbmb/MiniCPM5-15B-A2.5B-GGUF MiniCPM5-15B-A2.5B-Q4_K_M.gguf --local-dir ./models
GGUF_PATH="$PWD/models/MiniCPM5-15B-A2.5B-Q4_K_M.gguf"
```

## 3. Launch

Start the OpenAI-compatible HTTP server (adjust `-c` and `-ngl` to fit available memory; keep `--min-p 0` so llama.cpp's default `min_p=0.05` does not trigger repetition loops):

```bash
"$LLAMA_SERVER" -m "$GGUF_PATH" \
    -a MiniCPM5-15B-A2.5B \
    --port 8080 \
    -ngl 99 -fa on --min-p 0 -c 8192 --jinja
```

For interactive terminal chat:

```bash
./build/bin/llama-cli -m "$GGUF_PATH" -ngl 99 -fa on --min-p 0 -c 8192 --jinja
```

For DSpark speculative decoding, download the matching draft GGUF and restart the server (lower `--spec-draft-n-max`, e.g., to `2`, if quantized weights have lower acceptance rate):

```bash
hf download openbmb/MiniCPM5-15B-A2.5B-DSpark-GGUF MiniCPM5-15B-A2.5B-DSpark.gguf --local-dir ./models
DRAFT_GGUF="$PWD/models/MiniCPM5-15B-A2.5B-DSpark.gguf"

"$LLAMA_SERVER" -m "$GGUF_PATH" \
    -a MiniCPM5-15B-A2.5B \
    --port 8080 \
    -ngl 99 -fa on --min-p 0 -c 8192 --jinja \
    -md "$DRAFT_GGUF" \
    --spec-type draft-dspark \
    --spec-draft-n-max 7 \
    --spec-draft-p-min 0 \
    --n-gpu-layers-draft 99
```

## 4. Verify the service

In a second terminal, check `/health` and send a chat request:

```bash
curl -fsS http://127.0.0.1:8080/health
```

```bash
curl -fsS http://127.0.0.1:8080/v1/chat/completions \
    -H 'Content-Type: application/json' \
    -d '{
        "model": "MiniCPM5-15B-A2.5B",
        "messages": [{"role": "user", "content": "Who are you? Please briefly introduce yourself."}],
        "temperature": 1.0,
        "top_p": 0.95,
        "min_p": 0.0,
        "max_tokens": 512
    }'
```

Recommended sampling settings (use `repeat_penalty` in llama.cpp):

- **Thinking mode (general tasks, default)**: `temperature=1.0`, `top_p=0.95`, `min_p=0.0` (add `repeat_penalty=1.05` if repetitive).
- **Creative writing**: `temperature=0.7`, `top_p=0.95`, `min_p=0.0`, `repeat_penalty=1.05`.
- **Non-thinking mode**: `temperature=0.7`, `top_p=0.80`, `top_k=20`, `min_p=0.0`, `presence_penalty=1.5`, `repeat_penalty=1.0`.

## 5. Tool calling

For MiniCPM5 XML tool calls and Codex tool discovery, build the tool parser branch in a separate directory (CUDA example; omit `-DGGML_CUDA=ON` for Metal or CPU):

```bash
git clone --branch xcy/minicpm5-xml-tool-parser https://github.com/tc-mb/llama.cpp.git llama.cpp-tools
cmake -S llama.cpp-tools -B llama.cpp-tools/build -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=ON
cmake --build llama.cpp-tools/build --config Release --target llama-server -j
```

Stop the server from step 3 and launch this build with the same GGUF. Keep `--jinja`: without it, requests that carry `tools` fail with `tools param requires --jinja flag`.

```bash
./llama.cpp-tools/build/bin/llama-server -m "$GGUF_PATH" -a MiniCPM5-15B-A2.5B --port 8080 -ngl 99 -fa on --min-p 0 -c 8192 --jinja
```

The server detects the MiniCPM5 XML format from the target GGUF's embedded chat template. Send function definitions in `tools` on `/v1/chat/completions` and read `choices[0].message.tool_calls`; return the result with the matching `tool_call_id`. For streaming, join the argument fragments for each call before parsing JSON. For Codex clients on `/v1/responses`, run tool discovery on the client and send the full history each turn, including tool-search results and the original call IDs.

## Common issues

- Unknown architecture `minicpm5_moe`: the binary predates the model support; pull the latest `master` and rebuild.
- Out of memory: switch to `Q4_K_M`, lower `-c`, or offload fewer layers with `-ngl`.
- Check readiness with `curl -fsS http://127.0.0.1:8080/health`; it returns `{"status":"ok"}` once the model is loaded.

## Deployment guide

[MiniCPM5-15B-A2.5B with llama.cpp](../../docs/deployment/minicpm5-15b-a2.5b/llama_cpp.md)
