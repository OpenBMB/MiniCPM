# Deploy MiniCPM5-15B-A2.5B with llama.cpp

MiniCPM5-15B-A2.5B (`minicpm5_moe`) is supported in upstream [llama.cpp](https://github.com/ggml-org/llama.cpp) starting from [PR #32644](https://github.com/ggml-org/llama.cpp/pull/32644), merged on 2026-11-29. Prebuilt `llama.cpp` releases cut before that date, including `v1.1.0`, do not include this architecture, so build from master or use build [`b12847`](https://github.com/ggml-org/llama.cpp/releases/tag/b12847) or newer.

## 1. Build llama.cpp

Clone the repository and configure CMake for your hardware:

```bash
git clone https://github.com/ggml-org/llama.cpp.git
cd llama.cpp

# with CUDA toolkit
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=ON
```

For Metal on Apple Silicon or a CPU-only build, omit `-DGGML_CUDA=ON`. Build `llama-server` and `llama-cli` (add `llama-quantize` if you plan to quantize weights yourself):

```bash
cmake --build build --config Release --target llama-server llama-cli -j
```

Built executables are placed in `build/bin/` (or `build\bin\Release\` when using Visual Studio on Windows).

## 2. Download a GGUF model

Pick a file from [openbmb/MiniCPM5-15B-A2.5B-GGUF](https://huggingface.co/openbmb/MiniCPM5-15B-A2.5B-GGUF) based on your available memory:

| File | Disk size | Notes |
| --- | ---: | --- |
| `MiniCPM5-15B-A2.5B-BF16.gguf` | 27.97 GiB | Original BF16 weights. |
| `MiniCPM5-15B-A2.5B-Q8_0.gguf` | 14.87 GiB | 8-bit quantized weights, roughly half the size of BF16. |
| `MiniCPM5-15B-A2.5B-Q4_K_M.gguf` | 8.49 GiB | Smallest weights; try this first if your hardware is memory-constrained. |

Use BF16 when it fits and quality is the priority. Q8_0 and Q4_K_M trade weight precision for lower memory use. Q4_K_M is useful on a device where a larger model would spill to CPU memory. 

Leave extra memory beyond the file size for the KV cache, compute buffers, and (if used) the DSpark draft model. To download a single GGUF file (using `Q4_K_M` as an example):

```bash
hf download openbmb/MiniCPM5-15B-A2.5B-GGUF MiniCPM5-15B-A2.5B-Q4_K_M.gguf --local-dir ./models
GGUF_PATH="$PWD/models/MiniCPM5-15B-A2.5B-Q4_K_M.gguf"
```

## 3. Start the server

Launch an OpenAI-compatible HTTP server:

```bash
./build/bin/llama-server -m "$GGUF_PATH" \
    -a MiniCPM5-15B-A2.5B \
    --port 8080 \
    -ngl 99 -fa on --min-p 0 -c 8192 --jinja
```

- `-c 8192` sets the context size (increase or decrease based on your memory budget; the model supports up to 524,288 tokens).
- `-ngl 99` offloads all layers to the GPU. Lower this number if you run out of VRAM.
- `--min-p 0` disables llama.cpp's default `min_p=0.05` filter. Keeping `min_p=0.05` drops low-probability tokens that help the model break out of repetition loops, so we recommend keeping it at `0`.

If you prefer an interactive terminal session instead of a server:

```bash
./build/bin/llama-cli -m "$GGUF_PATH" -ngl 99 -fa on --min-p 0 -c 8192 --jinja
```

## 4. Speculative decoding with DSpark (optional)

We also release a matching DSpark draft model at [openbmb/MiniCPM5-15B-A2.5B-DSpark-GGUF](https://huggingface.co/openbmb/MiniCPM5-15B-A2.5B-DSpark-GGUF) to speed up decoding without changing the output distribution:

```bash
hf download openbmb/MiniCPM5-15B-A2.5B-DSpark-GGUF MiniCPM5-15B-A2.5B-DSpark.gguf --local-dir ./models
DRAFT_GGUF="$PWD/models/MiniCPM5-15B-A2.5B-DSpark.gguf"

./build/bin/llama-server -m "$GGUF_PATH" \
    -a MiniCPM5-15B-A2.5B \
    --port 8080 \
    -ngl 99 -fa on --min-p 0 -c 8192 --jinja \
    -md "$DRAFT_GGUF" \
    --spec-type draft-dspark \
    --spec-draft-n-max 7 \
    --spec-draft-p-min 0 \
    --n-gpu-layers-draft 99
```

`--spec-draft-n-max` sets the max draft tokens per step (up to `7`). With quantized base weights, acceptance rates can be lower than BF16; if throughput does not improve, try lowering it (for example, to `2`).

## 5. Send a chat request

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

Recommended sampling settings (in llama.cpp, repetition penalty is named `repeat_penalty`):

- **Thinking mode (general tasks, default)**: `temperature=1.0`, `top_p=0.95`, `min_p=0.0` (add `repeat_penalty=1.05` if you encounter repetitive outputs).
- **Creative writing**: `temperature=0.7`, `top_p=0.95`, `min_p=0.0`, `repeat_penalty=1.05`.
- **Non-thinking mode**: `temperature=0.7`, `top_p=0.80`, `top_k=20`, `min_p=0.0`, `presence_penalty=1.5`, `repeat_penalty=1.0`.

## Tool calling

For the extended MiniCPM5 XML parser and Codex tool discovery, you can use the [tool parser branch](https://github.com/tc-mb/llama.cpp/tree/xcy/minicpm5-xml-tool-parser). From the parent of your official checkout, build it in a separate directory. The example uses CUDA. For Metal or CPU, omit `-DGGML_CUDA=ON`.

```bash
git clone --branch xcy/minicpm5-xml-tool-parser https://github.com/tc-mb/llama.cpp.git llama.cpp-tools
cmake -S llama.cpp-tools -B llama.cpp-tools/build -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=ON
cmake --build llama.cpp-tools/build --config Release --target llama-server -j
```

Stop the server from step 3 and launch this build with the same GGUF:

```bash
./llama.cpp-tools/build/bin/llama-server -m "$GGUF_PATH" -a MiniCPM5-15B-A2.5B --port 8080 -ngl 99 -fa on --min-p 0 -c 8192 --jinja
```

The server detects the MiniCPM5 XML format from the target GGUF’s embedded chat template.

Send function definitions in `tools` on `/v1/chat/completions`. For example:

```bash
curl -fsS http://127.0.0.1:8080/v1/chat/completions \
    -H 'Content-Type: application/json' \
    -d '{
        "model": "MiniCPM5-15B-A2.5B",
        "messages": [{"role":"user","content":"Use get_weather for Beijing."}],
        "tools": [{"type":"function","function":{
            "name":"get_weather","description":"Look up the weather in a city.",
            "parameters":{"type":"object","properties":{"city":{"type":"string"}},"required":["city"]}
        }}]
    }'
```

Read the function name and JSON arguments from `choices[0].message.tool_calls`. After executing the function, return its result with the matching `tool_call_id`. For streaming, join the argument fragments for each call before parsing the JSON.

For Codex clients using `/v1/responses`, run tool discovery on the client and send the full history on every turn, including tool-search results and the original call IDs.

## Read the startup log

The GGUF table gives file sizes. The startup log shows how many layers actually moved to the GPU and how much memory llama.cpp allocated for the KV cache and compute buffers. If the file fits on disk but inference runs mostly on CPU, compare the devices reported by `--list-devices` with the layer offload reported when the model loads. On Apple Silicon the weights and these buffers draw from the same unified memory pool.

When enabling DSpark, look for the draft file loading separately, then send a request. A target-only request can succeed even if the target and draft together exceed available memory.

## Common issues

- **Unknown architecture `minicpm5_moe`**: The binary predates the model support. Pull the latest `master` and rebuild.
- **Out of memory**: Switch to `Q4_K_M`, reduce `-c`, or offload fewer layers with `-ngl`. Run `./build/bin/llama-server --list-devices` to verify which GPU backends are available.
- **Check server readiness**: `curl -fsS http://127.0.0.1:8080/health` returns `{"status":"ok"}` once loaded, and `/v1/models` lists the active model alias.

[Agent skill for llama.cpp deployment](../../../skills/minicpm5-15b-a2p5b-deploy-llama-cpp/SKILL.md)
