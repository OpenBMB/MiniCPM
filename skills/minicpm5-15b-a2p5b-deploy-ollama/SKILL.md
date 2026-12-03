---
name: minicpm5-15b-a2p5b-deploy-ollama
description: Run MiniCPM5-15B-A2.5B (MoE) via Ollama on macOS / Linux laptop using the released GGUF. Use when the user wants "ollama run", "ollama pull", a Modelfile-driven setup, or one-line laptop deployment of the 15B model.
---

# Deploy MiniCPM5-15B-A2.5B with Ollama

One-binary, no-Python laptop deployment. Consumes the released GGUF. Only 2.5B parameters are active per token, so the 15B runs at small-model speed and Q4_K_M fits a 16 GB machine.

## Required input

| Var | Example | Default |
| --- | --- | --- |
| `GGUF_REPO` | `openbmb/MiniCPM5-15B-A2.5B-GGUF` | required |
| `QUANT` | `Q4_K_M` (8.49 GiB, recommended) / `Q8_0` (14.87 GiB) / `BF16` (27.97 GiB) | `Q4_K_M` |
| `MODEL_NAME` | `minicpm5-15b-a2.5b` | `minicpm5-15b-a2.5b` |

## Steps

### 1. Install Ollama (once)

```bash
brew install ollama                                # macOS
# or:
curl -fsSL https://ollama.com/install.sh | sh      # Linux

OLLAMA_FLASH_ATTENTION=1 OLLAMA_KV_CACHE_TYPE=q8_0 ollama serve &
```

### 2. Check / swap the engine (minicpm5_moe)

The GGUF needs an engine from `llama.cpp` commit `e18d1b21` (PR #32644) or newer. Stock Ollama up to 0.40.19 does not have it — `ollama run` fails with `unknown model architecture: 'minicpm5_moe'`. If your release does not bundle that merge yet, build and swap:

```bash
git clone https://github.com/ggml-org/llama.cpp llama.cpp-minicpm5 && cd llama.cpp-minicpm5
git checkout e18d1b21
cmake -S . -B build-static -DBUILD_SHARED_LIBS=OFF -DGGML_METAL_EMBED_LIBRARY=ON -DCMAKE_BUILD_TYPE=Release
cmake --build build-static --config Release --target llama-server -j

ENGINE_DIR="$(brew --prefix ollama)/libexec/lib/ollama"
cp "$ENGINE_DIR/llama-server" "$ENGINE_DIR/llama-server.orig"
cp build-static/bin/llama-server "$ENGINE_DIR/llama-server"
```

Restart the server, then verify the swap:

```bash
"$ENGINE_DIR/llama-server" --version    # -> e18d1b21, the PR #32644 merge commit
```

### 3. Download the GGUF + write Modelfile

```bash
mkdir -p ~/${MODEL_NAME} && cd ~/${MODEL_NAME}

huggingface-cli download ${GGUF_REPO} MiniCPM5-15B-A2.5B-${QUANT}.gguf --local-dir .

cat > Modelfile <<EOF
FROM ./MiniCPM5-15B-A2.5B-${QUANT}.gguf

# MiniCPM5 basic chat template
TEMPLATE """{{- if .Messages -}}
{{- range .Messages -}}
<|im_start|>{{ .Role }}
{{ .Content }}<|im_end|>
{{ end -}}
<|im_start|>assistant
{{ end -}}"""

PARAMETER stop "<|im_end|>"
PARAMETER stop "</s>"

# Defaults tuned for think mode
PARAMETER temperature 1.0
PARAMETER top_p 0.95
PARAMETER num_ctx 8192
EOF
```

On 16 GB machines use `Q4_K_M`; `Q8_0` / `BF16` need 24 GB / 32 GB+.

### 4. Create + run

```bash
ollama create ${MODEL_NAME} -f Modelfile
ollama run ${MODEL_NAME}
```

### 5. Validate via OpenAI-compatible API

```bash
curl http://localhost:11434/v1/chat/completions \
    -H "Content-Type: application/json" \
    -d '{
        "model": "minicpm5-15b-a2.5b",
        "messages": [{"role": "user", "content": "1+1=?"}],
        "temperature": 1.0, "top_p": 0.95, "max_tokens": 64
    }'
```

Expected: `"2"` in the reply. With an engine swapped in Step 2, `ollama show ${MODEL_NAME}` should also report `architecture: minicpm5_moe` and list `thinking` + `tools` capabilities, because that engine applies the GGUF's embedded chat template. On an older stock engine those two capabilities do not appear.

## Think vs No-think

The template enables thinking by default and the Modelfile path does not expose the template's `enable_thinking` flag, so `/api/chat` always starts in thinking mode. To force **no-think**, use raw mode and write the empty think block manually:

```bash
curl http://localhost:11434/api/generate -d '{
    "model": "minicpm5-15b-a2.5b",
    "raw": true,
    "prompt": "<|im_start|>user\n鸡兔同笼…<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n",
    "options": {"temperature": 1.0, "top_p": 0.95}
}'
```

## Common pitfalls

- **`error loading model: unknown model architecture: 'minicpm5_moe'`**: engine too old — do Step 2.
- **`Error: invalid file magic`**: corrupted download. Re-run `huggingface-cli download`.
- **Worked before, broke after `brew upgrade ollama`**: the upgrade replaced the swapped engine — repeat Step 2 (or confirm the new release already bundles `minicpm5_moe`).
- **OOM / process killed on 16 GB**: use `Q4_K_M`, keep `num_ctx 8192`, serve with `OLLAMA_KV_CACHE_TYPE=q8_0`.

## When NOT to use

- Highest throughput on Mac → `minicpm5-15b-a2p5b-deploy-mlx` (Q4 build)
- GUI experience → `minicpm5-15b-a2p5b-deploy-lmstudio`
- NVIDIA GPU production → `minicpm5-15b-a2p5b-deploy-vllm` / `minicpm5-15b-a2p5b-deploy-sglang`

## Reference

[`docs/deployment/minicpm5-15b-a2.5b/ollama.md`](../../docs/deployment/minicpm5-15b-a2.5b/ollama.md)
