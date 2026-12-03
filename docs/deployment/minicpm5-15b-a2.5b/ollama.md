# Deploy MiniCPM5-15B-A2.5B with Ollama

[Ollama](https://ollama.com) is the easiest CLI / daemon path to run MiniCPM5-15B-A2.5B on a laptop or desktop — one binary, no Python, no CUDA toolkit. It consumes the same GGUF files as `llama.cpp`. Only 2.5B of the 15B parameters are active per token, so the model runs at small-model speed and Q4_K_M fits a 16 GB machine.

> ⚠️ **Engine requirement.** The `minicpm5_moe` GGUF architecture (gated GQA attention, leading dense FFN layers, routed + shared experts) landed in `llama.cpp` [PR #32644](https://github.com/ggml-org/llama.cpp/pull/32644), merged 2026-11-29. Stock Ollama releases up to 0.40.19 bundle an engine **without** it — `ollama run` fails with `error loading model: unknown model architecture: 'minicpm5_moe'`. Upgrade to a release whose engine includes that merge, or swap the engine binary yourself (verified on Apple Silicon, ~10 min build) — see [Step 0](#step-0--engine-with-minicpm5_moe-support).

## TL;DR

```bash
brew install ollama                 # macOS
# or: curl -fsSL https://ollama.com/install.sh | sh   (Linux)

# --- Step 0: engine with minicpm5_moe support (skip if your release has it) ---
git clone https://github.com/ggml-org/llama.cpp llama.cpp-minicpm5 && cd llama.cpp-minicpm5
git checkout e18d1b21
cmake -S . -B build-static -DBUILD_SHARED_LIBS=OFF -DGGML_METAL_EMBED_LIBRARY=ON -DCMAKE_BUILD_TYPE=Release
cmake --build build-static --config Release --target llama-server -j
ENGINE_DIR="$(brew --prefix ollama)/libexec/lib/ollama"
cp "$ENGINE_DIR/llama-server" "$ENGINE_DIR/llama-server.orig"
cp build-static/bin/llama-server "$ENGINE_DIR/llama-server"
# --- end Step 0 ---

OLLAMA_FLASH_ATTENTION=1 OLLAMA_KV_CACHE_TYPE=q8_0 ollama serve &

# Pull the released GGUF and create the Ollama model
mkdir -p ~/minicpm5-15b-a2.5b && cd ~/minicpm5-15b-a2.5b
huggingface-cli download openbmb/MiniCPM5-15B-A2.5B-GGUF MiniCPM5-15B-A2.5B-Q4_K_M.gguf --local-dir .

QUANT=Q4_K_M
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

# Stop on either EOS or the chat-template terminator
PARAMETER stop "<|im_end|>"
PARAMETER stop "</s>"

# Defaults are tuned for think mode
PARAMETER temperature 1.0
PARAMETER top_p 0.95
PARAMETER num_ctx 8192
EOF

ollama create minicpm5-15b-a2.5b -f Modelfile
ollama run minicpm5-15b-a2.5b
```

## Step 0 — engine with `minicpm5_moe` support

`minicpm5_moe` is too new for every current Ollama release: the model loads only with an engine built from `llama.cpp` commit `e18d1b21` (PR #32644) or newer. The symptom on older engines:

```text
$ ollama run minicpm5-15b-a2.5b
error loading model: unknown model architecture: 'minicpm5_moe'
```

Ollama's server embeds a plain `llama-server` binary, so the fix is to build the engine from `llama.cpp` and swap it in (Homebrew paths shown; adjust `ENGINE_DIR` for other installs):

```bash
git clone https://github.com/ggml-org/llama.cpp llama.cpp-minicpm5
cd llama.cpp-minicpm5
git checkout e18d1b21                # or any later master

# static build: no shared libs, Metal kernels embedded -> drop-in replacement
cmake -S . -B build-static \
    -DBUILD_SHARED_LIBS=OFF -DGGML_METAL_EMBED_LIBRARY=ON -DCMAKE_BUILD_TYPE=Release
cmake --build build-static --config Release --target llama-server -j

ENGINE_DIR="$(brew --prefix ollama)/libexec/lib/ollama"
cp "$ENGINE_DIR/llama-server" "$ENGINE_DIR/llama-server.orig"   # stock backup (cp -n if re-running)
cp build-static/bin/llama-server "$ENGINE_DIR/llama-server"
```

Restart the server and verify the swap:

```bash
pkill -f "ollama serve"; sleep 1
OLLAMA_FLASH_ATTENTION=1 OLLAMA_KV_CACHE_TYPE=q8_0 ollama serve &

$(brew --prefix ollama)/libexec/lib/ollama/llama-server --version
# prints the commit you built; it must be e18d1b21 (PR #32644) or a later main commit
```

Notes:

- **Restore** any time: `mv "$ENGINE_DIR/llama-server.orig" "$ENGINE_DIR/llama-server"`.
- `brew upgrade ollama` installs a fresh versioned Cellar directory, which discards the swap — check whether the upgraded release already bundles `minicpm5_moe`; if not, repeat this step against the new path.
- The swapped binary is a vanilla `llama.cpp` server; ordinary GGUF models load through the same code path. If another model misbehaves, restore the backup.
- A future Ollama release that bundles this `llama.cpp` merge makes this whole step a no-op — try `ollama run` first and only swap on the error above.

## Get a GGUF

Pull a released quant:

```bash
huggingface-cli download openbmb/MiniCPM5-15B-A2.5B-GGUF MiniCPM5-15B-A2.5B-Q4_K_M.gguf --local-dir .
```

For custom quants, convert the HF checkpoint yourself, using the same `llama.cpp` checkout from Step 0 (the converter understands `MiniCPM5MoEForCausalLM` natively, including the gated-attention Q/G split and expert grouping):

```bash
pip install -r requirements/requirements-convert_hf_to_gguf.txt
python3 convert_hf_to_gguf.py /path/to/MiniCPM5-15B-A2.5B \
    --outtype bf16 --outfile MiniCPM5-15B-A2.5B-BF16.gguf

cmake --build build-static --target llama-quantize -j
./build-static/bin/llama-quantize \
    MiniCPM5-15B-A2.5B-BF16.gguf MiniCPM5-15B-A2.5B-Q4_K_M.gguf Q4_K_M
```

For best Q4 quality, calibrate with an importance matrix first (`llama-imatrix` over ~7M tokens, then `llama-quantize --imatrix`).

## Choosing a quant

| Quant | Disk | Quality | Machine |
| --- | --- | --- | --- |
| BF16 | 27.97 GiB | reference | 32 GB+ |
| Q8_0 | 14.87 GiB | ~indistinguishable from BF16 | 24 GB+ |
| **Q4_K_M** | **8.49 GiB** | small drop, ideal for laptops | **16 GB** *(default)* |

## API access

Ollama serves an OpenAI-compatible REST endpoint on `http://localhost:11434/v1`:

```bash
curl http://localhost:11434/v1/chat/completions \
    -H "Content-Type: application/json" \
    -d '{
        "model": "minicpm5-15b-a2.5b",
        "messages": [{"role": "user", "content": "用一句话解释 MoE。"}],
        "temperature": 1.0, "top_p": 0.95, "max_tokens": 1024
    }'
```

Or use the Ollama-native API:

```bash
curl http://localhost:11434/api/chat -d '{
    "model": "minicpm5-15b-a2.5b",
    "messages": [{"role":"user","content":"1+1=?"}],
    "stream": false,
    "options": {"temperature": 1.0, "top_p": 0.95}
}'
```

## Think vs No-think

The embedded MiniCPM5 chat template enables thinking by default: when `enable_thinking` is omitted it emits an open `<think>` block, and only an explicit `enable_thinking=false` suppresses it. The Modelfile path does not expose that flag, so `/api/chat` requests always start in thinking mode. To get a no-think answer, use raw mode and write the empty think block yourself, exactly like MiniCPM5-2B:

```bash
curl http://localhost:11434/api/generate -d '{
    "model": "minicpm5-15b-a2.5b",
    "raw": true,
    "prompt": "<|im_start|>user\n鸡兔同笼，共35个头94只脚，鸡兔各几只？<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n",
    "options": {"temperature": 1.0, "top_p": 0.95}
}'
```

> ℹ️ With the new-engine Ollama from Step 0, `ollama show minicpm5-15b-a2.5b` reports the GGUF-embedded Jinja chat template as the active template and lists `thinking` + `tools` capabilities: the engine applies the full ChatML template (think markers, tool blocks) natively. The explicit Go `TEMPLATE` block in the Modelfile above is what older Ollama versions need — both coexist fine.

## Higher throughput on Apple Silicon

For long-context workloads, raise `num_ctx`:

```Modelfile
PARAMETER num_ctx 32768
```

For sustained throughput with larger KV caches, set `OLLAMA_FLASH_ATTENTION=1 OLLAMA_KV_CACHE_TYPE=q8_0` in the environment before `ollama serve`.

On 16 GB machines stay with **Q4_K_M** (8.49 GiB) and `num_ctx 8192` — weights plus a q8_0 KV cache fit the ~12 GiB default Metal budget. MoE keeps only 2.5B parameters active per token, so expect throughput closer to a small dense model than to a 15B dense one.

## See also

- [`llama_cpp.md`](./llama_cpp.md) — the engine behind Ollama; full GGUF build pipeline
- [`lmstudio.md`](./lmstudio.md) — desktop GUI consumer of the same GGUFs
- [`mlx.md`](./mlx.md) — alternative on-device path on Apple Silicon (faster for Q4)
