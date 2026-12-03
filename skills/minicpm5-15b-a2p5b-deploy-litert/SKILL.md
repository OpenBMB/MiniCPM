---
name: minicpm5-15b-a2p5b-deploy-litert
description: Run MiniCPM5-15B-A2.5B (the sparse MoE model: 15B total, ~2.5B active) on-device with Google's LiteRT-LM runtime — the litert-lm CLI or its OpenAI-compatible server on desktops and servers, the same .litertlm bundle on CPU or GPU. Use when the user says "MiniCPM5-15B", "15B-A2.5B", "A2.5B", "sparse MoE", or mentions LiteRT / litertlm for this model. Phones are out of scope for these bundles (7.6-15 GB files); for the 2B / 1B models use the minicpm5-deploy-litert skill instead.
---

# Deploy MiniCPM5-15B-A2.5B with LiteRT-LM (desktop / server)

[LiteRT-LM](https://github.com/google-ai-edge/LiteRT-LM), Google's on-device runtime built on [LiteRT](https://github.com/google-ai-edge/litert) (formerly TensorFlow Lite). The bundles keep the **sparse MoE form** through LiteRT's `moe` custom op. One `.litertlm` bundle, CPU or GPU, via a CLI, an OpenAI-compatible server, and Python. The bundles are hosted in `openbmb/MiniCPM5-15B-A2.5B-LiteRT`. Human-readable reference: [`docs/deployment/minicpm5-15b-a2.5b/litert.md`](../../docs/deployment/minicpm5-15b-a2.5b/litert.md).

**Runtime gate: `litert-lm` 0.20.0 or newer is required** (see pitfalls). Check before anything else:

```bash
litert-lm --version    # must print 0.20.0 or newer
```

## Required input

| Var | Example | Default |
| --- | --- | --- |
| `LITERT_REPO` | `openbmb/MiniCPM5-15B-A2.5B-LiteRT` | `openbmb/MiniCPM5-15B-A2.5B-LiteRT` |
| `FILE` | `MiniCPM5-15B-A2.5B_mixed.litertlm` (8.28 GB, the default), `MiniCPM5-15B-A2.5B_int8.litertlm` (15.08 GB, best quality, needs ≥32 GB RAM), or `MiniCPM5-15B-A2.5B_int4.litertlm` (7.58 GB, size-first, quality-degraded) | `MiniCPM5-15B-A2.5B_mixed.litertlm` |
| `BACKEND` | `gpu` (Apple silicon measured at 45-59 tok/s decode on an M5; needs Metal or Vulkan) or `cpu` (3.9-5.3 tok/s on 8 server threads; on an M5 the int4 file decodes at 7.8 tok/s) | `gpu` on macOS, `cpu` otherwise |
| `THINKING` | `true` (reason first) or `false` (direct answer) | `false` |
| `PROMPT` | `1+1=?` | `1+1=?` |

## Steps

### 1. Install (once)

```bash
uv tool install litert-lm          # picks up 0.20.0+; older versions cannot load these bundles
uv tool upgrade litert-lm          # instead, when an older version is already installed
litert-lm --version                # must be >= 0.20.0 before continuing
```

### 2A. Run a pre-converted bundle (desktop / server CLI)

```bash
litert-lm run --from-huggingface-repo="${LITERT_REPO}" "${FILE}" \
    --backend "${BACKEND}" --thinking "${THINKING:-false}" --prompt "${PROMPT}"
```

The first run downloads the file into `~/.litert-lm/cache/huggingface/<repo>/`; later runs skip the download. With thinking on, the reasoning prints between `[thought]` and `[/thought]` and the answer follows; `--thinking-budget 2048` caps the reasoning (the default context is 4096 — a larger budget, such as 4096 for math, requires raising `--max-num-tokens` to match). OpenBMB recommends `temperature 1.0` with `top_p 0.95`; the CLI defaults to greedy (top-k 1), so pass a `--top-k` above 1 together with them — 40 is a common choice. A 15B-scale model reasons at length — on constrained hardware pass `--thinking false` for direct answers.

### 2B. OpenAI-compatible server (desktop / server)

```bash
litert-lm import --from-huggingface-repo="${LITERT_REPO}" "${FILE}" minicpm5-15b-a2.5b
litert-lm serve --host 127.0.0.1 --port 9379
curl http://127.0.0.1:9379/v1/chat/completions -H "Content-Type: application/json" \
    -d '{"model": "minicpm5-15b-a2.5b", "messages": [{"role": "user", "content": "1+1=?"}], "reasoning_effort": "none"}'
```

`reasoning_effort` `none` = direct answer, any other value = thinking on; the cap field is `max_completion_tokens`; `top_k` is accepted alongside `temperature` / `top_p` / `seed`; `"stream": true` streams ([server guide](https://developers.google.com/edge/litert-lm/cli/openai_server)).

### 3. Validate

The reply contains `2` for `1+1=?`: with `--thinking false` it is the whole reply; with thinking on it follows `[/thought]`. Through the server (step 2B), the same check is HTTP 200 with `choices[0].message.content` containing `2`, and `GET /v1/models` lists `minicpm5-15b-a2.5b`. If the file loads and generation works, the deployment is good; quality differences between files are expected behavior, not failure (see pitfalls).

## Common pitfalls

- **`litert-lm` older than 0.20.0 cannot load these bundles.** Before 0.20.0 the MoE kernels do not implement this model's `silu` expert activation; engine creation fails on CPU and GPU alike with `ERROR: moe node #N unsupported activation='silu'`. Upgrade with `uv tool upgrade litert-lm`.
- **int8 needs ≥32 GB of RAM.** On a 16 GB machine the 15.08 GB file cannot be cached and decode drops to hundredths of a token per second; use mixed there.
- **On a Mac, do not run the mixed file on the CPU.** Its int8-dynamic layers take a slow kernel path in the macOS CPU build — a 256-token decode takes over ten minutes. Use the GPU, or the int4 file on CPU. Linux CPUs are unaffected.
- **int4 output is visibly degraded.** This is expected for that file, not a broken deployment; use mixed unless size matters most.
- **Free memory before GPU runs on 16 GB Macs.** The weight load needs room to evict cold pages; with the swap file already full the run can slow down by two orders of magnitude.
- **First run per backend is slow**: an XNNPACK weight cache is written beside the file on the CPU, kernels are compiled on the GPU (`--cache no` to skip the disk cache).
- **Temperature without top-k does nothing**: pass `--top-k` above 1 together with `--top-p` / `--temperature` (the default is greedy).
- **Scripts**: the CLI reads stdin; redirect it (`< /dev/null`) when running from a job with an open pipe.

## Reference

- [Deploy MiniCPM5-15B-A2.5B with LiteRT-LM](../../docs/deployment/minicpm5-15b-a2.5b/litert.md) — recipes, accuracy and speed tables, all pitfalls
- [Running MiniCPM5-15B-A2.5B on iPhone](../../docs/deployment/minicpm5-15b-a2.5b/minicpm5_on_ios.md) — this same model on phones through the GGUF builds
- [Tool usage & agentic integration](../../docs/deployment/minicpm5-15b-a2.5b/tool_usage.md) — the function-calling specification these bundles follow
- [LiteRT-LM guides](https://developers.google.com/edge/litert-lm) — CLI, server, Python, Android, Swift
