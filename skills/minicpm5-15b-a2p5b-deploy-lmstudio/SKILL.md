---
name: minicpm5-15b-a2p5b-deploy-lmstudio
description: Run MiniCPM5-15B-A2.5B GGUF with LM Studio or llmster, using a separate llama-server backend until official runtime support is available, then the regular official-runtime workflow. Use for LM Studio model import, lms CLI loading, local Chat Completions serving, runtime selection, or deployment troubleshooting on Apple Silicon and Linux CUDA, including DSpark and tool calling.
---

# Deploy MiniCPM5-15B-A2.5B with LM Studio

Use LM Studio's model manager and OpenAI-compatible API with a GGUF runtime that supports `minicpm5_moe`. The [deployment guide](../../docs/deployment/minicpm5-15b-a2.5b/lmstudio.md) contains the installation and backend packaging commands. For an official runtime that predates MiniCPM5 MoE support, use the separate backend. Once official support is available, use the same import, load and serve workflow as MiniCPM5-1B/2B with this model's GGUF and identifier.

## Required input

| Input | Example | Selection |
| --- | --- | --- |
| Platform | Apple Silicon / Linux x86-64 NVIDIA | Use the matching Metal / CUDA runtime and server binary. |
| Installation | LM Studio desktop or headless llmster | Reuse the user's installation; llmster needs no GUI onboarding. |
| `GGUF_PATH` | `/path/to/MiniCPM5-15B-A2.5B-Q4_K_M.gguf` | Reuse a local file or download the requested quantization. |
| `MODEL_KEY` | `minicpm5-15b-a2.5b` | Read from `lms ls`; choose the exact file when multiple variants exist. |
| `SERVER_DIR` | Complete llama.cpp `build/bin` directory | Required only for the custom backend; include libraries and device resources. |
| `BASE_RUNTIME` | Installed versioned official backend directory | Required only for the custom backend; match OS, CPU architecture and GPU. |

Use inputs already provided. Choose BF16 when memory permits and quality is the priority. Quantized weights can lose accuracy and are useful when the original model does not fit or lower weight bandwidth improves decoding speed. BF16, Q8_0 and Q4_K_M occupy 27.97, 14.87 and 8.49 GiB respectively, before KV cache and runtime buffers. Do not promise a speedup independent of device and layer placement.

## Desktop chat on Apple Silicon

1. Check **Settings → Runtime** for a llama.cpp engine with `minicpm5_moe` support. If the installed engine predates model support, follow the guide to [prepare llama-server](../../docs/deployment/minicpm5-15b-a2.5b/lmstudio.md#2-prepare-your-llama-server-build) and [package the separate backend](../../docs/deployment/minicpm5-15b-a2.5b/lmstudio.md#3-create-a-separate-backend), then reopen the app.
2. Open **Library → My Models**, select the local GGUF, and check its filename and quantization in **Info**. Under **Load → Engine Override**, choose the compatible engine for this model. **None** uses the GGUF default from **Settings → Runtime**.
3. Click **Load Model** and confirm. In **Chat → Pick a model**, choose that instance under **Currently Loaded**. Send a question with a known answer and check the final reply in the chat window. [Desktop loading instructions](../../docs/deployment/minicpm5-15b-a2.5b/lmstudio.md#load-a-gguf-on-the-desktop)

## Headless deployment

### 1. Install and select the runtime

For a new headless installation, use the [llmster installation commands](../../docs/deployment/minicpm5-15b-a2.5b/lmstudio.md#1-install-lm-studios-headless-service). For an existing desktop installation, use its bootstrapped CLI.

```bash
LMS="$HOME/.lmstudio/bin/lms"
"$LMS" runtime ls
"$LMS" ps
```

For the current deployment, proceed to step 2 and configure the separate backend. Upstream model support starts with llama.cpp [b12847](https://github.com/ggml-org/llama.cpp/releases/tag/b12847). The guide uses b12856 with llmster 0.1.2+1 and the official 2.83.0 bridge as its packaging example; installing standalone llama.cpp alone does not update LM Studio's engine. This is a manual manifest integration.

If official support has since become available, confirm the selected official runtime includes MiniCPM5 MoE support, follow step 5 below, and skip custom backend packaging. Do not identify support from the LM Studio application version alone.

### 2. Set up the separate backend for current deployments

1. Inspect the selected runtime and loaded models. Finish active requests before stopping llmster or quitting the desktop app; this unloads models. Save the official runtime ID for rollback.
2. Reuse a compatible `llama-server` build or compile only that target. Choose CUDA for NVIDIA or Metal for Apple Silicon. Check `--version` and `--list-devices`; on Linux, resolve CUDA library dependencies. A released GGUF needs no Transformers installation or conversion.
3. Follow [Create a separate backend](../../docs/deployment/minicpm5-15b-a2.5b/lmstudio.md#3-create-a-separate-backend). Copy the official runtime to a new versioned directory and place the full server build under `upstream/`. Preserve the original backend, bridge libraries, `target_libraries`, platform and GPU metadata.
4. Set `engine_protocol_server.runtime_kind` to `llama-server` and point `executable_relative_path` to the launcher. Forward LM Studio's arguments unchanged. Keep custom llama.cpp libraries separate from the official bridge. The Linux launcher searches the custom build before the matching CUDA vendor directory.
5. Give the copied manifest a distinct name. The 2.83.0 `display-data.json` uses locale/metadata pairs in a list; use the guide's handling of that structure. Restart the service, wait for discovery, and select the resulting `DEV_RUNTIME`.

```bash
"$LMS" daemon up
"$LMS" runtime ls
"$LMS" runtime select "$DEV_RUNTIME"
```

Do not invent `lms runtime register` or use `lms dev` to build a runtime. A version label on the copied bridge does not identify its underlying server build. Runtime selection affects subsequent loads, so reload any existing model instance. Recheck compatibility when changing either the bridge or engine version.

### 3. Import and load the GGUF

If the user has no local GGUF, use the [download instructions](../../docs/deployment/minicpm5-15b-a2.5b/lmstudio.md#4-import-and-load-the-gguf). Import with a symbolic link to retain the original file; it must remain accessible to the service.

```bash
"$LMS" import "$GGUF_PATH" --symbolic-link \
    --user-repo openbmb/MiniCPM5-15B-A2.5B-GGUF -y
"$LMS" ls
"$LMS" load minicpm5-15b-a2.5b --identifier MiniCPM5-15B-A2.5B
"$LMS" ps
"$LMS" server start --port 1234
```

Substitute the model key or full indexed path shown by `lms ls`. Do not use `-y` with an ambiguous model key: it can select the wrong quantization. Leave GPU offload, parallelism and context length at LM Studio's defaults unless the user's requirements or an actual resource problem calls for an override. Use `--gpu off` only for an intentional CPU-only deployment. The port is explicit so subsequent requests target the same endpoint.

### 4. Verify the API

```bash
curl -fsS http://127.0.0.1:1234/v1/models
curl -fsS http://127.0.0.1:1234/v1/chat/completions \
    -H 'Content-Type: application/json' \
    -d '{"model":"MiniCPM5-15B-A2.5B","messages":[{"role":"user","content":"Who are you? Please briefly introduce yourself."}],"temperature":1.0,"top_p":0.95,"max_tokens":512}'
```

Check `choices[0].message.content` for a completed answer and inspect `finish_reason`. Reasoning may be separate in `message.reasoning_content`; reasoning alone is not a final answer. If output ends with `length`, increase the request budget as needed. For a streaming client, use the guide's SSE example and check content deltas and the terminating `[DONE]` event.

Requests must pass through LM Studio's API. A direct request to a separately started llama-server does not verify this integration. LM Studio manages the internal process, port and authentication arguments; do not hardcode them in the launcher or log generated keys. Successful import or runtime discovery alone does not prove generation works.

### 5. Switch to the official runtime when supported

Follow the guide's [official-runtime transition](../../docs/deployment/minicpm5-15b-a2.5b/lmstudio.md#6-use-the-official-runtime-after-model-support-is-available). Finish active requests, unload the model, install the supported official runtime with `lms runtime get`, and choose it with `lms runtime select`. Reload the existing GGUF and repeat the API check in step 4. No backend copying or manifest editing is needed for this path.

For new deployments with official support, use the same model import, load and local server workflow as [MiniCPM5-1B/2B](../minicpm5-deploy-lmstudio/SKILL.md), substituting this model's GGUF and identifier. Keep the minimal launch options above; do not copy old model-specific runtime versions or context limits.

## Tool calling and DSpark

Follow [steps 7 and 8 of the recipe](../../docs/deployment/minicpm5-15b-a2.5b/lmstudio.md#7-use-tool-calling). Tool execution belongs to the caller: parse structured `tool_calls`, validate the function and arguments, execute the allowed function, then return a `role: tool` message with the same call ID. Preserve the assistant message, including reasoning fields if present.

1. With the target-only instance loaded, run `python3 scripts/smoke_tools.py --model MiniCPM5-15B-A2.5B --out /path/to/baseline` from this skill directory. Require `PASS 7` and save response/SSE evidence. The fixtures cover required and auto selection, result return, streamed calls and result return, and typed JSON arguments.
2. Obtain the matching `MiniCPM5-15B-A2.5B-DSpark.gguf` on the service machine. The reference file is 862,445,472 bytes, SHA256 `13841d58795d722acfe260b30f8ef2bcd7dfa83709309287d399bb7ecd46df9e`. Set its absolute path in `DSPARK_GGUF` and budget extra memory for it.
3. Start `lms log stream --source runtime` into an evidence file. Unload this task's target-only instance; keep the custom backend selected and the LM Studio API running.
4. Use the recipe's isolated Node.js/npm directory with `@lmstudio/sdk@2.1.0` and [scripts/load_dspark.mjs](scripts/load_dspark.mjs). The public `llamaCppArgumentsOverride` passes DSpark flags to b12856; retain `excludeAllConfig: false` and generated port/authentication settings. Do not use the simple-draft or MTP selector for DSpark, invent a DSpark CLI switch, or silently rely on unsupported Python SDK 1.5.0 load fields.
5. Set `MODEL_KEY` from `lms ls`, `MODEL_ID=minicpm5-dspark`, `CONTEXT_LENGTH=4096`, `DRAFT_N_MAX=2` and `DSPARK_GGUF`, then execute the helper. The tested configuration uses full GPU offload and one parallel prediction. Choose context for the device and workload; 4096 is not the model's maximum context.
6. Require a log entry adding `draft-dspark` and the correct sidecar path. Run `python3 scripts/smoke_tools.py --model minicpm5-dspark --out /path/to/dspark`. Check all seven results and nonzero accepted/generated draft counts. Aggregate counts over identified requests. An initial fitting warning is not a failed load when subsequent loading and generation succeed.
7. For streaming, assemble calls by `index` before parsing JSON. Require the call ID, expected function/arguments, `finish_reason: tool_calls` and `[DONE]`; return the result with the same ID and require the final answer. The metadata flag `trainedForToolUse: false` does not override successful tool-call evidence.
8. After verification, unload this task's model, stop its log stream, and stop a temporary llmster service if it has no unrelated users. Confirm no test llama-server/llmster process remains. GPU jobs need bounded timeouts and exit cleanup; verify terminal job status and GPU release.

For acceleration, compare `DRAFT_N_MAX=2`, `4` and `7` against target-only serving at the same sampling settings and concurrency. Use smaller caps when rejection or verification overhead dominates; try the full block for long low-concurrency generations with long accepted prefixes. Keep the configuration that improves measured latency or throughput. See [DSpark tuning](../../docs/deployment/minicpm5-15b-a2.5b/dspark.md). Tool-call correctness and draft activity do not by themselves measure speedup.

## Common pitfalls and recovery

- **Unknown architecture `minicpm5_moe`:** Check the selected runtime and the custom manifest's executable path, then reload the model.
- **Missing library or symbol:** Keep the complete server build and verify platform/CUDA compatibility and library search order. Do not mix custom engine libraries into the official bridge directory.
- **Runtime absent from the list:** Check the versioned directory name, manifest name and launcher permissions; restart the service after packaging. Keep an existing custom runtime or create a different name instead of overwriting it while running.
- **Out of memory or unexpected CPU inference:** Inspect the loaded context and device placement. Choose a smaller GGUF or adjust context/offload to fit the actual workload.
- **Rollback:** Unload `MiniCPM5-15B-A2.5B`, select the saved official runtime ID and reload the intended model. Stop a temporary llmster instance when the requested work is finished. An old official runtime may still reject this model.

## Scope

The desktop workflow covers local Q4_K_M chat on Apple Silicon. For tool calling or DSpark, use the API checks above. Other quantizations, long context, full tool-use accuracy and speedup require separate validation. LM Studio MLX requires its own model/runtime compatibility check. For direct llama.cpp serving and its native tool parser, use the [llama.cpp skill](../minicpm5-15b-a2p5b-deploy-llama-cpp/SKILL.md).

## Reference

[LM Studio deployment guide](../../docs/deployment/minicpm5-15b-a2.5b/lmstudio.md)
