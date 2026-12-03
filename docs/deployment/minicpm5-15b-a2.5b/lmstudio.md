# Deploy MiniCPM5-15B-A2.5B with LM Studio

[LM Studio](https://lmstudio.ai/) manages local models and provides an OpenAI-compatible API for applications. Use the released MiniCPM5-15B-A2.5B GGUF with a llama.cpp runtime that supports `minicpm5_moe`. For a machine without a desktop, [llmster](https://lmstudio.ai/docs/developer/core/headless) provides the same model service through the `lms` CLI.

MiniCPM5 MoE support starts with upstream llama.cpp [b12847](https://github.com/ggml-org/llama.cpp/releases/tag/b12847). For desktop chat, follow [Use the desktop app](#use-the-desktop-app). To serve the model with `llmster`, start at [step 1](#1-install-lm-studios-headless-service).

The separate backend connects a compatible `llama-server` build to LM Studio. LM Studio owns model loading and starts the server process:

```text
Application -> LM Studio API (:1234) -> custom backend -> llama-server -> GGUF
```

## Requirements and runtime

| Component | Configuration |
| --- | --- |
| Model format | MiniCPM5-15B-A2.5B GGUF; no Transformers installation or conversion is needed. |
| Headless service | llmster `0.1.2+1` with the official llama.cpp `2.83.0` bridge for the target platform. |
| Model engine | Upstream llama.cpp [b12856](https://github.com/ggml-org/llama.cpp/releases/tag/b12856), including `llama-server` and its runtime libraries. |
| Platform | Apple Silicon with Metal; Linux x86-64 with CUDA 12. |

The official `2.83.0` runtime's bundled engine predates `minicpm5_moe` support. Updating standalone llama.cpp does not update LM Studio's engine. The separate backend below keeps the official bridge and launches the compatible engine from its own directory. This uses manual `backend-manifest.json` configuration, not a public backend-provider SDK. After official support becomes available, new installations can skip steps 2–3 and use the official runtime as described in step 6.

## Released GGUF artifacts

Choose a file from [openbmb/MiniCPM5-15B-A2.5B-GGUF](https://huggingface.co/openbmb/MiniCPM5-15B-A2.5B-GGUF):

| File | Size | Use case |
| --- | ---: | --- |
| `MiniCPM5-15B-A2.5B-BF16.gguf` | 27.97 GiB | Original weight precision when memory permits. |
| `MiniCPM5-15B-A2.5B-Q8_0.gguf` | 14.87 GiB | Reduced memory use with 8-bit quantization. |
| `MiniCPM5-15B-A2.5B-Q4_K_M.gguf` | 8.49 GiB | Smaller memory budget, including devices unable to hold the original weights. |

Quantization can reduce accuracy. Prefer BF16 when it fits and quality is the priority; use Q8_0 or Q4_K_M when memory is limited or lower weight bandwidth may improve decoding speed. Speed depends on the device and CPU/GPU placement. File sizes exclude the KV cache and compute buffers.

## Use the desktop app

### Load a GGUF on the desktop

1. Open **Settings → Runtime** in the [desktop app](https://lmstudio.ai/download) (`Cmd+Shift+R` on macOS). If the installed llama.cpp engine supports `minicpm5_moe`, continue to step 2. For an older engine, install the matching official runtime, quit the app, then [prepare llama-server](#2-prepare-your-llama-server-build) and [package the separate backend](#3-create-a-separate-backend). Reopen the app.
2. Import the GGUF or reuse an indexed file. With the default models directory, place the file in `~/.lmstudio/models/openbmb/MiniCPM5-15B-A2.5B-GGUF/`. In **Library → My Models**, select the model. The **Info** tab shows the filename, quantization and architecture (`minicpm5_moe`). [Model import](../lmstudio.md#importing-the-model)
3. In LM Studio 0.4.29 (build 2), select the compatible engine under **Load → Engine Override** for this model. The packaging example names it **MiniCPM5 custom llama.cpp**. Leave **Engine Override** at **None** if the compatible engine is already the GGUF default under **Settings → Runtime → Runtime Selections**.
4. Click **Load Model** and confirm. In **Chat**, open **Pick a model** (`Cmd+L` on macOS), select the local instance under **Currently Loaded**, and send a message.

### Chat with a model on a server

**If the server runs LM Studio or `llmster`**, use **LM Link**. On a headless host with the compatible runtime selected, run `lms login` and `lms link enable`. In the desktop sidebar, open **LM Link** and join the same link. In the Chat model picker, select MiniCPM5-15B-A2.5B under the server's device name and send a message. The GGUF stays on that host. [LM Link setup](https://lmstudio.ai/docs/lmlink/basics/add-device)

**If a standalone `llama-server` already serves the model**, use the desktop app as a client of its OpenAI-compatible API. The running server keeps its model and inference settings.

1. Open the community [LAN Inference Endpoint plugin](https://lmstudio.ai/cyberjack/lan-inference-endpoint) and choose **Run in LM Studio**.
2. In the plugin's global settings, set **Base URL** to the server's address including `/v1`, for example `http://<server-ip>:8080/v1`. Set **API Key** if the server requires one, or keep the plugin's placeholder.
3. In the Chat model picker, select the plugin's generator. In its **Model** field enter the exact model ID returned by the server's `GET /v1/models` (`data[].id`). Send a message and check that the server receives `POST /v1/chat/completions`. [Generator selection](https://lmstudio.ai/docs/typescript/plugins/generator) · [Plugin settings](https://lmstudio.ai/cyberjack/lan-inference-endpoint/files/README.md)

## TL;DR — load an imported model

After installing and selecting a compatible runtime in steps 1–3 and importing a GGUF in step 4:

```bash
LMS="$HOME/.lmstudio/bin/lms"
"$LMS" ls
"$LMS" load minicpm5-15b-a2.5b --identifier MiniCPM5-15B-A2.5B
"$LMS" ps
"$LMS" server start --port 1234
```

Use the exact model key or file path shown by `lms ls` if several quantizations are installed. The examples leave context length, parallelism and GPU offload at LM Studio's defaults. The explicit port keeps the API endpoint below consistent even if a different port was saved previously.

## 1. Install LM Studio's headless service

[llmster](https://lmstudio.ai/docs/developer/core/headless) is the LM Studio core without a desktop requirement. On a local machine or Linux GPU server:

```bash
curl -fsSL https://lmstudio.ai/install.sh -o install-llmster.sh
bash install-llmster.sh
LMS="$HOME/.lmstudio/bin/lms"
"$LMS" daemon up
"$LMS" runtime ls
```

If the matching official llama.cpp runtime is absent, use `"$LMS" runtime get llama.cpp` and select Metal on Apple Silicon or CUDA 12 on NVIDIA. Let installation finish before continuing.

## 2. Prepare your llama-server build

Use llama.cpp `b12847` or newer, which includes MiniCPM5 MoE support. The build and download examples below use `b12856`. If you already have a compatible build, set `SERVER_DIR` to the directory containing `llama-server` **and all its runtime libraries**, and skip compilation.

```bash
git clone --branch b12856 --depth 1 https://github.com/ggml-org/llama.cpp.git
cd llama.cpp

# NVIDIA CUDA: use a CUDA toolkit compatible with your driver.
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=ON
cmake --build build --config Release --target llama-server -j
SERVER_DIR="$PWD/build/bin"
```

On Apple Silicon, use the same commands without `-DGGML_CUDA=ON`; the default build enables Metal. You only need the `llama-server` target to load an existing GGUF. Do not install Transformers or build the quantizer for this workflow.

Alternatively, extract the official [b12856 release](https://github.com/ggml-org/llama.cpp/releases/tag/b12856) for your platform: `llama-b12856-bin-macos-arm64.tar.gz` or `llama-b12856-bin-ubuntu-cuda-12.8-x64.tar.gz`. Set `SERVER_DIR` to the extracted `llama-b12856` directory. Preserve the complete directory, including shared libraries and Metal resources. The binary must match the operating system and CPU architecture of the LM Studio installation.

```bash
"$SERVER_DIR/llama-server" --version
"$SERVER_DIR/llama-server" --list-devices
```

For the Linux CUDA release, install its matching CUDA 12 runtime libraries if the loader reports missing `libcudart.so.12`, `libcublas.so.12` or `libcublasLt.so.12`. The official LM Studio CUDA 12 backend normally provides these under `extensions/backends/vendor/linux-llama-cuda12-vendor-v1`; the launcher below uses that directory. Keep the system NVIDIA driver available. For another CUDA version, choose a matching official base backend and update the vendor path in the launcher; verify that combination separately.

## 3. Create a separate backend

Finish active requests and note the selected runtime so you can restore it later. For headless deployment, stop the service with `"$LMS" daemon down`. For desktop deployment, quit the app while creating the backend.

Choose the **installed official backend directory**, including its version. These paths are examples for bridge version `2.83.0`; use the path actually present on your machine.

```bash
# Apple Silicon / Metal:
BASE_RUNTIME="$HOME/.lmstudio/extensions/backends/llama.cpp-mac-arm64-apple-metal-advsimd-2.83.0"

# Linux x86-64 / CUDA 12: use this instead.
# BASE_RUNTIME="$HOME/.lmstudio/extensions/backends/llama.cpp-linux-x86_64-nvidia-cuda12-avx2-2.83.0"
```

Create a sibling backend with a distinct name. This copies the official bridge without replacing its libraries, then places your full server build in its own subdirectory. Run the block in the same shell where `BASE_RUNTIME` and `SERVER_DIR` are set. Python 3 is used only for packaging, not model execution.

```bash
DEV_RUNTIME="$(python3 - "$BASE_RUNTIME" "$SERVER_DIR" <<'PY'
import json
import os
from pathlib import Path
import shutil
import sys

base = Path(sys.argv[1]).expanduser().resolve()
server = Path(sys.argv[2]).expanduser().resolve()
manifest = json.loads((base / "backend-manifest.json").read_text())
if manifest.get("engine_protocol_server", {}).get("runtime_kind") != "llama-server":
    raise SystemExit("Choose an official backend using the llama-server protocol")
if not (server / "llama-server").is_file() or not os.access(server / "llama-server", os.X_OK):
    raise SystemExit("SERVER_DIR must contain an executable llama-server")
version = manifest["version"]
suffix = "-" + version
if not base.name.startswith("llama.cpp-") or not base.name.endswith(suffix):
    raise SystemExit("BASE_RUNTIME must be the versioned official backend directory")
name = base.name[:-len(suffix)].replace("llama.cpp", "llama.cpp-minicpm5-dev", 1)
dest = base.with_name(name + suffix)
if dest.exists():
    raise SystemExit(f"Backend already exists: {dest}; select it or choose a new name")

shutil.copytree(base, dest, symlinks=True)
shutil.copytree(server, dest / "upstream")
manifest["name"] = name
manifest["engine_protocol_server"] = {
    "runtime_kind": "llama-server",
    "executable_relative_path": "launch-upstream.sh",
}
(dest / "backend-manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
launcher = dest / "launch-upstream.sh"
launcher.write_text('''#!/bin/sh
set -eu
BACKEND_DIR="$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)"
if [ "$(uname -s)" = Linux ]; then
    export LD_LIBRARY_PATH="$BACKEND_DIR/upstream:$BACKEND_DIR/../vendor/linux-llama-cuda12-vendor-v1${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
fi
exec "$BACKEND_DIR/upstream/llama-server" "$@"
''')
launcher.chmod(0o755)
# display-data.json is a list of [locale, metadata] pairs in these runtime packs.
# Give the copied backend its own label without inheriting upstream release claims.
display = dest / "display-data.json"
if display.is_file():
    data = json.loads(display.read_text())
    if isinstance(data, list):
        for entry in data:
            if isinstance(entry, list) and len(entry) == 2 and isinstance(entry[1], dict):
                entry[1]["displayName"] = "MiniCPM5 custom llama.cpp"
                entry[1]["description"] = "Local llama-server build; official bridge retained"
                entry[1]["releaseNotes"] = []
        display.write_text(json.dumps(data, indent=2) + "\n")
print(name + "@" + version)
PY
)"
```

The launcher forwards LM Studio's arguments unchanged. Do not hardcode a port, model path or API key in it, and do not start a separate model-serving process manually. LM Studio manages that process. Keep the original `target_libraries`, platform and GPU fields; changing the bridge version field does not upgrade the actual engine.

Desktop users can now reopen the app and return to [Load a GGUF on the desktop](#load-a-gguf-on-the-desktop). For headless deployment, restart the service and select the new runtime:

```bash
"$LMS" daemon up
"$LMS" runtime ls
"$LMS" runtime select "$DEV_RUNTIME"
"$LMS" runtime ls
```

Wait until the custom name appears before selecting it. If registration failed, inspect the packaging error instead of selecting an empty `DEV_RUNTIME`. Runtime selection applies to subsequent model loads; unload an already loaded model and load it again. Use `lms runtime select`, not a nonexistent `runtime register` command. Recheck this recipe after changing the official bridge or the server revision because their protocol may change.

## 4. Import and load the GGUF

Use a local GGUF if you already have one. Otherwise download a file from [openbmb/MiniCPM5-15B-A2.5B-GGUF](https://huggingface.co/openbmb/MiniCPM5-15B-A2.5B-GGUF):

```bash
hf download openbmb/MiniCPM5-15B-A2.5B-GGUF MiniCPM5-15B-A2.5B-Q4_K_M.gguf --local-dir ./models
GGUF_PATH="$PWD/models/MiniCPM5-15B-A2.5B-Q4_K_M.gguf"
"$LMS" import "$GGUF_PATH" --symbolic-link \
    --user-repo openbmb/MiniCPM5-15B-A2.5B-GGUF -y
"$LMS" ls
"$LMS" load minicpm5-15b-a2.5b --identifier MiniCPM5-15B-A2.5B
"$LMS" ps
"$LMS" server start --port 1234
```

The symbolic link keeps the original file in place; keep that file accessible to the service. If `lms ls` reports a different model key, pass that exact key to `lms load`. For multiple quantizations, select the intended file at the prompt or use its full indexed path. [GPU offload is selected automatically](https://lmstudio.ai/docs/cli/local-models/load) unless you override it. Use `--gpu off` only when CPU-only operation is intended. Context settings remain configurable in LM Studio; leaving the flag out does not promise that every device can fit the model's maximum context.

## 5. Call the LM Studio API

Send requests to LM Studio's port **1234**, not the internal llama-server port. The request's model ID is the identifier assigned by `lms load`.

```bash
curl -fsS http://127.0.0.1:1234/v1/models
curl -fsS http://127.0.0.1:1234/v1/chat/completions \
    -H 'Content-Type: application/json' \
    -d '{
        "model": "MiniCPM5-15B-A2.5B",
        "messages": [{"role": "user", "content": "Who are you? Please briefly introduce yourself."}],
        "temperature": 1.0,
        "top_p": 0.95,
        "max_tokens": 512
    }'
```

Read the final answer from `choices[0].message.content`. Reasoning may be returned separately in `message.reasoning_content`. `finish_reason: length` means the request's output budget was exhausted; increase `max_tokens` if the answer needs more room. This request budget does not set the server's context length.

For streaming, add `stream: true` and use `curl -N`:

```bash
curl -N -fsS http://127.0.0.1:1234/v1/chat/completions \
    -H 'Content-Type: application/json' \
    -d '{"model":"MiniCPM5-15B-A2.5B","messages":[{"role":"user","content":"Who are you? Please briefly introduce yourself."}],"temperature":1.0,"top_p":0.95,"max_tokens":512,"stream":true}'
```

Read the content deltas and the terminating `data: [DONE]` event. LM Studio supplies the chat template to its engine; do not manually wrap messages in model-specific prompt tokens. For structured tool calls and tool-result messages, continue with step 7. Step 8 adds the matching DSpark sidecar through the JavaScript SDK.

## 6. Use the official runtime after model support is available

Once LM Studio releases an official runtime with MiniCPM5 MoE support, update and select it in **LM Runtimes**, or use the CLI below. Finish active requests before unloading the model. In the interactive runtime prompts, choose the official runtime for your platform that includes this model's support.

```bash
"$LMS" unload MiniCPM5-15B-A2.5B
"$LMS" runtime get
"$LMS" runtime select
"$LMS" load minicpm5-15b-a2.5b --identifier MiniCPM5-15B-A2.5B
"$LMS" ps
"$LMS" server start --port 1234
```

The imported GGUF can be reused. New installations can skip custom backend packaging and follow steps 4–5 with the supported official runtime. This is the same import, load and serve workflow as [MiniCPM5-1B/2B](../lmstudio.md); use this model's GGUF and identifier. In the desktop app, import and load the GGUF to chat, or enable the local API server. Confirm generation through the LM Studio API after switching runtimes.

## 7. Use tool calling

Send OpenAI-compatible `tools` and `tool_choice` to the same LM Studio endpoint. The model returns the function name and JSON arguments; your application executes the function and sends its result back with the returned `tool_call_id`. LM Studio does not execute arbitrary functions merely because they appear in `tools`.

```bash
curl -fsS http://127.0.0.1:1234/v1/chat/completions \
    -H 'Content-Type: application/json' \
    -d '{
      "model": "MiniCPM5-15B-A2.5B",
      "messages": [{"role":"user","content":"Use add with a=17 and b=25."}],
      "tools": [{
        "type":"function",
        "function":{
          "name":"add",
          "description":"Add two integers.",
          "parameters":{
            "type":"object",
            "properties":{"a":{"type":"integer"},"b":{"type":"integer"}},
            "required":["a","b"],"additionalProperties":false
          }
        }
      }],
      "tool_choice":"required","temperature":0,"max_tokens":512
    }'
```

Require `finish_reason: "tool_calls"` and a structured `message.tool_calls` entry with a call ID, function `add` and JSON arguments `{"a":17,"b":25}`. Validate the function and arguments, calculate the result, and send the original messages followed by the returned assistant message and `{"role":"tool","tool_call_id":"<returned ID>","content":"42"}`. Add a user instruction to return only the tool result and set `tool_choice: "none"` for the final answer. Preserve the returned assistant message, including reasoning fields if present.

Use `tool_choice: "auto"` when the model should decide whether to call a tool. For `stream: true`, collect `choices[].delta.tool_calls` by `index`, concatenate function-name and argument fragments, and parse arguments only after the call is complete. Check `finish_reason: "tool_calls"` and the final `[DONE]`, then return the assembled assistant message and the corresponding tool result. Do not parse tool text out of `content` as a substitute for structured `tool_calls`.

## 8. Enable DSpark with tool calling

Keep the custom backend from step 3 selected. DSpark uses a matching sidecar GGUF in addition to the target model. Download [MiniCPM5-15B-A2.5B-DSpark-GGUF](https://huggingface.co/openbmb/MiniCPM5-15B-A2.5B-DSpark-GGUF) on the machine running LM Studio:

```bash
hf download openbmb/MiniCPM5-15B-A2.5B-DSpark-GGUF \
    MiniCPM5-15B-A2.5B-DSpark.gguf --local-dir ./models
export DSPARK_GGUF="$PWD/models/MiniCPM5-15B-A2.5B-DSpark.gguf"
```

Budget memory for the draft in addition to the target weights and both models' runtime buffers.

The `lms load` CLI version used in this recipe has no dedicated DSpark switch. Use JavaScript SDK `@lmstudio/sdk@2.1.0` because its `llamaCppArgumentsOverride` load option lets LM Studio append DSpark arguments when it starts llama-server. The [loading helper](../../../skills/minicpm5-15b-a2p5b-deploy-lmstudio/scripts/load_dspark.mjs) passes `--spec-type draft-dspark`, `--spec-draft-model`, `--spec-draft-n-max 2`, `--spec-draft-p-min 0` and `--spec-draft-ngl 99` to the custom server. It retains LM Studio's other configuration and process management. Do not enable `speculativeDraftSimple` for this sidecar.

Once model loading completes, the JavaScript script can exit. As long as the model remains loaded and the LM Studio service is running, subsequent requests can come from Python, curl or any other compatible API client. DSpark runs inside llama-server: its implementation comes from llama.cpp, while JavaScript is only the load-configuration entry point used here. The client sending generation requests does not need to use JavaScript.

To watch the draft load, open a second terminal before starting the model and run `lms log stream --source runtime`.

With Node.js and npm installed, run from this repository's root:

```bash
mkdir -p ./lmstudio-client
cp skills/minicpm5-15b-a2p5b-deploy-lmstudio/scripts/load_dspark.mjs \
    ./lmstudio-client/load_dspark.mjs
npm install --prefix ./lmstudio-client --no-save --package-lock=false @lmstudio/sdk@2.1.0
"$LMS" unload MiniCPM5-15B-A2.5B
"$LMS" server start --port 1234
export MODEL_KEY=minicpm5-15b-a2.5b
export MODEL_ID=minicpm5-dspark
export CONTEXT_LENGTH=4096
export DRAFT_N_MAX=2
node ./lmstudio-client/load_dspark.mjs
"$LMS" ps
```

The helper accepts `DSPARK_GGUF` as an absolute path accessible to the service. Use the exact `MODEL_KEY` from `lms ls`. The reference load uses full GPU offload, one prediction at a time and a 4096-token context. Choose a context that fits your workload; 4096 is not the model's maximum context. The drafter's block size is 7; the helper starts at 2 proposals per step; tune this cap for your workload using the guidance below. Python SDK 1.5.0 does not expose this load override and cannot substitute for this JavaScript loading step.

Send a [chat request](#5-call-the-lm-studio-api) or a [tool call](#7-use-tool-calling) with the model ID `minicpm5-dspark`. The runtime log shows `draft-dspark` when the draft is loaded. After generation, `draft acceptance` shows how many proposed tokens the target accepted.

### Choose a draft-token cap

`DRAFT_N_MAX` controls the maximum proposed tokens per step, not the number the target must accept. Try `2` when acceptance is low or replies are short, then compare `4` and `7` for longer generations with low concurrency and long accepted prefixes. Quantized targets can have different acceptance from BF16. Under high concurrency or memory pressure, target-only serving may be faster. See [DSpark tuning](dspark.md) for the comparison procedure.

The helper passes `--spec-draft-p-min 0` to disable confidence-based early truncation; target verification remains active. This setting is separate from `min_p`, which filters the target's output probabilities. Keep target sampling unchanged when measuring the effect of the draft cap. Tool calling and DSpark can be used together through the custom backend's LM Studio API; use the same structured tool-call and result-return flow from step 7.

## Troubleshooting and rollback

To undo a custom-backend setup, unload the model and use `lms runtime select` to select the previously saved runtime. An older runtime without MiniCPM5 MoE support can serve its supported models but cannot load this one. To release model memory, unload the instance with `lms unload <model-id>`. If you also want to stop the headless service, finish active requests and run `lms daemon down`.

- **Unknown architecture `minicpm5_moe`:** Inspect `runtime ls`, the custom manifest and `upstream/llama-server --version`. Ensure the model was reloaded after selecting the custom backend.
- **Shared library or symbol error:** Use the complete build directory, the correct platform binary and matching CUDA libraries. Keep custom llama.cpp libraries under `upstream/`, separate from the official bridge. On Linux, check `ldd` using the launcher's `LD_LIBRARY_PATH`.
- **Backend missing from the list:** Check the versioned directory name, manifest `name`, executable path and permissions. Restart the daemon after packaging and wait for discovery.
- **No GPU offload / out of memory:** Check `--list-devices`, the loading log and GPU utilization. Reduce context or layer offload if needed; model file size alone is not a memory budget.
- **A custom runtime already exists:** Reuse it or make a new name for the next build. Do not overwrite a backend while its process is running.

[LM Studio changelog](https://lmstudio.ai/changelog/lmstudio) · [JavaScript SDK](https://github.com/lmstudio-ai/lmstudio-js) · [LM Studio runtime management](https://lmstudio.ai/docs/cli/runtime/runtime) · [llama.cpp deployment](./llama_cpp.md) · [Agent skill](../../../skills/minicpm5-15b-a2p5b-deploy-lmstudio/SKILL.md)
