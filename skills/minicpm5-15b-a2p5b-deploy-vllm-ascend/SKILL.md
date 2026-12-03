---
name: minicpm5-15b-a2p5b-deploy-vllm-ascend
description: Deploy MiniCPM5-15B-A2.5B with vLLM on Huawei Ascend NPU using vLLM-Ascend. Use when the user mentions deploying the MiniCPM5-15B-A2.5B MoE model on vLLM-Ascend, Ascend NPU, Huawei Ascend, CANN, torch_npu, davinci devices, expert parallelism, or wants an OpenAI-compatible MiniCPM5-15B-A2.5B server on Ascend hardware.
---

# Deploy MiniCPM5-15B-A2.5B with vLLM-Ascend

Use this skill for the BF16 `MiniCPM5-15B-A2.5B` checkpoint on Huawei Ascend NPU. MiniCPM5 support lives in vLLM, not in vllm-ascend: add the model files to the vLLM source tree inside an existing vLLM-Ascend image and reinstall vLLM. The vllm-ascend version and the rest of the stack stay unchanged. Serve the model with data parallelism plus expert parallelism.

## Required input

| Variable | Example | Default |
| --- | --- | --- |
| `MODEL_PATH` | `openbmb/MiniCPM5-15B-A2.5B` | required |
| `IMAGE` | `quay.io/ascend/vllm-ascend:v0.32.0rc1-a3` | `quay.io/ascend/vllm-ascend:v0.32.0rc1-a3` |
| `PORT` | `8000` | `8000` |
| `ASCEND_RT_VISIBLE_DEVICES` | `0,1` | `0,1` |
| `DP_SIZE` | `2` | `2` |
| `CTX_LEN` | `32768` | `32768`; the native maximum is `524288` |
| `MEM_FRAC` | `0.88` | `0.88` |

Accept either the Hugging Face id or a local directory containing the model files. On a smaller host, set `ASCEND_RT_VISIBLE_DEVICES` to the visible device IDs and `DP_SIZE` to their count.

## Prerequisites

Use a Linux Ascend environment with CANN, PyTorch and TorchNPU installed. The example uses `vllm==0.32.0` / `vllm-ascend==0.32.0rc1` on CANN 9.2.1, with two Ascend 910C dies (64 GiB HBM each). vllm-ascend releases pair with specific vLLM versions, and its `main` branch verifies a pinned vLLM commit (`.github/vllm-main-verified.commit`), so the image's vLLM may lag the latest vLLM release. Keep the image's vLLM version.

## Install

Start the image:

```bash
IMAGE=${IMAGE:-quay.io/ascend/vllm-ascend:v0.32.0rc1-a3}
docker run -it --net=host --shm-size=1g \
    --device /dev/davinci0 --device /dev/davinci1 \
    --device /dev/davinci_manager \
    --device /dev/devmm_svm --device /dev/hisi_hdc \
    -v /usr/local/Ascend/driver:/usr/local/Ascend/driver \
    -v /usr/local/dcmi:/usr/local/dcmi \
    -v /usr/local/bin/npu-smi:/usr/local/bin/npu-smi \
    "$IMAGE"
```

For local weights, add `-v /path/to/models:/models` before the image argument and set `MODEL_PATH` to the mounted checkpoint directory.

If vLLM-Ascend is already installed, do not rebuild or reinstall vllm-ascend. Add MiniCPM5 to the vLLM source tree at `/vllm-workspace/vllm` and reinstall vLLM only.

### 1. Add the model files

Copy these files from upstream commit `77b42a28490136bfc7743b2f2a09764b60b2e26d` (PR #69127):

- `vllm/models/minicpm5_moe/__init__.py`
- `vllm/models/minicpm5_moe/nvidia/__init__.py`
- `vllm/models/minicpm5_moe/nvidia/attention.py`
- `vllm/models/minicpm5_moe/nvidia/model.py`
- `vllm/transformers_utils/configs/minicpm5_moe.py`

### 2. Register the model

Four edits in the vLLM source tree.

`vllm/model_executor/models/registry.py`, in `_TEXT_GENERATION_MODELS`, after the `MiniCPMForCausalLM` entry:

```python
"MiniCPM5MoEForCausalLM": (
    "vllm.models.minicpm5_moe",
    "MiniCPM5MoEForCausalLM",
),
```

`vllm/transformers_utils/config.py`, in `_CONFIG_REGISTRY`:

```python
minicpm5_moe="MiniCPM5MoEConfig",
```

`vllm/transformers_utils/configs/__init__.py`, in `_CLASS_TO_MODULE` and `__all__`:

```python
"MiniCPM5MoEConfig": "vllm.transformers_utils.configs.minicpm5_moe",
"MiniCPM5MoEConfig",
```

`vllm/config/vllm.py`, in `DEFAULT_BREAKABLE_CUDAGRAPH_ARCHITECTURES`:

```python
"MiniCPM5MoEForCausalLM",
```

### 3. Reinstall vLLM

```bash
cd /vllm-workspace/vllm
VLLM_TARGET_DEVICE=empty VLLM_VERSION_OVERRIDE=0.32.0 \
  python3 -m pip install -e . --no-deps --no-build-isolation
```

`VLLM_VERSION_OVERRIDE` keeps `vllm.__version__` at the image's original version. This matters: vllm-ascend selects code paths with `vllm_version_is("0.32.0")`, and reinstalling without the override changes the version (for example to `0.32.1.dev0`), which flips those paths. If the image installs vLLM in editable mode, the edited source tree is used directly and this reinstall is optional.

### 4. Verify

```bash
python3 -c 'from vllm.model_executor.models.registry import _TEXT_GENERATION_MODELS as m; print("MiniCPM5MoEForCausalLM" in m)'
python3 -c 'import vllm.models.minicpm5_moe; print("model ok")'
```

Starting from scratch? Follow the upstream [vLLM-Ascend installation guide](https://docs.vllm.ai/projects/ascend/en/latest/installation.html) to install a matching vLLM and vllm-ascend pair first. The steps above assume an editable vLLM source tree; if vLLM was installed from a wheel, clone the matching release and reinstall it with `pip install -e`.

## Prepare the environment

Run the CANN and NNAL setup scripts before starting vLLM. Change the paths if those components are installed elsewhere.

```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh
source /usr/local/Ascend/nnal/atb/set_env.sh
export HCCL_BUFFSIZE=1024   # required with --enable-expert-parallel
export ASCEND_RT_VISIBLE_DEVICES=${ASCEND_RT_VISIBLE_DEVICES:-0,1}   # CUDA_VISIBLE_DEVICES has no effect
```

Check the driver and Python packages before loading the model:

```bash
npu-smi info
python3 -c "import torch, torch_npu; print(torch_npu.npu.is_available(), torch_npu.npu.device_count())"
```

If `npu-smi` reports a missing driver library, add the driver `lib64` directories (usually under `/usr/local/Ascend/driver`) to `LD_LIBRARY_PATH`.

## Launch the server

```bash
vllm serve "${MODEL_PATH}" \
    --served-model-name MiniCPM5-15B-A2.5B \
    --dtype bfloat16 \
    --data-parallel-size ${DP_SIZE:-2} \
    --tensor-parallel-size 1 \
    --enable-expert-parallel \
    --max-model-len ${CTX_LEN:-32768} \
    --gpu-memory-utilization ${MEM_FRAC:-0.88} \
    --reasoning-parser qwen3 \
    --port ${PORT:-8000}
```

Prefer DP + EP over tensor parallelism: the model has only 2 KV heads, so TP above 2 replicates KV heads across ranks. Do not pass `--enable-eplb` (not supported). On a single die, set `DP_SIZE=1` and drop `--enable-expert-parallel`.

## Speculative decoding with DSpark

DSpark uses a separate draft model trained for MiniCPM5-15B-A2.5B. Keep `MODEL_PATH` pointed at the BF16 target and use the draft checkpoint ID or its local directory in `--speculative-config`. [MiniCPM5-15B-A2.5B-DSpark](https://huggingface.co/openbmb/MiniCPM5-15B-A2.5B-DSpark)

Add this flag to the serve command above, with a trailing `\` on the port line.

```bash
    --speculative-config '{"method":"dspark","model":"openbmb/MiniCPM5-15B-A2.5B-DSpark","num_speculative_tokens":7}'
```

## Validate chat completions

Use `temperature=1.0` and `top_p=0.95` for generation; `temperature=0` below is a deterministic check:

```bash
curl http://localhost:${PORT:-8000}/v1/chat/completions \
    -H "Content-Type: application/json" \
    -d '{
        "model": "MiniCPM5-15B-A2.5B",
        "messages": [{"role": "user", "content": "计算 17*23 等于多少？直接给出答案。"}],
        "temperature": 0,
        "max_tokens": 300
    }'
```

Expect HTTP 200 and `391` in `choices[0].message.content`. Thinking is on by default; with `--reasoning-parser qwen3` the reasoning goes to `message.reasoning`, so leave enough `max_tokens` for both. Pass `"chat_template_kwargs": {"enable_thinking": false}` for a direct answer.

## Tool calling

MiniCPM5-15B-A2.5B emits XML-style tool calls, handled by the `minicpm5` parser shipped with the image. Serve with the tool-calling flags:

```bash
vllm serve "${MODEL_PATH}" \
    --served-model-name MiniCPM5-15B-A2.5B \
    --dtype bfloat16 \
    --data-parallel-size ${DP_SIZE:-2} \
    --tensor-parallel-size 1 \
    --enable-expert-parallel \
    --max-model-len ${CTX_LEN:-32768} \
    --gpu-memory-utilization ${MEM_FRAC:-0.88} \
    --reasoning-parser qwen3 \
    --enable-auto-tool-choice \
    --tool-call-parser minicpm5 \
    --port ${PORT:-8000}
```

Requests with `tools` imply `tool_choice: "auto"` and fail without `--enable-auto-tool-choice` and `--tool-call-parser minicpm5`. Keep the image's parser: the parser file on upstream `main` targets a newer vLLM and is not compatible with this image's vLLM version. See `docs/deployment/minicpm5-15b-a2.5b/tool_usage.md` for request/response formats.

## Common failures

- `torch_npu` cannot import, or `libatb.so: cannot open shared object file`: source both CANN and NNAL `set_env.sh`, and check that the versions match.
- `HCCL_BUFFSIZE_EP is too SMALL`: export `HCCL_BUFFSIZE=1024` before launching.
- `... trust_remote_code=True` error at startup: the image's vLLM does not contain the MiniCPM5 files; apply the Install steps (model files and registrations) inside the image.
- `--tool-call-parser minicpm5` not registered: the image's parser was replaced with the upstream `main` version; restore the image's own `vllm/tool_parsers/minicpm5xml_tool_parser.py`.
- No devices visible: check `npu-smi info`, `ASCEND_RT_VISIBLE_DEVICES`, and the Docker device mounts.
- HBM allocation failure: lower `--gpu-memory-utilization` if free HBM is below the requested budget. Lower `--max-model-len` if the context exceeds KV-cache capacity.

## Reference

- `docs/deployment/minicpm5-15b-a2.5b/vllm_ascend.md` in the MiniCPM repository
- [vLLM-Ascend installation guide](https://docs.vllm.ai/projects/ascend/en/latest/installation.html)
