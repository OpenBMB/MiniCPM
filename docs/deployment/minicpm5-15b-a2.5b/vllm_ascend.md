# Deploy MiniCPM5-15B-A2.5B with vLLM on Ascend NPU (vllm-ascend)

[vllm-ascend](https://github.com/vllm-project/vllm-ascend) is the official Ascend NPU backend for vLLM. It ships as a **platform plugin**: you install it alongside a matching vLLM release, and vLLM auto-discovers it at import time — the model code, the OpenAI-compatible server and the sampling API are all identical to the CUDA path described in [`vllm.md`](./vllm.md).

MiniCPM5-15B-A2.5B is a sparse MoE model (160 routed experts, top-16 per token). With the MiniCPM5 files added to vLLM (see [Install](#install)), the checkpoint loads without **`--trust-remote-code`**. On Ascend, serve it with data parallelism plus expert parallelism.

## Install

MiniCPM5-15B-A2.5B support lives in vLLM, not in vllm-ascend. If you already have a working vLLM-Ascend image, you do not need to rebuild vllm-ascend or switch images: add the model files to the vLLM source tree inside the image and reinstall vLLM. The vllm-ascend version and the rest of the stack stay unchanged.

The steps below take `quay.io/ascend/vllm-ascend:v0.32.0rc1-a3` as an example. The same procedure applies to other images that ship an editable vLLM source tree; adjust the paths and the version accordingly.

| Component | Example version |
| --- | --- |
| vLLM | 0.32.0 |
| vllm-ascend | 0.32.0rc1 |
| CANN | 9.2.1 |
| torch / torch-npu | 2.10.0+cpu / 2.10.0.post7 |
| Hardware | Two Ascend 910C dies, 64 GiB HBM per die |

Start the image (the example tag is a release candidate; use the image your cluster provides):

```bash
IMAGE=quay.io/ascend/vllm-ascend:v0.32.0rc1-a3
docker run -it --net=host --shm-size=1g \
    --device /dev/davinci0 --device /dev/davinci1 \
    --device /dev/davinci_manager \
    --device /dev/devmm_svm --device /dev/hisi_hdc \
    -v /usr/local/Ascend/driver:/usr/local/Ascend/driver \
    -v /usr/local/dcmi:/usr/local/dcmi \
    -v /usr/local/bin/npu-smi:/usr/local/bin/npu-smi \
    "$IMAGE"
```

If you are starting from scratch (no image), follow the upstream [vLLM-Ascend installation guide](https://docs.vllm.ai/projects/ascend/en/latest/installation.html) to install a matching vLLM and vllm-ascend pair in a CANN environment. The steps below assume an editable vLLM source tree; if vLLM was installed from a wheel, clone the matching release and reinstall it with `pip install -e` first.

### 1. Add the MiniCPM5 model files

Create `vllm/models/minicpm5_moe/` and copy these files from upstream commit `77b42a28490136bfc7743b2f2a09764b60b2e26d` (PR #69127):

- `vllm/models/minicpm5_moe/__init__.py`
- `vllm/models/minicpm5_moe/nvidia/__init__.py`
- `vllm/models/minicpm5_moe/nvidia/attention.py`
- `vllm/models/minicpm5_moe/nvidia/model.py`
- `vllm/transformers_utils/configs/minicpm5_moe.py`

### 2. Register the model

Four small edits in the vLLM source tree.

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

`VLLM_VERSION_OVERRIDE` keeps `vllm.__version__` at the image's original version. This matters: vllm-ascend selects code paths with `vllm_version_is("0.32.0")`, and reinstalling without the override changes the version (for example to `0.32.1.dev0`), which flips those paths.

If the image installs vLLM in editable mode, the edited source tree is used directly and this reinstall is optional.

### 4. Verify

```bash
python3 -c 'from vllm.model_executor.models.registry import _TEXT_GENERATION_MODELS as m; print("MiniCPM5MoEForCausalLM" in m)'
python3 -c 'import vllm.models.minicpm5_moe; print("model ok")'
vllm serve <model-or-path> --served-model-name MiniCPM5-15B-A2.5B
```

A served request reports a `system_fingerprint` matching the image's vLLM version, for example `vllm-0.32.0-...`.

### Notes

- Do not change or reinstall vllm-ascend; it must stay paired with the image's vLLM.
- vllm-ascend releases pair with specific vLLM versions, and its `main` branch is verified against a pinned vLLM commit (`.github/vllm-main-verified.commit`), not vLLM `main` HEAD; both can lag behind the latest vLLM release. Keep the image's vLLM version: do not replace it with a newer release or with `main` unless the matching vllm-ascend version supports it.
- If the model files do not import on your image's vLLM version, the base is too far from the upstream commit. Use a newer image, or wait for a vllm-ascend release that includes MiniCPM5.

## Environment setup

Source the CANN environment before every run. Without it the plugin loads but device init fails. Adjust these paths if CANN or NNAL is installed elsewhere:

```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh
source /usr/local/Ascend/nnal/atb/set_env.sh
export HCCL_BUFFSIZE=1024
export ASCEND_RT_VISIBLE_DEVICES=0,1   # CUDA_VISIBLE_DEVICES has no effect
```

**`HCCL_BUFFSIZE` is required with `--enable-expert-parallel`.** The CANN default (200 MB) is too small for this model's expert dispatch, and engine init fails with `HCCL_BUFFSIZE_EP is too SMALL`. Raise it further if you raise `--max-num-batched-tokens`.

Verify the toolchain before loading a model:

```bash
npu-smi info
python3 -c "import torch, torch_npu; print(torch_npu.npu.is_available(), torch_npu.npu.device_count())"
# True 2
```

> If `npu-smi` fails with `libc_sec.so: cannot open shared object file`, the driver libraries are not on the default loader path. This is common in containers that mount the Ascend driver without exporting its library paths. The driver is usually installed under `/usr/local/Ascend/driver`, with the libraries in `lib64`, `lib64/common` and `lib64/driver`; adjust these paths if your installation differs. Add them before running `npu-smi`:
>
> ```bash
> export LD_LIBRARY_PATH=/usr/local/Ascend/driver/lib64:/usr/local/Ascend/driver/lib64/common:/usr/local/Ascend/driver/lib64/driver:$LD_LIBRARY_PATH
> ```

## OpenAI-compatible server

Two Ascend 910C dies, data parallel + expert parallel:

For local weights in Docker, add `-v /path/to/models:/models` before the image argument and set `MODEL_PATH` to the mounted checkpoint directory.

```bash
MODEL_PATH="${MODEL_PATH:-openbmb/MiniCPM5-15B-A2.5B}"
vllm serve "$MODEL_PATH" \
    --served-model-name MiniCPM5-15B-A2.5B \
    --dtype bfloat16 \
    --data-parallel-size 2 \
    --tensor-parallel-size 1 \
    --enable-expert-parallel \
    --max-model-len 32768 \
    --gpu-memory-utilization 0.88 \
    --reasoning-parser qwen3 \
    --port 8000
```

### Tuning knobs

| Flag | When to change |
| --- | --- |
| `--max-model-len` | native 512K. Start at `32768` and increase as KV-cache capacity allows |
| `--gpu-memory-utilization` | fraction of **HBM**, not host RAM; lower it when sharing a card |
| `--data-parallel-size` | must equal the number of devices in `ASCEND_RT_VISIBLE_DEVICES` with TP=1 |
| `--enable-expert-parallel` | shards the experts across ranks; requires `HCCL_BUFFSIZE` |
| `--enforce-eager` | skips ACL graph capture — use to isolate a graph-mode bug, at a real latency cost |

### Ascend-specific notes

- **Prefer DP + EP over TP.** The model has only 2 KV heads, so any `--tensor-parallel-size` above 2 replicates KV heads across ranks.
- **`--enable-eplb` is not supported.** Expert parallelism itself works — just omit EPLB.
- **Quantization**: use the BF16 checkpoint for this example. Ascend quantization goes through [msModelSlim](https://gitee.com/ascend/msit).

For one die, expose only that device, set `--data-parallel-size 1` and omit `--enable-expert-parallel`.

## Speculative decoding with DSpark

DSpark uses a separate draft model trained for MiniCPM5-15B-A2.5B. Keep `MODEL_PATH` pointed at the BF16 target and use the draft checkpoint ID or its local directory in `--speculative-config`. [MiniCPM5-15B-A2.5B-DSpark](https://huggingface.co/openbmb/MiniCPM5-15B-A2.5B-DSpark)

Add this flag to the serve command above, with a trailing `\` on the port line.

```bash
    --speculative-config '{"method":"dspark","model":"openbmb/MiniCPM5-15B-A2.5B-DSpark","num_speculative_tokens":7}'
```

## Chat completions

```bash
curl http://localhost:8000/v1/chat/completions \
    -H "Content-Type: application/json" \
    -d '{
        "model": "MiniCPM5-15B-A2.5B",
        "messages": [{"role": "user", "content": "用一句话解释什么是张量并行。"}],
        "temperature": 1.0,
        "top_p": 0.95,
        "max_tokens": 1024,
        "chat_template_kwargs": {"enable_thinking": true}
    }'
```

> **Thinking is on by default.** With `--reasoning-parser qwen3`, the reasoning text is returned in `message.reasoning` and the answer in `message.content`. Budget `max_tokens` for both. Pass `"chat_template_kwargs": {"enable_thinking": false}` to get a direct answer.

## Sample run

```bash
$ curl -sS http://localhost:8000/v1/chat/completions \
    -H "Content-Type: application/json" \
    -d '{"model":"MiniCPM5-15B-A2.5B","messages":[{"role":"user","content":"计算 17*23 等于多少？直接给出答案。"}],
         "temperature":0,"max_tokens":300}'
{
  "choices": [{
    "message": {"role": "assistant", "content": "\n\n391", "reasoning": "..."},
    "finish_reason": "stop"
  }]
}
```

Streaming (`"stream": true`) and `GET /v1/models` are available through the standard vLLM OpenAI-compatible server.

## Offline / batched inference

```python
from vllm import LLM, SamplingParams

if __name__ == "__main__":
    llm = LLM(
        model="/path/to/MiniCPM5-15B-A2.5B",
        dtype="bfloat16",
        tensor_parallel_size=2,
        max_model_len=32768,
        gpu_memory_utilization=0.88,
    )

    out = llm.chat(
        [[{"role": "user", "content": "用一句话解释 MoE。"}]],
        SamplingParams(temperature=1.0, top_p=0.95, max_tokens=512),
        chat_template_kwargs={"enable_thinking": True},
    )
    print(out[0].outputs[0].text)
```

Stop the server to free both dies. Run it with the environment from [Environment setup](#environment-setup) sourced:

```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh
source /usr/local/Ascend/nnal/atb/set_env.sh
export ASCEND_RT_VISIBLE_DEVICES=0,1
OMP_NUM_THREADS=1 VLLM_WORKER_MULTIPROC_METHOD=spawn python3 offline_infer.py
```

## Tool calling

MiniCPM5-15B-A2.5B emits **XML-style** tool calls, handled by vLLM's built-in `minicpm5` parser:

```
<function name="get_weather"><param name="city">Beijing</param></function>
```

Serve with the tool-calling flags added:

```bash
MODEL_PATH="${MODEL_PATH:-openbmb/MiniCPM5-15B-A2.5B}"
vllm serve "$MODEL_PATH" \
    --served-model-name MiniCPM5-15B-A2.5B \
    --dtype bfloat16 \
    --data-parallel-size 2 \
    --tensor-parallel-size 1 \
    --enable-expert-parallel \
    --max-model-len 32768 \
    --gpu-memory-utilization 0.88 \
    --reasoning-parser qwen3 \
    --enable-auto-tool-choice \
    --tool-call-parser minicpm5 \
    --port 8000
```

Passing `tools` in a request implies `tool_choice: "auto"`, which **requires both flags**. The image already ships the `minicpm5` parser; keep it, because the parser file on upstream `main` targets a newer vLLM and is not compatible with the vLLM version in this image. For request/response formats and multi-turn examples, see [`tool_usage.md`](./tool_usage.md).

## References

- [vllm-ascend](https://github.com/vllm-project/vllm-ascend) · [docs](https://vllm-ascend.readthedocs.io/)
- [MiniCPM5-15B-A2.5B vLLM (CUDA) deployment guide](./vllm.md)
- [MiniCPM5-15B-A2.5B tool usage & agentic integration](./tool_usage.md)
- [Ascend CANN](https://www.hiascend.com/software/cann)
