---
name: minicpm5-15b-a2p5b-deploy-vllm
description: Run MiniCPM5-15B-A2.5B on NVIDIA GPUs with vLLM. Use for BF16 or GPTQ INT4 serving, DSpark speculative decoding, tool calling, offline batch inference, or an OpenAI-compatible endpoint for agent harnesses such as Claude Code and Codex.
---

# Deploy MiniCPM5-15B-A2.5B with vLLM

## Inputs

| Input | Value |
| --- | --- |
| `MODEL_PATH` | `openbmb/MiniCPM5-15B-A2.5B` for BF16 or `openbmb/MiniCPM5-15B-A2.5B-GPTQ` for INT4. A local checkpoint directory also works. |
| DSpark draft | `openbmb/MiniCPM5-15B-A2.5B-DSpark` or its local checkpoint directory. |
| Client | `http://127.0.0.1:8000/v1` with the served name `MiniCPM5-15B-A2.5B`. |

## Install vLLM

Support is not yet in a PyPI release: [PR #69127](https://github.com/vllm-project/vllm/pull/69127) added the model and [PR #69128](https://github.com/vllm-project/vllm/pull/69128) the `minicpm5` tool parser, both merged into `main` (2026-11-29 and 2026-11-30), while `v0.34.0` predates them. Use a build newer than 2026-11-30.

**Option 1: nightly wheel**

```bash
uv pip install -U vllm --torch-backend=auto --extra-index-url https://wheels.vllm.ai/nightly
```

**Option 2: build from the latest source**

```bash
git clone https://github.com/vllm-project/vllm.git
cd vllm
uv pip install -e . --torch-backend=auto
```

**Option 3: nightly Docker image.** Pass the `vllm serve` arguments after the image name:

```bash
docker run --gpus all --ipc=host -p 8000:8000 \
    -v ~/.cache/huggingface:/root/.cache/huggingface \
    vllm/vllm-openai:nightly \
    --model openbmb/MiniCPM5-15B-A2.5B --served-model-name MiniCPM5-15B-A2.5B
```

## Launch

BF16 and INT4 use the same command; only `MODEL_PATH` changes.

```bash
MODEL_PATH=openbmb/MiniCPM5-15B-A2.5B
vllm serve "$MODEL_PATH" --served-model-name MiniCPM5-15B-A2.5B --port 8000
```

We also release [MiniCPM5-15B-A2.5B-DSpark](https://huggingface.co/openbmb/MiniCPM5-15B-A2.5B-DSpark), a DSpark draft model trained for MiniCPM5-15B-A2.5B. Enable it in vLLM to accelerate decoding while keeping the target model's outputs unchanged. Use the argument `--speculative-config '{"method":"dspark","model":"openbmb/MiniCPM5-15B-A2.5B-DSpark","num_speculative_tokens":7}'`:

```bash
vllm serve "$MODEL_PATH" --served-model-name MiniCPM5-15B-A2.5B --port 8000 \
    --speculative-config '{"method":"dspark","model":"openbmb/MiniCPM5-15B-A2.5B-DSpark","num_speculative_tokens":7}'
```

If the draft model is downloaded locally, replace `openbmb/MiniCPM5-15B-A2.5B-DSpark` in the JSON with the path to its directory.

### Check that the draft participates

Send a generation request long enough to reach decoding, then read the speculative decoding counters on the same server before and after:

```bash
curl -fsS http://127.0.0.1:8000/metrics | grep '^vllm:spec_decode_'
```

An increase in proposed draft tokens shows the draft ran; accepted tokens count the proposals the target used. To judge whether DSpark helps, compare output tokens per second or inter-token latency against target-only serving at the same prompts, sampling settings and concurrency. Draft acceptance alone is not a speedup measurement. See [DSpark tuning](../../docs/deployment/minicpm5-15b-a2.5b/dspark.md).

## Check the service

From a second terminal, confirm that `/v1/models` lists the served name, then send a chat request and read the reply from `choices[0].message`.

```bash
curl -fsS http://127.0.0.1:8000/v1/models
```

```bash
curl -fsS http://127.0.0.1:8000/v1/chat/completions \
    -H 'Content-Type: application/json' \
    -d '{
        "model": "MiniCPM5-15B-A2.5B",
        "messages": [{"role": "user", "content": "Introduce yourself in one sentence."}],
        "temperature": 1.0,
        "top_p": 0.95,
        "max_tokens": 512
    }'
```

## Enable tool calling

Add the tool-calling flags to the launch command:

```bash
vllm serve "$MODEL_PATH" --served-model-name MiniCPM5-15B-A2.5B --port 8000 \
    --enable-auto-tool-choice --tool-call-parser minicpm5 --reasoning-parser qwen3
```

```bash
curl -fsS http://127.0.0.1:8000/v1/chat/completions \
    -H 'Content-Type: application/json' \
    -d '{
        "model": "MiniCPM5-15B-A2.5B",
        "messages": [{"role": "user", "content": "Use get_weather to look up the weather in Beijing."}],
        "tools": [{"type": "function", "function": {
            "name": "get_weather",
            "description": "Get the weather for a city.",
            "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}
        }}],
        "tool_choice": "auto",
        "chat_template_kwargs": {"enable_thinking": false},
        "max_tokens": 256
    }'
```

Read the function name and arguments in `choices[0].message.tool_calls`. For the next turn, append the returned assistant message and a `role: "tool"` message carrying the matching `tool_call_id`. For request formats, multi-turn tool use and agent harness integration (Claude Code, Codex and more), see the [tool usage guide](../../docs/deployment/minicpm5-15b-a2.5b/tool_usage.md).

## Offline batch inference

`LLM.chat` applies the checkpoint's chat template. Run on a GPU that is free of other model servers; for INT4, change `model` to `openbmb/MiniCPM5-15B-A2.5B-GPTQ`.

```python
from vllm import LLM, SamplingParams

if __name__ == "__main__":
    llm = LLM(model="openbmb/MiniCPM5-15B-A2.5B")
    chats = [
        [{"role": "user", "content": "Explain prefix caching in one sentence."}],
        [{"role": "user", "content": "What does a draft model do?"}],
    ]
    replies = llm.chat(
        chats,
        SamplingParams(temperature=1.0, top_p=0.95, max_tokens=1024),
        chat_template_kwargs={"enable_thinking": True},
    )
    for reply in replies:
        print(reply.outputs[0].text)
```

## Common issues

- `model not found`: run `curl -fsS http://127.0.0.1:8000/v1/models` and use the returned `id`.
- vLLM rejects `--tool-call-parser minicpm5` or the model architecture: the environment running `vllm serve` has an older vLLM; reinstall the nightly wheel there.
- Out of GPU memory: lower `--max-model-len`, raise `--tensor-parallel-size`, or switch to the INT4 checkpoint.

## Deployment guide

[MiniCPM5-15B-A2.5B with vLLM](../../docs/deployment/minicpm5-15b-a2.5b/vllm.md)
