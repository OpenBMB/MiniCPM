# Deploy MiniCPM5-15B-A2.5B with vLLM

MiniCPM5-15B-A2.5B can be served with [vLLM](https://github.com/vllm-project/vllm) v0.35.0 or later. Both required upstream PRs are in that release: [PR #69127](https://github.com/vllm-project/vllm/pull/69127) for model support (merged 2026-11-29) and [PR #69128](https://github.com/vllm-project/vllm/pull/69128) for the `minicpm5` tool parser (merged 2026-11-30). v0.35.0 was released 2026-12-08; earlier releases predate both.

## Install vLLM

**Option 1: stable wheel**

```bash
uv pip install -U "vllm>=0.35.0" --torch-backend=auto
```

**Option 2: Docker**

```bash
docker run --gpus all --ipc=host -p 8000:8000 \
    -v ~/.cache/huggingface:/root/.cache/huggingface \
    vllm/vllm-openai:latest \
    --model openbmb/MiniCPM5-15B-A2.5B --served-model-name MiniCPM5-15B-A2.5B
```

## Start the server

Choose `openbmb/MiniCPM5-15B-A2.5B` for BF16 or `openbmb/MiniCPM5-15B-A2.5B-GPTQ` for INT4. For local weights, point `MODEL_PATH` to the checkpoint directory.

```bash
MODEL_PATH=openbmb/MiniCPM5-15B-A2.5B
vllm serve "$MODEL_PATH" --served-model-name MiniCPM5-15B-A2.5B --port 8000
```

## Speculative decoding with DSpark

We also release [MiniCPM5-15B-A2.5B-DSpark](https://huggingface.co/openbmb/MiniCPM5-15B-A2.5B-DSpark), a DSpark draft model trained for MiniCPM5-15B-A2.5B. Enable it in vLLM to accelerate decoding while keeping the target model's outputs unchanged. Use the argument `--speculative-config '{"method":"dspark","model":"openbmb/MiniCPM5-15B-A2.5B-DSpark","num_speculative_tokens":7}'`:

```bash
vllm serve "$MODEL_PATH" --served-model-name MiniCPM5-15B-A2.5B --port 8000 \
    --speculative-config '{"method":"dspark","model":"openbmb/MiniCPM5-15B-A2.5B-DSpark","num_speculative_tokens":7}'
```

For draft-length trade-offs and workload selection, see [DSpark tuning](dspark.md). Measure latency or throughput at your intended concurrency; draft acceptance alone is not a speedup measurement.

### Check that the draft participates

Send a generation request long enough to reach decoding. Read the speculative decoding counters before and after the request on the same server.

```bash
curl -fsS http://127.0.0.1:8000/metrics | grep '^vllm:spec_decode_'
```

An increase in proposed draft tokens shows that the draft ran. Accepted draft tokens count the proposals the target used. To decide whether DSpark helps your service, compare output tokens per second or inter-token latency with the same prompts, sampling settings and concurrency on target-only and DSpark runs.

## Send a chat request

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

To enable tool calling, add `--enable-auto-tool-choice --tool-call-parser minicpm5 --reasoning-parser qwen3` to the launch command. For request formats, multi-turn tool use and agent harness integration (Claude Code, Codex and more), see the [tool usage guide](tool_usage.md).

## Run a batch of conversations in Python

For local batch inference, `LLM.chat` applies the checkpoint's chat template. Pass one message list per conversation. Run the script on a GPU that is free of other model servers. To use INT4, change `model` to `openbmb/MiniCPM5-15B-A2.5B-GPTQ`.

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

- For a `model not found` response, run `curl -fsS http://127.0.0.1:8000/v1/models` and use the returned `id`. The example sets a stable API name even when the weights come from a local INT4 directory.
- If vLLM rejects `--tool-call-parser minicpm5`, the environment that runs `vllm serve` has an older vLLM; upgrade it to v0.35.0 or later there.
- For a second turn after a Chat Completions tool call, append the returned assistant message and a tool message carrying the matching `tool_call_id`.

[Agent skill for vLLM deployment](../../../skills/minicpm5-15b-a2p5b-deploy-vllm/SKILL.md)
