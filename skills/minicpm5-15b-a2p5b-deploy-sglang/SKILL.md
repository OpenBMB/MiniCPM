---
name: minicpm5-15b-a2p5b-deploy-sglang
description: Serve MiniCPM5-15B-A2.5B with SGLang on NVIDIA GPUs. Use for BF16 or GPTQ INT4 serving, DSpark speculative decoding, tool calling, offline batch inference, or an OpenAI-compatible endpoint for agent harnesses such as Claude Code and Codex.
---

# Deploy MiniCPM5-15B-A2.5B with SGLang

## Inputs

| Input | Value |
| --- | --- |
| `MODEL_PATH` | `openbmb/MiniCPM5-15B-A2.5B` for BF16 or `openbmb/MiniCPM5-15B-A2.5B-GPTQ` for INT4. A local checkpoint directory also works. |
| DSpark draft | `openbmb/MiniCPM5-15B-A2.5B-DSpark` or its local checkpoint directory. |
| Client | `http://127.0.0.1:8000/v1` with the served name `MiniCPM5-15B-A2.5B`. |

## Install SGLang

Support is not yet in a PyPI release. Use one of the following.

**Option 1: build from the latest source**

```bash
git clone https://github.com/sgl-project/sglang.git
cd sglang
pip install -e "python[all]"
```

**Option 2: dev Docker image.** Pass the launch command after the image name and bind to `0.0.0.0` so the host can reach the server:

```bash
docker run --gpus all --ipc=host --shm-size 32g -p 8000:8000 \
    -v ~/.cache/huggingface:/root/.cache/huggingface \
    lmsysorg/sglang:dev \
    python -m sglang.launch_server --model-path openbmb/MiniCPM5-15B-A2.5B \
    --served-model-name MiniCPM5-15B-A2.5B --host 0.0.0.0 --port 8000
```

## Launch

BF16 and INT4 use the same command; only `MODEL_PATH` changes. SGLang reads the weight format from the checkpoint configuration. If the GPU runs out of memory, increase `--tp-size` or reduce `--context-length`.

```bash
MODEL_PATH=openbmb/MiniCPM5-15B-A2.5B
python -m sglang.launch_server --model-path "$MODEL_PATH" \
    --served-model-name MiniCPM5-15B-A2.5B --port 8000
```

We also release [MiniCPM5-15B-A2.5B-DSpark](https://huggingface.co/openbmb/MiniCPM5-15B-A2.5B-DSpark), a DSpark draft model trained for MiniCPM5-15B-A2.5B. Enable it in SGLang to accelerate decoding while keeping the target model's outputs unchanged. Use the arguments `--speculative-algorithm DSPARK --speculative-draft-model-path openbmb/MiniCPM5-15B-A2.5B-DSpark --speculative-dspark-block-size 7`:

```bash
python -m sglang.launch_server --model-path "$MODEL_PATH" \
    --served-model-name MiniCPM5-15B-A2.5B --port 8000 \
    --speculative-algorithm DSPARK --speculative-draft-model-path openbmb/MiniCPM5-15B-A2.5B-DSpark --speculative-dspark-block-size 7
```

If the draft model is downloaded locally, replace `openbmb/MiniCPM5-15B-A2.5B-DSpark` with the path to its directory.

## Check the service

From a second terminal, wait for `/health` to return HTTP 200, confirm that `/v1/models` lists the served name, then send a chat request.

```bash
curl -fsS http://127.0.0.1:8000/health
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
python -m sglang.launch_server --model-path "$MODEL_PATH" \
    --served-model-name MiniCPM5-15B-A2.5B --port 8000 \
    --tool-call-parser minicpm5 --reasoning-parser qwen3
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

For a second turn, append the returned assistant message and a `role: "tool"` message with its `tool_call_id` and result. For request formats, multi-turn tool use and agent harness integration (Claude Code, Codex and more), see the [tool usage guide](../../docs/deployment/minicpm5-15b-a2.5b/tool_usage.md).

## Offline batch inference

Use `sgl.Engine` when the prompts are available locally. Run on a free GPU or stop the HTTP server first; for INT4, change `model_path` to `openbmb/MiniCPM5-15B-A2.5B-GPTQ`.

```python
import sglang as sgl
from transformers import AutoTokenizer

if __name__ == "__main__":
    model_path = "openbmb/MiniCPM5-15B-A2.5B"
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    questions = ["What is a KV cache?", "What is a mixture of experts?"]
    prompts = [
        tokenizer.apply_chat_template(
            [{"role": "user", "content": question}],
            tokenize=False, add_generation_prompt=True, enable_thinking=True,
        )
        for question in questions
    ]
    sampling = {"temperature": 1.0, "top_p": 0.95, "max_new_tokens": 1024}
    engine = sgl.Engine(model_path=model_path)
    try:
        for answer in engine.generate(prompts, sampling_params=sampling):
            print(answer["text"])
    finally:
        engine.shutdown()
```

## Reuse a shared prompt prefix

SGLang can reuse the KV cache for the identical leading tokens of requests handled by the same engine. For a batch that asks different questions about the same long document, put the common instructions and document first, then append each question. Keep the tool list and its order consistent across those requests. Changing the beginning of the rendered prompt shortens the reusable prefix.

For example, replace the prompt construction in the batch script above with the following. Load the document once and keep the same tokenizer and template for every question.

```python
from pathlib import Path

document = Path("manual.txt").read_text(encoding="utf-8")
prompts = [
    tokenizer.apply_chat_template(
        [{"role": "user", "content": document + "\n\n" + question}],
        tokenize=False, add_generation_prompt=True, enable_thinking=True,
    )
    for question in questions
]
```

## Diagnose memory pressure

| When it happens | What to inspect | What to change |
| --- | --- | --- |
| While loading the target | Check which checkpoint was selected and the free memory on each GPU. | Use the GPTQ INT4 target or distribute the weights using `--tp-size` on available GPUs. |
| After the target loads, during long or concurrent requests | KV memory grows with the number of active tokens. Compare one request with the same request under load. | Reduce concurrent work or size the deployment for the context your clients require. |
| Only after enabling DSpark | Target weights, draft weights and their working memory must fit together. | Check target-only serving first, then repeat the same workload with the draft. |

## Common issues

- The server rejects the `minicpm5_moe` architecture at startup: the installed SGLang is too old; reinstall from the latest source or pull the latest `dev` image.
- `model not found`: run `curl -fsS http://127.0.0.1:8000/v1/models` and use the returned `id`.
- Tool requests return raw function markup instead of `choices[0].message.tool_calls`: start the server with `--tool-call-parser minicpm5 --reasoning-parser qwen3` and keep the checkpoint's chat template.

## Deployment guide

[MiniCPM5-15B-A2.5B with SGLang](../../docs/deployment/minicpm5-15b-a2.5b/sglang.md)
