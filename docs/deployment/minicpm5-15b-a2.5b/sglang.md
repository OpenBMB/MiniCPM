# Deploy MiniCPM5-15B-A2.5B with SGLang

MiniCPM5-15B-A2.5B can be served with [SGLang](https://github.com/sgl-project/sglang). Support is not yet in a PyPI release, so install SGLang from the latest source or use the dev Docker image.

## Install SGLang

**Option 1: build from the latest source**

```bash
git clone https://github.com/sgl-project/sglang.git
cd sglang
pip install -e "python[all]"
```

**Option 2: dev Docker image**

```bash
docker run --gpus all --ipc=host --shm-size 32g -p 8000:8000 \
    -v ~/.cache/huggingface:/root/.cache/huggingface \
    lmsysorg/sglang:dev \
    python -m sglang.launch_server --model-path openbmb/MiniCPM5-15B-A2.5B \
    --served-model-name MiniCPM5-15B-A2.5B --host 0.0.0.0 --port 8000
```


## Start the server

The command below serves BF16. For INT4, set `MODEL_PATH` to the GPTQ repository ID or the directory you download. SGLang reads the weight format from the target configuration. If you run out of GPU memory, increase `--tp-size` or reduce `--context-length`.

```bash
MODEL_PATH=openbmb/MiniCPM5-15B-A2.5B
python -m sglang.launch_server --model-path "$MODEL_PATH" \
    --served-model-name MiniCPM5-15B-A2.5B --port 8000
```

For tool calling, add `--tool-call-parser minicpm5 --reasoning-parser qwen3`:

```bash
MODEL_PATH=openbmb/MiniCPM5-15B-A2.5B
python -m sglang.launch_server --model-path "$MODEL_PATH" \
    --served-model-name MiniCPM5-15B-A2.5B --port 8000 \
    --tool-call-parser minicpm5 --reasoning-parser qwen3
```

For request formats, multi-turn tool use and agent harness integration (Claude Code, Codex and more), see the [tool usage guide](tool_usage.md).

## Speculative decoding with DSpark

We also release [MiniCPM5-15B-A2.5B-DSpark](https://huggingface.co/openbmb/MiniCPM5-15B-A2.5B-DSpark), a DSpark draft model trained for MiniCPM5-15B-A2.5B. Enable it in SGLang to accelerate decoding while keeping the target model's outputs unchanged. Use the arguments `--speculative-algorithm DSPARK --speculative-draft-model-path openbmb/MiniCPM5-15B-A2.5B-DSpark --speculative-dspark-block-size 7`:

```bash
python -m sglang.launch_server --model-path "$MODEL_PATH" \
    --served-model-name MiniCPM5-15B-A2.5B --port 8000 \
    --speculative-algorithm DSPARK --speculative-draft-model-path openbmb/MiniCPM5-15B-A2.5B-DSpark --speculative-dspark-block-size 7
```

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

## Batch chat without an HTTP server

Use `sgl.Engine` in a Python script when the prompts are already available locally. Apply the checkpoint's chat template to each conversation, then pass the rendered prompts in one call. Run the script on a free GPU or stop the HTTP server first. To use INT4, change `model_path` to `openbmb/MiniCPM5-15B-A2.5B-GPTQ`.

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
    sampling = {
        "temperature": 1.0, "top_p": 0.95, "max_new_tokens": 1024,
    }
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

- If the server rejects the `minicpm5_moe` architecture at startup, the installed SGLang is older than the model support; reinstall from the latest source or pull the latest `dev` image. For a local checkpoint, check that `config.json` and all weight shards come from the same repository.
- For a `model not found` response, run `curl -fsS http://127.0.0.1:8000/v1/models` and use the returned `id`. The examples register the same name for BF16 and INT4.
- If a tool request returns raw function markup instead of `choices[0].message.tool_calls`, check that the server was started with `--tool-call-parser minicpm5 --reasoning-parser qwen3` and that the checkpoint includes its chat template.

[Agent skill for SGLang deployment](../../../skills/minicpm5-15b-a2p5b-deploy-sglang/SKILL.md)
