---
name: minicpm5-15b-a2p5b-deploy-transformers
description: Run MiniCPM5-15B-A2.5B with Hugging Face Transformers for Python generation on GPU (bfloat16) or CPU, without a server. Use when the user asks for "Transformers", "AutoModelForCausalLM" or "model.generate" with MiniCPM5-15B-A2.5B, or wants a quick local sanity check.
---

# Deploy MiniCPM5-15B-A2.5B with Hugging Face Transformers

Use `AutoModelForCausalLM` with a Transformers build that registers `minicpm5_moe`.

## Inputs

| Input | Value |
| --- | --- |
| `MODEL_PATH` | `openbmb/MiniCPM5-15B-A2.5B` or a local checkpoint directory. |
| Device | GPU with `device_map="auto"` (BF16 weights take about 30 GB, spread across GPUs if needed), or CPU with `device_map="cpu"`. |
| Mode | Thinking (default) or non-thinking, set by `enable_thinking`. |

## Install

Check the same Python environment that will run inference.

```bash
python -c 'from transformers import AutoConfig; print(AutoConfig.for_model("minicpm5_moe").model_type)'
```

If it prints `minicpm5_moe`, continue with that installation. If the model type is unknown, upgrade to Transformers 5.25.0 or newer and repeat the check. [Transformers model support](https://github.com/huggingface/transformers/pull/51218)

```bash
python -m pip install -U "transformers>=5.25.0" accelerate torch
```

## Run

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

model_path = "openbmb/MiniCPM5-15B-A2.5B"
tokenizer = AutoTokenizer.from_pretrained(model_path)
model = AutoModelForCausalLM.from_pretrained(
    model_path,
    dtype=torch.bfloat16,
    device_map="auto",  # CPU only: device_map="cpu"; use torch.float32 on CPUs without BF16 support
).eval()

messages = [{"role": "user", "content": "Who are you? Please briefly introduce yourself."}]
inputs = tokenizer.apply_chat_template(
    messages,
    add_generation_prompt=True,
    enable_thinking=True,  # set to False to disable thinking mode
    return_tensors="pt",
    return_dict=True,
).to(model.device)

with torch.no_grad():
    outputs = model.generate(
        **inputs,
        max_new_tokens=1024,
        do_sample=True,
        temperature=1.0,
        top_p=0.95,
    )

prompt_len = inputs["input_ids"].shape[-1]
print(tokenizer.decode(outputs[0][prompt_len:], skip_special_tokens=True))
```

With thinking on, the reasoning ends with `</think>` before the answer; leave enough `max_new_tokens` for both. CPU generation is slow; for local inference on a laptop, prefer the llama.cpp or MLX-VLM skills.

## Generation defaults

| Mode | `enable_thinking` | Sampling |
| --- | --- | --- |
| Thinking (general tasks, default) | `True` | `temperature=1.0`, `top_p=0.95`, `min_p=0.0` (add `repetition_penalty=1.05` if outputs repeat) |
| Creative writing | `True` | `temperature=0.7`, `top_p=0.95`, `min_p=0.0`, `repetition_penalty=1.05` |
| Non-thinking | `False` | `temperature=0.7`, `top_p=0.80`, `top_k=20`, `min_p=0.0`, `repetition_penalty=1.0` |

`generation_config.json` is tuned for thinking mode by default.

## Common issues

- `KeyError: 'minicpm5_moe'` or "model type not recognized": install the upstream build shown above in the active environment and repeat the registration check.
- Out of GPU memory: spread the model across more GPUs with `device_map="auto"`, or serve the INT4 checkpoint with the vLLM or SGLang skill.

## Deployment guide

[MiniCPM5-15B-A2.5B with Transformers](../../docs/deployment/minicpm5-15b-a2.5b/transformers.md)
