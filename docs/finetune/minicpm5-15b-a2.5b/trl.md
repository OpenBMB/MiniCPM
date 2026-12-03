# Fine-tune MiniCPM5-15B-A2.5B with TRL + PEFT

A minimal Python recipe that uses the [TRL](https://github.com/huggingface/trl) `SFTTrainer` + [PEFT](https://github.com/huggingface/peft) `LoraConfig` directly, with an **assistant-only loss mask** delivered via a small chat-template patch.

## Why bare-metal TRL?

- **Assistant-only loss**: `SFTConfig(assistant_only_loss=True)` uses the
  `{% generation %}` blocks in the chat template, so system and user tokens do
  not contribute to the loss.
- **Smaller surface area**: no YAML, dataset registry or template registry,
  just Python.
- **Portable adapter**: the output uses PEFT's `adapter_model.safetensors` and
  `adapter_config.json`, so it can be loaded with `PeftModel.from_pretrained`.

## Install

This guide uses the [NVIDIA PyTorch 25.06 container](https://catalog.ngc.nvidia.com/orgs/nvidia/containers/pytorch?version=25.06-py3).
Install TRL and PEFT in this environment.

TRL sets no upper bound on Transformers, so install the latest Transformers, which supports `minicpm5_moe` natively:

```bash
pip install -U trl peft datasets
pip install -U "transformers>=5.25.0"
```

To stay on an older Transformers release, install a version your other dependencies allow. The pinned set below uses `transformers==5.6.2` as an example:

```bash
pip install "trl==0.24.0" "transformers==5.6.2" \
    "peft==0.18.1" "datasets==4.8.4"
```

## Prepare the checkpoint

```bash
hf download openbmb/MiniCPM5-15B-A2.5B --local-dir /path/to/MiniCPM5-15B-A2.5B
```

On the latest Transformers the checkpoint is ready to use. On an older release, native `minicpm5_moe` support is missing, so copy in the compatibility model code from [`finetune/minicpm5-15b-a2.5b/compat_model_code`](../../../finetune/minicpm5-15b-a2.5b/compat_model_code/README.md); the scripts below pass `trust_remote_code=True`, which picks it up:

```bash
cp finetune/minicpm5-15b-a2.5b/compat_model_code/{config.json,configuration_minicpm.py,modeling_minicpm.py} \
    /path/to/MiniCPM5-15B-A2.5B/
```

The same files work for MiniCPM5-15B-A2.5B-Base, -SFT and -Midtrain. Use the prepared directory as the model path below.

## 1. Dataset format

Use **messages-style JSONL** with one conversation per line.

```json
{"messages": [{"role": "user", "content": "What is 2 + 2?"}, {"role": "assistant", "content": "4."}]}
```

## 2. LoRA SFT

Put the two Python blocks below in `train_trl.py`, in order.

### Chat template patch (for assistant-only loss)

The checkpoint tokenizer already knows how to format MiniCPM5 conversations. For text SFT, the short template below marks each assistant reply and its end-of-turn token for `assistant_only_loss=True`. It keeps the 15B model's `<think>` block, including the empty block used for ordinary answers.

```python
TRAIN_CHAT_TEMPLATE = (
    "{{- bos_token }}"
    "{%- for message in messages %}"
    "{{- '<|im_start|>' + message.role + '\\n' }}"
    "{%- set text = message.content if message.content is string else '' %}"
    "{%- if message.role == 'assistant' %}"
    "{%- generation %}"
    "{%- set thought = message.reasoning_content %}"
    "{%- if thought is not string and '</think>' in text %}"
    "{%- set parts = text.split('</think>') %}"
    "{%- set thought = parts[0].rstrip('\\n').split('<think>')[-1].lstrip('\\n') %}"
    "{%- set text = parts[-1].lstrip('\\n') %}"
    "{%- endif %}"
    "{%- if thought is string and thought %}"
    "{{- '<think>\\n' + thought.strip('\\n') + '\\n</think>\\n\\n' + text.lstrip('\\n') }}"
    "{%- elif '<think>' not in text and '</think>' not in text %}"
    "{{- '<think>\\n\\n</think>\\n\\n' + text.lstrip('\\n') }}"
    "{%- else %}{{- text }}{%- endif %}"
    "{{- '<|im_end|>' }}{%- endgeneration %}"
    "{%- else %}{{- text + '<|im_end|>' }}{%- endif %}"
    "{{- '\\n' }}"
    "{%- endfor %}"
)
```

> Keep this template in memory during data preparation. Restore the original chat template before saving the adapter, and load the base tokenizer again for inference.

### Full training script (skeleton)

Place this block immediately after `TRAIN_CHAT_TEMPLATE`. Set `BASE`, `DATA` and `OUT` for your run.

```python
import json

import torch
from datasets import Dataset
from peft import LoraConfig
from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed
from trl import SFTConfig, SFTTrainer

BASE = "/path/to/MiniCPM5-15B-A2.5B"
DATA = "/path/to/messages.jsonl"
OUT = "./runs/trl-lora"

set_seed(42)

# 1. Tokenizer and training-only chat template
tok = AutoTokenizer.from_pretrained(BASE, trust_remote_code=True)
if tok.pad_token is None:
    tok.pad_token = tok.eos_token
original_template = tok.chat_template
tok.chat_template = TRAIN_CHAT_TEMPLATE

# 2. Read the conversations
with open(DATA, encoding="utf-8") as f:
    rows = [json.loads(line) for line in f if line.strip()]
ds = Dataset.from_list(rows)

# 3. Base model and LoRA
model = AutoModelForCausalLM.from_pretrained(
    BASE, trust_remote_code=True, dtype=torch.bfloat16,
    device_map={"": 0}, attn_implementation="sdpa",
)
model.config.use_cache = False
lora = LoraConfig(
    r=16, lora_alpha=32, lora_dropout=0.0, bias="none", task_type="CAUSAL_LM",
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
)

# 4. Trainer
sft = SFTConfig(
    output_dir=OUT,
    num_train_epochs=2,
    per_device_train_batch_size=1,
    gradient_accumulation_steps=8,
    learning_rate=2e-4,
    warmup_steps=0.03,
    lr_scheduler_type="cosine",
    bf16=True,
    max_length=4096,
    assistant_only_loss=True,
    gradient_checkpointing=True,
    gradient_checkpointing_kwargs={"use_reentrant": False},
    optim="adamw_torch",
    logging_steps=1,
    save_steps=200,
    save_only_model=True,
    save_total_limit=1,
    report_to="none",
)
trainer = SFTTrainer(model=model, args=sft, train_dataset=ds, processing_class=tok, peft_config=lora)
tok.chat_template = original_template  # Save the inference template with each checkpoint.
# Skip conversations whose first reply falls beyond max_length.
trainer.train_dataset = trainer.train_dataset.filter(any, input_columns="assistant_masks")
if not trainer.train_dataset:
    raise ValueError("Increase max_length to include an assistant reply.")
trainer.model.print_trainable_parameters()
trainer.train()
```

Run on one BF16-capable GPU.

```bash
CUDA_VISIBLE_DEVICES=0 python train_trl.py
```

With a sequence length of 4096, per-device batch size 1, and SDPA, the training
memory is approximately 43 GiB. This figure is based on the PyTorch
allocated-memory peak.

The example trains for two epochs and logs loss every optimizer step. For a 25-step run, add `max_steps=25` to `SFTConfig`. Its final adapter is in `./runs/trl-lora/checkpoint-25`.

## 3. Inference with the LoRA adapter

### Transformers inference script

Save this as `infer.py`. Pass the base model and `--adapter` for LoRA. For merged or full weights, pass the saved model directory as `--model`. The script uses the checkpoint's own chat template. Add `--enable-thinking` for Think mode.

```python
import argparse

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

parser = argparse.ArgumentParser()
parser.add_argument("--model", required=True)
parser.add_argument("--adapter")
parser.add_argument("--prompt", default="What is 2 + 2?")
parser.add_argument("--enable-thinking", action="store_true")
args = parser.parse_args()

tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained(
    args.model, dtype=torch.bfloat16, device_map="auto",
    attn_implementation="sdpa", trust_remote_code=True,
)
if args.adapter:
    model = PeftModel.from_pretrained(model, args.adapter)
model.eval()

messages = [{"role": "user", "content": args.prompt}]
inputs = tokenizer.apply_chat_template(
    messages, add_generation_prompt=True, enable_thinking=args.enable_thinking,
    return_tensors="pt", return_dict=True,
).to(model.device)

with torch.inference_mode():
    output = model.generate(
        input_ids=inputs.input_ids, attention_mask=inputs.attention_mask,
        max_new_tokens=64, do_sample=False,
    )
reply = output[0, inputs.input_ids.shape[1]:]
print(tokenizer.decode(reply, skip_special_tokens=True))
```

Use the adapter from your run. A 25-step run saves `checkpoint-25`.

```bash
CUDA_VISIBLE_DEVICES=0 python infer.py \
    --model /path/to/MiniCPM5-15B-A2.5B \
    --adapter ./runs/trl-lora/checkpoint-25 \
    --prompt "Explain GQA in one sentence."
```

## 4. Merge for serving

Save this as `merge_trl.py`. PEFT merges the adapter into the base model. Save the original tokenizer alongside the weights.

```python
import argparse

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

parser = argparse.ArgumentParser()
parser.add_argument("--model", required=True)
parser.add_argument("--adapter", required=True)
parser.add_argument("--output-dir", required=True)
args = parser.parse_args()

tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
base = AutoModelForCausalLM.from_pretrained(
    args.model, dtype=torch.bfloat16, device_map="auto",
    attn_implementation="sdpa", trust_remote_code=True,
)
model = PeftModel.from_pretrained(base, args.adapter)
merged = model.merge_and_unload(safe_merge=True)
merged.save_pretrained(args.output_dir)
tokenizer.save_pretrained(args.output_dir)
```

Export the selected adapter and try the same prompt on the merged model.

```bash
CUDA_VISIBLE_DEVICES=0 python merge_trl.py \
    --model /path/to/MiniCPM5-15B-A2.5B \
    --adapter ./runs/trl-lora/checkpoint-25 \
    --output-dir ./runs/trl-merged

CUDA_VISIBLE_DEVICES=0 python infer.py \
    --model ./runs/trl-merged \
    --prompt "Explain GQA in one sentence."
```

## When to pick TRL over LLaMA-Factory / ms-swift

| Scenario | Pick |
| --- | --- |
| Want a direct Python API and control over the training loop | **TRL (this recipe)** |
| Need DPO, KTO, ORPO or RLOO | TRL or ms-swift |
| Need a YAML-driven pipeline or WebUI | LLaMA-Factory |
| Prefer ModelScope-native model and dataset workflows | ms-swift |

## Q&A

### Loss doesn't go down

Make sure `assistant_only_loss=True`, and make sure the training template wraps
assistant replies in `{% generation %}`. TRL raises an error when a sample
has no assistant tokens rather than silently training on the full sequence.

### `SFTConfig has no attribute 'max_length'`

`max_length` is supported from `trl==0.24.0`. If this error appears, an older
TRL version is active. Install one of the version sets shown above.

## See also

[Agent Skill](../../../skills/minicpm5-15b-a2p5b-finetune-trl/SKILL.md) · [MiniCPM5-1B/2B TRL recipe](https://github.com/OpenBMB/MiniCPM/blob/main/docs/finetune/trl.md)
