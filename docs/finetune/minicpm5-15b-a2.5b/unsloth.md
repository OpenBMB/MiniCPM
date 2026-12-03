# Fine-tune MiniCPM5-15B-A2.5B with Unsloth

[Unsloth](https://github.com/unslothai/unsloth) is a memory-efficient
fine-tuning framework built on custom kernels and a wrapper around TRL's
`SFTTrainer`. The default recipe below trains a single-GPU BF16
LoRA adapter on assistant replies.

## Install

This guide uses the [NVIDIA PyTorch 25.06 container](https://catalog.ngc.nvidia.com/orgs/nvidia/containers/pytorch?version=25.06-py3). Install Unsloth in this environment.

```bash
pip install "unsloth==2026.11.6" "unsloth-zoo==2026.11.6" \
  "transformers==5.6.2" "peft==0.18.1" "trl==0.24.0"
```

## Prepare the checkpoint

The latest Unsloth requires `transformers<=5.17.0`, but native `minicpm5_moe` support starts in Transformers 5.25.0. We therefore provide compatibility model code in [`finetune/minicpm5-15b-a2.5b/compat_model_code`](../../../finetune/minicpm5-15b-a2.5b/compat_model_code/README.md). Download the checkpoint and copy these files into it; the model then loads with `trust_remote_code`:

```bash
hf download openbmb/MiniCPM5-15B-A2.5B --local-dir /path/to/MiniCPM5-15B-A2.5B
cp finetune/minicpm5-15b-a2.5b/compat_model_code/{config.json,configuration_minicpm.py,modeling_minicpm.py} \
    /path/to/MiniCPM5-15B-A2.5B/
```

The same files work for MiniCPM5-15B-A2.5B-Base, -SFT and -Midtrain. Use the prepared directory as the model path below.

## 1. Dataset format

Use **messages-style JSONL** with one conversation per line. A tool-use example can include `tools` alongside `messages`.

```json
{"messages": [{"role": "user", "content": "What is 2 + 2?"}, {"role": "assistant", "content": "4."}]}
```

## 2. SFT training script

Save the example as `train_unsloth.py`. By default it trains a LoRA adapter and computes loss on assistant replies. Passing `--deepspeed` selects full fine-tuning.

<details>
<summary>train_unsloth.py</summary>

```python
"""Train the MiniCPM5 MoE checkpoint with Unsloth and assistant-only loss."""

import argparse
import json
import os
from pathlib import Path

# Load Unsloth first to initialize its Transformers and TRL integrations.
from unsloth import FastModel, UnslothTrainer
from unsloth.chat_templates import train_on_responses_only

import torch
from datasets import Dataset
from transformers import set_seed
from transformers.integrations import is_deepspeed_zero3_enabled
from trl import SFTConfig


SEED = 42
LORA_TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--epochs", type=float, default=2.0)
    parser.add_argument(
        "--steps", type=int, default=-1, help="Override the epoch count with a fixed number of optimizer steps"
    )
    parser.add_argument("--gradient-accumulation", type=int, default=8)
    parser.add_argument(
        "--no-gradient-checkpointing",
        dest="gradient_checkpointing",
        action="store_false",
        help="Keep forward activations in memory for backward",
    )
    parser.add_argument("--max-length", type=int, default=4096)
    parser.add_argument("--optim", default="adamw_torch", help="Transformers optimizer")
    parser.add_argument("--deepspeed", help="DeepSpeed config for full fine-tuning")
    cli = parser.parse_args()
    full = cli.deepspeed is not None
    if full:
        # DeepSpeed uses BF16 weights. Upcast norms would install a model-wide
        # autocast subclass that changes router math and the saved auto_map.
        os.environ["UNSLOTH_DISABLE_FLOAT32_UPCAST"] = "1"
    set_seed(SEED)

    # Initialize the training arguments first so the loader can detect ZeRO-3 placement.
    args = SFTConfig(
        output_dir=cli.output_dir,
        num_train_epochs=cli.epochs,
        max_steps=cli.steps,
        max_length=cli.max_length,
        per_device_train_batch_size=1,
        gradient_accumulation_steps=cli.gradient_accumulation,
        learning_rate=1e-5 if full else 2e-4,
        lr_scheduler_type="cosine",
        warmup_steps=0.03,
        optim=cli.optim,
        weight_decay=0.1,
        bf16=True,
        tf32=False,
        gradient_checkpointing=cli.gradient_checkpointing,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        ddp_find_unused_parameters=not full,
        ddp_timeout=1800,
        deepspeed=cli.deepspeed,
        packing=False,
        padding_free=False,
        dataset_text_field="text",
        logging_steps=1,
        save_steps=200,
        save_only_model=True,
        save_total_limit=1,
        report_to="none",
        seed=SEED,
        data_seed=SEED,
    )
    zero3 = is_deepspeed_zero3_enabled()
    model, tokenizer = FastModel.from_pretrained(
        model_name=cli.model,
        max_seq_length=cli.max_length,
        dtype=torch.bfloat16,
        load_in_4bit=False,
        load_in_16bit=True,
        full_finetuning=full,
        trust_remote_code=True,
        fix_tokenizer=False,
        device_map=None if zero3 else {"": torch.cuda.current_device()},
        attn_implementation="sdpa",
        use_gradient_checkpointing=False,
        return_logits=True,
    )
    if not full:
        model = FastModel.get_peft_model(
            model,
            r=16,
            target_modules=LORA_TARGETS,
            lora_alpha=32,
            lora_dropout=0.0,
            bias="none",
            use_gradient_checkpointing=False,
            random_state=SEED,
        )

    with cli.dataset.open(encoding="utf-8") as data_file:
        rows = [json.loads(line) for line in data_file if line.strip()]
    dataset = Dataset.from_list([
        {"text": tokenizer.apply_chat_template(row["messages"], tools=row.get("tools"), tokenize=False)}
        for row in rows
    ])
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    trainer = UnslothTrainer(
        model=model,
        args=args,
        train_dataset=dataset,
        processing_class=tokenizer,
    )
    trainer = train_on_responses_only(
        trainer,
        instruction_part="<|im_start|>user\n",
        response_part="<|im_start|>assistant\n",
    )
    trainer.train()


if __name__ == "__main__":
    main()
```

</details>

## 3. Run

Run the commands from the directory where you saved `train_unsloth.py`. The default is two epochs. Use `--epochs` to change the duration or `--steps 25` for a short run.

**Single-GPU LoRA**

```bash
CUDA_VISIBLE_DEVICES=0 python train_unsloth.py \
  --model /path/to/MiniCPM5-15B-A2.5B \
  --dataset /path/to/messages.jsonl \
  --output-dir ./runs/unsloth-lora
```

<details>
<summary>Eight-GPU LoRA and full SFT</summary>

For full SFT, also install DeepSpeed:

```bash
pip install "deepspeed==0.19.7"
```

**Eight-GPU LoRA**

On eight 80 GB GPUs, use one example per GPU per step.

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 python -m torch.distributed.run \
  --standalone \
  --nproc_per_node=8 \
  train_unsloth.py \
  --model /path/to/MiniCPM5-15B-A2.5B \
  --dataset /path/to/messages.jsonl \
  --gradient-accumulation 1 \
  --no-gradient-checkpointing \
  --output-dir ./runs/unsloth-lora-ddp
```

**Full SFT**

For ZeRO-3, save a copy of the standard config as `zero3.json`. Add `"leaf_module": {"classes": ["MiniCPM5MoESparseMoeBlock"]}` under `zero_optimization` and keep `stage3_gather_16bit_weights_on_model_save` enabled to export full weights. [Standard ZeRO-3 config](https://github.com/hiyouga/LlamaFactory/blob/main/examples/deepspeed/ds_z3_config.json)

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 python -m torch.distributed.run \
  --standalone \
  --nproc_per_node=8 \
  train_unsloth.py \
  --model /path/to/MiniCPM5-15B-A2.5B \
  --dataset /path/to/messages.jsonl \
  --gradient-accumulation 1 \
  --no-gradient-checkpointing \
  --deepspeed zero3.json \
  --output-dir ./runs/unsloth-zero3
```

For ZeRO-2, pass your standard config with `--deepspeed /path/to/ds_z2_config.json`, add `--optim adamw_torch_fused` and use `--output-dir ./runs/unsloth-zero2`. [Example ZeRO-2 config](https://github.com/hiyouga/LlamaFactory/blob/main/examples/deepspeed/ds_z2_config.json)

For general multi-GPU or full-parameter workflows, see the
[LLaMA-Factory](llamafactory.md) and [ms-swift](ms_swift.md) recipes.

</details>

With a sequence length of 4096, per-device batch size 1, and SDPA, the training
memory is approximately 40 GiB for single-GPU LoRA, 63 GiB per GPU for
eight-GPU ZeRO-2 full SFT, and 35 GiB per GPU for eight-GPU ZeRO-3 full SFT.
These figures are based on PyTorch allocated-memory peaks; for eight-GPU runs,
the highest value across GPUs is reported.

### QLoRA (Int4)

In the single-GPU LoRA recipe, change these arguments in `FastModel.from_pretrained()`.

```python
load_in_4bit=True,
load_in_16bit=False,
use_gradient_checkpointing="unsloth",
```

Set `use_gradient_checkpointing="unsloth"` in `FastModel.get_peft_model()` as well.

```python
model = FastModel.get_peft_model(
    model,
    ...
    use_gradient_checkpointing="unsloth",
    ...
)
```

Using QLoRA, the peak allocated GPU memory was **about 20 GiB**, roughly half
the **about 40 GiB** measured for BF16 LoRA with standard gradient
checkpointing.

## 4. Inference

Save the Transformers example as `infer.py`. In the Unsloth training environment, pass the base model and the adapter checkpoint you want to try. The 25-step example saves `checkpoint-25`. [Inference script](./trl.md#transformers-inference-script)

```bash
CUDA_VISIBLE_DEVICES=0 python infer.py \
    --model /path/to/MiniCPM5-15B-A2.5B \
    --adapter ./runs/unsloth-lora/checkpoint-25
```

For a ZeRO-2 or ZeRO-3 run, pass the saved `checkpoint-*` directory as `--model` and omit `--adapter`.

## 5. Merge LoRA for serving

Save this as `merge_unsloth.py`. Unsloth reads the base model path from the adapter's `adapter_config.json` and exports the merged model and tokenizer together.

```python
import argparse

from unsloth import FastModel
import torch

parser = argparse.ArgumentParser()
parser.add_argument("--adapter", required=True)
parser.add_argument("--output-dir", required=True)
args = parser.parse_args()

model, tokenizer = FastModel.from_pretrained(
    model_name=args.adapter, max_seq_length=4096, dtype=torch.bfloat16,
    load_in_4bit=False, load_in_16bit=True, trust_remote_code=True,
    fix_tokenizer=False, device_map={"": 0}, attn_implementation="sdpa",
    use_gradient_checkpointing=False,
)
model.save_pretrained_merged(args.output_dir, tokenizer, save_method="merged_16bit")
```

Run the export with your LoRA checkpoint, then generate from the exported weights.

```bash
CUDA_VISIBLE_DEVICES=0 python merge_unsloth.py \
    --adapter ./runs/unsloth-lora/checkpoint-25 \
    --output-dir ./runs/unsloth-merged

CUDA_VISIBLE_DEVICES=0 python infer.py --model ./runs/unsloth-merged
```

## See also

[Unsloth](https://github.com/unslothai/unsloth) · [Agent Skill](../../../skills/minicpm5-15b-a2p5b-finetune-unsloth/SKILL.md) · [MiniCPM5-1B/2B recipe](https://github.com/OpenBMB/MiniCPM/blob/main/docs/finetune/unsloth.md)
