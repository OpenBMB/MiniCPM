---
name: minicpm5-15b-a2p5b-finetune-llamafactory
description: Fine-tune MiniCPM5-15B-A2.5B with LLaMA-Factory. Use for LoRA, full SFT with DeepSpeed, and exporting or testing the resulting checkpoint.
---

# Fine-tune MiniCPM5-15B-A2.5B with LLaMA-Factory

## Required input

| Input | Example |
| --- | --- |
| Local base checkpoint prepared with the compatibility model code (step 1) | `/path/to/MiniCPM5-15B-A2.5B` |
| Dataset directory containing `messages.jsonl` and `dataset_info.json` | `/path/to/finetune_data` |
| Output directory | `./runs/llamafactory-lora` |
| Training mode | Single-GPU or eight-GPU LoRA, or eight-GPU full SFT with ZeRO-2 or ZeRO-3 |

Run the examples from the `LlamaFactory/` checkout. Use the user's paths and training duration in the YAML.

## Steps

### 1. Install

This guide uses the [NVIDIA PyTorch 25.06 container](https://catalog.ngc.nvidia.com/orgs/nvidia/containers/pytorch?version=25.06-py3). Install LLaMA-Factory in this environment.

```bash
git clone https://github.com/hiyouga/LlamaFactory.git
cd LlamaFactory
pip install -e . "transformers==5.6.2" "peft==0.18.1" "trl==0.24.0"
```

This tutorial uses `transformers==5.6.2`; other versions supported by LLaMA-Factory also work.

For full SFT, install DeepSpeed.

```bash
pip install "deepspeed==0.19.7"
```

**Prepare the checkpoint.** The latest LLaMA-Factory requires `transformers<=5.17.0`, but native `minicpm5_moe` support starts in Transformers 5.25.0. We therefore provide compatibility model code in [`finetune/minicpm5-15b-a2.5b/compat_model_code`](../../finetune/minicpm5-15b-a2.5b/compat_model_code/README.md). Download the checkpoint and, from the repository root, copy these files into it; the model then loads with `trust_remote_code`. This applies to MiniCPM5-15B-A2.5B, -Base, -SFT and -Midtrain.

```bash
hf download openbmb/MiniCPM5-15B-A2.5B --local-dir /path/to/MiniCPM5-15B-A2.5B
cp finetune/minicpm5-15b-a2.5b/compat_model_code/{config.json,configuration_minicpm.py,modeling_minicpm.py} \
    /path/to/MiniCPM5-15B-A2.5B/
```

### 2. Register the dataset

Each JSONL line contains one conversation. If a conversation includes a `system` message, put it first.

```json
{"messages": [{"role": "user", "content": "What is 2 + 2?"}, {"role": "assistant", "content": "4."}]}
```

Add `my_chat_data` to `dataset_info.json` in the same directory.

```json
{
  "my_chat_data": {
    "file_name": "messages.jsonl",
    "formatting": "sharegpt",
    "columns": {"messages": "messages"},
    "tags": {
      "role_tag": "role", "content_tag": "content",
      "user_tag": "user", "assistant_tag": "assistant", "system_tag": "system"
    }
  }
}
```

For OpenAI-style tool conversations, use `formatting: openai`. Map `columns.tools` to `tools`, `tags.observation_tag` to `tool` and `tags.function_tag` to `function_call`. Use JSON objects for function arguments. For text conversations, keep any `<think>...</think>` trace in the assistant's `content`.

### 3. Train

Save as `lora_sft.yaml`.

```yaml
### model
model_name_or_path: /path/to/MiniCPM5-15B-A2.5B
trust_remote_code: true
flash_attn: sdpa

### method
stage: sft
do_train: true
finetuning_type: lora
lora_rank: 16
lora_alpha: 32
lora_target: all

### dataset
dataset: my_chat_data
dataset_dir: /path/to/finetune_data
template: minicpm5
enable_thinking: true
preserve_thinking: true
cutoff_len: 4096

### output
output_dir: ./runs/llamafactory-lora
logging_steps: 10
save_steps: 200
report_to: none

### train
per_device_train_batch_size: 1
gradient_accumulation_steps: 8
learning_rate: 2.0e-4
num_train_epochs: 2.0
lr_scheduler_type: cosine
warmup_steps: 0.03
bf16: true
use_reentrant_gc: false
```

Use `template: minicpm5`. Do not use `template: empty`; it omits the role markers used by the checkpoint.

**Single-GPU LoRA**

```bash
CUDA_VISIBLE_DEVICES=0 llamafactory-cli train lora_sft.yaml
```

**Eight-GPU LoRA**

```bash
FORCE_TORCHRUN=1 NPROC_PER_NODE=8 llamafactory-cli train lora_sft.yaml \
    gradient_accumulation_steps=1 \
    ddp_find_unused_parameters=true \
    output_dir=./runs/llamafactory-lora-ddp
```

**Full SFT on eight GPUs**

If you have enough GPU memory, you can train all parameters. This example uses DeepSpeed ZeRO-3.

Copy `lora_sft.yaml` to `full_sft.yaml` to reuse its model, dataset, and template settings without changing the LoRA recipe. Remove `lora_rank`, `lora_alpha`, and `lora_target`, then replace or add these settings:

```yaml
finetuning_type: full
deepspeed: ./zero3.json
gradient_accumulation_steps: 1
learning_rate: 1.0e-5
save_only_model: true
output_dir: ./runs/llamafactory-zero3
```

Under ZeRO-3, different GPU ranks may route tokens to different experts and gather different expert parameters, which can hang training. Add the MoE block to `leaf_module` so DeepSpeed gathers the whole block before routing. Keep `stage3_gather_16bit_weights_on_model_save: true` so the saved checkpoint contains complete weights for inference.

Copy LLaMA-Factory's [ZeRO-3 example](https://github.com/hiyouga/LlamaFactory/blob/main/examples/deepspeed/ds_z3_config.json) to `zero3.json`. Under `zero_optimization`, add `"leaf_module": {"classes": ["MiniCPM5MoESparseMoeBlock"]}` and keep `"stage3_gather_16bit_weights_on_model_save": true`.

```bash
FORCE_TORCHRUN=1 NPROC_PER_NODE=8 llamafactory-cli train full_sft.yaml
```

To use ZeRO-2, run the same command with `deepspeed` overridden to point to [LLaMA-Factory's standard ZeRO-2 config](https://github.com/hiyouga/LlamaFactory/blob/main/examples/deepspeed/ds_z2_config.json). ZeRO-2 uses more GPU memory than ZeRO-3, so verify available GPU memory before switching.

```bash
FORCE_TORCHRUN=1 NPROC_PER_NODE=8 llamafactory-cli train full_sft.yaml \
    deepspeed=./examples/deepspeed/ds_z2_config.json \
    output_dir=./runs/llamafactory-zero2
```

With a sequence length of 4096, per-device batch size 1, and SDPA, training
memory is approximately 42 GiB for single-GPU LoRA, 66 GiB per GPU for
eight-GPU ZeRO-2 full SFT, and 36 GiB per GPU for eight-GPU ZeRO-3 full SFT.
These are PyTorch allocated-memory peaks; eight-GPU runs report the maximum
across GPUs.

### 4. Validate the checkpoint

For LoRA, select the output directory containing `adapter_config.json` and the adapter weights, or a specific `checkpoint-*` directory. Save the [Inference script](../../docs/finetune/minicpm5-15b-a2.5b/trl.md#transformers-inference-script) as `infer.py`.

```bash
CUDA_VISIBLE_DEVICES=0 python infer.py \
    --model /path/to/MiniCPM5-15B-A2.5B \
    --adapter ./runs/llamafactory-lora
```

For full SFT, pass the saved model directory as `--model` and omit `--adapter`:

```bash
CUDA_VISIBLE_DEVICES=0 python infer.py \
    --model ./runs/llamafactory-zero3
```

Report the checkpoint path, training loss, and generated reply.

## Merge LoRA for serving

Save as `merge.yaml`. Set `adapter_name_or_path` to the LoRA output directory or the `checkpoint-*` you want to export.

```yaml
model_name_or_path: /path/to/MiniCPM5-15B-A2.5B
adapter_name_or_path: ./runs/llamafactory-lora
template: minicpm5
trust_remote_code: true
finetuning_type: lora
flash_attn: sdpa
infer_dtype: bfloat16
export_device: cpu
export_size: 4
export_dir: ./runs/llamafactory-merged
```

```bash
llamafactory-cli export merge.yaml
```

Generate from the merged model in a fresh process.

```bash
CUDA_VISIBLE_DEVICES=0 python infer.py \
    --model ./runs/llamafactory-merged
```

## Reference

[LLaMA-Factory tutorial](../../docs/finetune/minicpm5-15b-a2.5b/llamafactory.md)
