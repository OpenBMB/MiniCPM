# Fine-tune MiniCPM5-15B-A2.5B with LLaMA-Factory

[LLaMA-Factory](https://github.com/hiyouga/LLaMA-Factory) is the most-used community fine-tuning framework. LLaMA-Factory has a built-in `minicpm5` chat template. Use it for MiniCPM5-15B-A2.5B and set `trust_remote_code: true` to load the MoE model with the compatibility model code prepared below.

## Install

`template: minicpm5` was added in [LLaMA-Factory #10801](https://github.com/hiyouga/LLaMA-Factory/pull/10801), which landed after the latest PyPI release (v0.9.5). Until v0.9.6 ships, install from source:

This guide uses the [NVIDIA PyTorch 25.06 container](https://catalog.ngc.nvidia.com/orgs/nvidia/containers/pytorch?version=25.06-py3). Install LLaMA-Factory in this environment.

```bash
git clone https://github.com/hiyouga/LlamaFactory.git
cd LlamaFactory
pip install -e . "transformers==5.6.2" "peft==0.18.1" "trl==0.24.0"
```
> This tutorial uses `transformers==5.6.2`; you can also use other versions supported by LLaMA-Factory.

For full SFT, also install DeepSpeed.

```bash
pip install "deepspeed==0.19.7"
```

## Prepare the checkpoint

The latest LLaMA-Factory requires `transformers<=5.17.0`, but native `minicpm5_moe` support starts in Transformers 5.25.0. We therefore provide compatibility model code in [`finetune/minicpm5-15b-a2.5b/compat_model_code`](../../../finetune/minicpm5-15b-a2.5b/compat_model_code/README.md). Download the checkpoint and copy these files into it; the model then loads with `trust_remote_code`:

```bash
hf download openbmb/MiniCPM5-15B-A2.5B --local-dir /path/to/MiniCPM5-15B-A2.5B
cp finetune/minicpm5-15b-a2.5b/compat_model_code/{config.json,configuration_minicpm.py,modeling_minicpm.py} \
    /path/to/MiniCPM5-15B-A2.5B/
```

The same files work for MiniCPM5-15B-A2.5B-Base, -SFT and -Midtrain. Use the prepared directory as the model path below.

## 1. Dataset prep

Save one conversation per line in `messages.jsonl`. If a conversation has a `system` message, put it first.

```json
{"messages": [{"role": "user", "content": "What is 2 + 2?"}, {"role": "assistant", "content": "4."}]}
```

Register the file in `dataset_info.json` beside it. The name `my_chat_data` is the one you will use in the training YAML.

```json
{
  "my_chat_data": {
    "file_name": "messages.jsonl",
    "formatting": "sharegpt",
    "columns": {"messages": "messages"},
    "tags": {
      "role_tag": "role",
      "content_tag": "content",
      "user_tag": "user",
      "assistant_tag": "assistant",
      "system_tag": "system"
    }
  }
}
```

## 2. LoRA SFT config

Save as `lora_sft.yaml`. Set `model_name_or_path` to the 15B checkpoint and `dataset_dir` to the directory containing your JSONL and registry.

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

> 💡 **Use `template: minicpm5`, not `template: empty`.**
>
> LLaMA-Factory does not delegate to the tokenizer's `chat_template.jinja`. `empty` is a real, empty template — bare `{{content}}` slots, no role markers, no EOS replacement, and tools falling back to ReAct `Action:` / `Action Input:` — so training under it silently produces a token layout the model has never seen.

## 3. Train

Start LoRA training on one GPU.

```bash
CUDA_VISIBLE_DEVICES=0 llamafactory-cli train lora_sft.yaml
```
For multi-GPU LoRA, use the same file and run one process per GPU.

```bash
FORCE_TORCHRUN=1 NPROC_PER_NODE=8 llamafactory-cli train lora_sft.yaml \
    gradient_accumulation_steps=1 \
    ddp_find_unused_parameters=true \
    output_dir=./runs/llamafactory-lora-ddp
```

## 4. Full SFT

If you have enough GPU memory, you can train all parameters of MiniCPM5-15B-A2.5B.
This example uses DeepSpeed ZeRO-3 to train all parameters on eight GPUs.

Copy `lora_sft.yaml` to `full_sft.yaml` to reuse its model, dataset, and template settings without changing the LoRA recipe. Remove `lora_rank`, `lora_alpha`, and `lora_target`, then replace or add these settings:

```yaml
finetuning_type: full
deepspeed: ./zero3.json
gradient_accumulation_steps: 1
learning_rate: 1.0e-5
save_only_model: true
output_dir: ./runs/llamafactory-zero3
```

<details>
<summary>Full training config: <code>full_sft.yaml</code></summary>

```yaml
### model
model_name_or_path: /path/to/MiniCPM5-15B-A2.5B
trust_remote_code: true
flash_attn: sdpa

### method
stage: sft
do_train: true
finetuning_type: full
deepspeed: ./zero3.json

### dataset
dataset: my_chat_data
dataset_dir: /path/to/finetune_data
template: minicpm5
enable_thinking: true
preserve_thinking: true
cutoff_len: 4096

### output
output_dir: ./runs/llamafactory-zero3
logging_steps: 10
save_steps: 200
report_to: none
save_only_model: true

### train
per_device_train_batch_size: 1
gradient_accumulation_steps: 1
learning_rate: 1.0e-5
num_train_epochs: 2.0
lr_scheduler_type: cosine
warmup_steps: 0.03
bf16: true
use_reentrant_gc: false
```

</details>

Different GPU ranks may route tokens to different experts. Under ZeRO-3, ranks can gather different expert parameters and issue incompatible collective operations, causing training to hang. Adding the MoE block to `leaf_module` makes DeepSpeed gather all parameters for the block before routing, so every rank follows the same parameter-gather sequence. Separately, `stage3_gather_16bit_weights_on_model_save: true` gathers the sharded weights when saving, producing a complete checkpoint for inference.

Copy LLaMA-Factory's [ZeRO-3 example](https://github.com/hiyouga/LlamaFactory/blob/main/examples/deepspeed/ds_z3_config.json) to `zero3.json`. Under `zero_optimization`, add `"leaf_module": {"classes": ["MiniCPM5MoESparseMoeBlock"]}` and keep `"stage3_gather_16bit_weights_on_model_save": true`. The leaf-module setting ensures training works with sparse MoE routing; the save setting ensures the exported checkpoint is not left as ZeRO shards.

The complete `zero3.json` is below:

<details>
<summary>DeepSpeed config: <code>zero3.json</code></summary>

```json
{
  "train_batch_size": "auto",
  "train_micro_batch_size_per_gpu": "auto",
  "gradient_accumulation_steps": "auto",
  "gradient_clipping": "auto",
  "zero_allow_untested_optimizer": true,
  "fp16": {
    "enabled": "auto",
    "loss_scale": 0,
    "loss_scale_window": 1000,
    "initial_scale_power": 16,
    "hysteresis": 2,
    "min_loss_scale": 1
  },
  "bf16": {
    "enabled": "auto"
  },
  "zero_optimization": {
    "stage": 3,
    "overlap_comm": false,
    "contiguous_gradients": true,
    "sub_group_size": 1e9,
    "reduce_bucket_size": "auto",
    "stage3_prefetch_bucket_size": "auto",
    "stage3_param_persistence_threshold": "auto",
    "stage3_max_live_parameters": 1e9,
    "stage3_max_reuse_distance": 1e9,
    "stage3_gather_16bit_weights_on_model_save": true,
    "leaf_module": {
      "classes": ["MiniCPM5MoESparseMoeBlock"]
    }
  }
}
```

</details>

Run full SFT with ZeRO-3 from the `LlamaFactory/` checkout:

```bash
FORCE_TORCHRUN=1 NPROC_PER_NODE=8 llamafactory-cli train full_sft.yaml
```

To use ZeRO-2, run the same command with the `deepspeed` argument overridden to [LLaMA-Factory's standard ZeRO-2 config](https://github.com/hiyouga/LlamaFactory/blob/main/examples/deepspeed/ds_z2_config.json). ZeRO-2 uses more GPU memory than ZeRO-3, so verify the available memory before switching.

```bash
FORCE_TORCHRUN=1 NPROC_PER_NODE=8 llamafactory-cli train full_sft.yaml \
    deepspeed=./examples/deepspeed/ds_z2_config.json \
    output_dir=./runs/llamafactory-zero2
```

With a sequence length of 4096, per-device batch size 1, and SDPA, the training
memory is approximately 42 GiB for single-GPU LoRA, 66 GiB per GPU for
eight-GPU ZeRO-2 full SFT, and 36 GiB per GPU for eight-GPU ZeRO-3 full SFT.
These figures are based on PyTorch allocated-memory peaks; for eight-GPU runs,
the highest value across GPUs is reported.

## 5. Merge the LoRA adapter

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

## 6. Inference

Use the [Inference script](./trl.md#transformers-inference-script) to test the merged model:

```bash
CUDA_VISIBLE_DEVICES=0 python infer.py \
    --model ./runs/llamafactory-merged
```

To test the LoRA adapter before merging, pass both the base model and adapter:

```bash
CUDA_VISIBLE_DEVICES=0 python infer.py \
    --model /path/to/MiniCPM5-15B-A2.5B \
    --adapter ./runs/llamafactory-lora
```

For a full SFT checkpoint, pass its saved model directory as `--model`:

```bash
CUDA_VISIBLE_DEVICES=0 python infer.py \
    --model ./runs/llamafactory-zero3
```

## Q&A

### `Template minicpm5 does not exist`

Install LLaMA-Factory from source and run `llamafactory-cli` in that environment. [Install](#install) · [LLaMA-Factory #10801](https://github.com/hiyouga/LlamaFactory/pull/10801)

### Why are my tool calls missing?

Use `template: minicpm5` for MiniCPM5's XML tool-call format. For OpenAI-style `tool_calls`, set `formatting` to `openai` in the dataset registry. Add `"tools": "tools"` to `columns` and `"observation_tag": "tool"`, `"function_tag": "function_call"` to `tags`. Pass function arguments as JSON objects.

For text conversations with reasoning traces, put the trace inside `<think>...</think>` in the assistant's `content`. The `sharegpt` mapping above reads that field.

### Can I use the training environment for inference?

Yes. Training, export and Transformers inference all use `transformers==5.6.2`. If your vLLM release requires another version, install vLLM in a separate serving environment.

## See also

- [ms-swift](./ms_swift.md), [Unsloth](./unsloth.md), and [TRL + PEFT](./trl.md) recipes for the same checkpoint
