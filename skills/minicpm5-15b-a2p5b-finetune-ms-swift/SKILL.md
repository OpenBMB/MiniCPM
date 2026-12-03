---
name: minicpm5-15b-a2p5b-finetune-ms-swift
description: Fine-tune MiniCPM5-15B-A2.5B with ms-swift. Use for single- or eight-GPU LoRA, eight-GPU full SFT, checkpoint validation, and adapter merging.
---

# Fine-tune MiniCPM5-15B-A2.5B with ms-swift

## Required input

| Variable | Value |
| --- | --- |
| `BASE_MODEL` | Local MiniCPM5-15B-A2.5B checkpoint prepared with the compatibility model code (step 1) |
| `DATA` | Path to a messages-format JSONL file |
| `OUTPUT_DIR` | Output directory for the selected run |
| `GPU_ID` | GPU index for single-GPU LoRA and inference, for example `0` |
| `STEPS` | Optimizer steps, for example `25` for a short run |

Each JSONL line is one conversation. Pass the file directly to `--dataset`.

```json
{"messages": [{"role": "user", "content": "2 + 2?"}, {"role": "assistant", "content": "4."}]}
```

## Steps

### 1. Install

This guide uses the [NVIDIA PyTorch 25.06 container](https://catalog.ngc.nvidia.com/orgs/nvidia/containers/pytorch?version=25.06-py3). Install ms-swift from PyPI in this environment.

```bash
pip install "ms-swift==4.6.1" \
  "transformers==5.6.2" \
  "datasets==4.8.4" "peft==0.18.1" "trl==0.24.0"
```

This guide uses `ms-swift==4.6.1`, `transformers==5.6.2` and the other
dependency versions above. Newer releases may also work, but check the plugin
and template APIs before upgrading.

For full SFT, run `pip install "deepspeed==0.19.7"`.

Save the registration example from the tutorial as `minicpm5_moe.py` in the current directory. Use that file for training, inference, and export. [Registration code](../../docs/finetune/minicpm5-15b-a2.5b/ms_swift.md#register-the-model)

**Prepare the checkpoint.** ms-swift 4.6.1 requires `transformers<5.23.0` and the latest `main` branch requires `transformers<5.25.0`, but native `minicpm5_moe` support starts in Transformers 5.25.0, outside both ranges. We therefore provide compatibility model code in [`finetune/minicpm5-15b-a2.5b/compat_model_code`](../../finetune/minicpm5-15b-a2.5b/compat_model_code/README.md). Download the checkpoint and, from the repository root, copy these files into it; the model then loads with `trust_remote_code`. This applies to MiniCPM5-15B-A2.5B, -Base, -SFT and -Midtrain.

```bash
hf download openbmb/MiniCPM5-15B-A2.5B --local-dir "$BASE_MODEL"
cp finetune/minicpm5-15b-a2.5b/compat_model_code/{config.json,configuration_minicpm.py,modeling_minicpm.py} \
    "$BASE_MODEL"/
```

### 2. Train

Run LoRA on one GPU. The plugin registers `minicpm5_moe` as the model type and uses ms-swift's built-in `minicpm5_2b` chat template.

```bash
CUDA_VISIBLE_DEVICES="$GPU_ID" swift sft \
  --model "$BASE_MODEL" \
  --external_plugins ./minicpm5_moe.py \
  --model_type minicpm5_moe \
  --template minicpm5_2b \
  --tuner_type lora \
  --dataset "$DATA" \
  --output_dir "$OUTPUT_DIR" \
  --per_device_train_batch_size 1 \
  --gradient_accumulation_steps 8 \
  --learning_rate 2e-4 \
  --lora_rank 16 \
  --lora_alpha 32 \
  --lora_dropout 0 \
  --target_modules all-linear \
  --max_length 4096 \
  --torch_dtype bfloat16 \
  --gradient_checkpointing_kwargs '{"use_reentrant": false}' \
  --optim adamw_torch \
  --warmup_ratio 0.03 \
  --max_steps "$STEPS" \
  --logging_steps 1 \
  --report_to none \
  --save_only_model true \
  --add_version false
```

For eight visible GPUs, replace the launch prefix with `NPROC_PER_NODE=8 swift sft`. Set `--gradient_accumulation_steps 1` and choose a separate `OUTPUT_DIR` for each run.

| Training mode | Changes to the LoRA command |
| --- | --- |
| Eight-GPU LoRA | Add `--ddp_find_unused_parameters true`. |
| Full SFT, ZeRO-3 | Set `--tuner_type full` and `--learning_rate 1e-5`. Remove `--lora_rank`, `--lora_alpha`, `--lora_dropout` and `--target_modules`. Add `--deepspeed zero3`. |
| Full SFT, ZeRO-2 | Use the full SFT settings above with `--deepspeed zero2` and a separate output directory. |

For full SFT, use eight 80 GB GPUs. The plugin registers `MiniCPM5MoESparseMoeBlock` as a ZeRO-3 leaf.

The complete Full SFT command is:

```bash
NPROC_PER_NODE=8 swift sft \
  --model "$BASE_MODEL" \
  --external_plugins ./minicpm5_moe.py \
  --model_type minicpm5_moe \
  --template minicpm5_2b \
  --tuner_type full \
  --deepspeed zero3 \
  --dataset "$DATA" \
  --output_dir ./runs/swift-zero3 \
  --gradient_accumulation_steps 1 \
  --learning_rate 1e-5 \
  --max_length 4096 \
  --torch_dtype bfloat16 \
  --gradient_checkpointing_kwargs '{"use_reentrant": false}' \
  --optim adamw_torch \
  --warmup_ratio 0.03 \
  --num_train_epochs 2 \
  --logging_steps 10 \
  --save_steps 200 \
  --report_to none \
  --save_only_model true \
  --add_version false
```

With a sequence length of 4096, per-device batch size 1, and SDPA, training
memory is approximately 39 GiB for single-GPU LoRA, 66 GiB per GPU for
eight-GPU ZeRO-2 full SFT, and 35 GiB per GPU for eight-GPU ZeRO-3 full SFT.
These are PyTorch allocated-memory peaks; eight-GPU runs report the maximum
across GPUs.

For DPO, run the RLHF trainer instead, with the same model registration and a
preference JSONL; e.g.:

```bash
swift rlhf --rlhf_type dpo --model /path/to/MiniCPM5-15B-A2.5B \
  --external_plugins ./minicpm5_moe.py --model_type minicpm5_moe \
  --template minicpm5_2b --dataset /path/to/preference.jsonl ...
```

### 3. Validate the checkpoint

Set `CHECKPOINT` to the saved `checkpoint-*` directory under `OUTPUT_DIR`. For LoRA, check for `adapter_config.json` and `adapter_model.safetensors`. For full SFT, check for `config.json` and the model weights, including the shards named in the index if present.

Generate a reply from one conversation in the training environment. For LoRA, run this command. For full SFT, pass `--model "$CHECKPOINT"` and omit `--adapters`.

```bash
CUDA_VISIBLE_DEVICES="$GPU_ID" swift infer \
  --model "$BASE_MODEL" \
  --adapters "$CHECKPOINT" \
  --external_plugins ./minicpm5_moe.py \
  --val_dataset "$DATA#1" \
  --stream true \
  --enable_thinking false \
  --temperature 0 \
  --max_new_tokens 64
```

Report the checkpoint path, training loss and generated reply.

## Merge for serving

Set `MERGED_DIR` to the export directory and merge the LoRA checkpoint.

```bash
CUDA_VISIBLE_DEVICES="$GPU_ID" swift export \
  --model "$BASE_MODEL" \
  --external_plugins ./minicpm5_moe.py \
  --adapters "$CHECKPOINT" \
  --merge_lora true \
  --output_dir "$MERGED_DIR"
```

Repeat the generation check with `--model "$MERGED_DIR"` and omit `--adapters`.

## Reference

[ms-swift tutorial for MiniCPM5-15B-A2.5B](../../docs/finetune/minicpm5-15b-a2.5b/ms_swift.md)
