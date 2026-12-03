---
name: minicpm5-15b-a2p5b-finetune-unsloth
description: Fine-tune MiniCPM5-15B-A2.5B with Unsloth. Use for the default single-GPU BF16 LoRA path, QLoRA, optional multi-GPU or full SFT, adapter inference and merged export.
---

# Fine-tune MiniCPM5-15B-A2.5B with Unsloth

The default recipe is single-GPU BF16 LoRA with assistant-only loss. QLoRA is
available for lower memory use. Multi-GPU and full SFT are optional advanced
paths.

## Required input

| Variable | Value |
| --- | --- |
| `BASE_MODEL` | Local MiniCPM5-15B-A2.5B checkpoint prepared with the compatibility model code (step 1) |
| `DATA` | Messages-style JSONL file |
| `OUTPUT_DIR` | Output directory for the selected run |
| `MERGED_DIR` | Output directory for the merged model |
| `GPU_ID` | GPU index for single-GPU training and inference, usually `0` |
| `STEPS` | Optional optimizer-step limit, for example `25` |

Each JSONL line contains one conversation:

```json
{"messages": [{"role": "user", "content": "2 + 2?"}, {"role": "assistant", "content": "4."}]}
```

Tool definitions can be included in the optional `tools` field on the same row.

## Steps

### 1. Install

Use the [NVIDIA PyTorch 25.06 container](https://catalog.ngc.nvidia.com/orgs/nvidia/containers/pytorch?version=25.06-py3)
with Unsloth installed:

```bash
pip install "unsloth==2026.11.6" "unsloth-zoo==2026.11.6" \
  "transformers==5.6.2" "peft==0.18.1" "trl==0.24.0"
```

DeepSpeed is only needed for the optional full-SFT path:

```bash
pip install "deepspeed==0.19.7"
```

**Prepare the checkpoint.** The latest Unsloth requires `transformers<=5.17.0`, but native `minicpm5_moe` support starts in Transformers 5.25.0. We therefore provide compatibility model code in [`finetune/minicpm5-15b-a2.5b/compat_model_code`](../../finetune/minicpm5-15b-a2.5b/compat_model_code/README.md). Download the checkpoint and, from the repository root, copy these files into it; the model then loads with `trust_remote_code`. This applies to MiniCPM5-15B-A2.5B, -Base, -SFT and -Midtrain.

```bash
hf download openbmb/MiniCPM5-15B-A2.5B --local-dir "$BASE_MODEL"
cp finetune/minicpm5-15b-a2.5b/compat_model_code/{config.json,configuration_minicpm.py,modeling_minicpm.py} \
    "$BASE_MODEL"/
```

### 2. Save the training script

Save the complete example from
[SFT training script](../../docs/finetune/minicpm5-15b-a2.5b/unsloth.md#2-sft-training-script)
as `train_unsloth.py`.

The script uses `FastModel` to load the BF16 MoE checkpoint, adds LoRA to the
attention and MLP projections, renders conversations with the checkpoint
tokenizer, and applies `train_on_responses_only`. Without `--deepspeed`, it
uses:

- per-device batch size 1
- gradient accumulation 8
- learning rate `2e-4`
- maximum length 4096
- cosine schedule with a `0.03` warmup ratio
- two epochs by default

### 3. Run single-GPU LoRA

```bash
CUDA_VISIBLE_DEVICES="${GPU_ID:-0}" python train_unsloth.py \
  --model "$BASE_MODEL" \
  --dataset "$DATA" \
  --output-dir "$OUTPUT_DIR"
```

Use `--epochs` to change the duration, or pass `--steps "$STEPS"` for a fixed
number of optimizer steps. The training script saves checkpoints every 200
steps. If a short run needs a checkpoint, lower `save_steps` in `SFTConfig` to
at most the requested step count.

### 4. QLoRA option

For lower memory use, change the main loading block to:

```python
load_in_4bit=True,
load_in_16bit=False,
use_gradient_checkpointing="unsloth",
```

Also set `use_gradient_checkpointing="unsloth"` in
`FastModel.get_peft_model()`.

With a sequence length of 4096, per-device batch size 1, and SDPA, training
memory is approximately 40 GiB for single-GPU LoRA, 63 GiB per GPU for
eight-GPU ZeRO-2 full SFT, and 35 GiB per GPU for eight-GPU ZeRO-3 full SFT.
These are PyTorch allocated-memory peaks; eight-GPU runs report the maximum
across GPUs. QLoRA uses about 20 GiB, roughly half the BF16 LoRA memory.

### 5. Optional multi-GPU and full SFT

The advanced commands in the
[multi-GPU and full-SFT section](../../docs/finetune/minicpm5-15b-a2.5b/unsloth.md#3-run)
use eight 80 GB GPUs.

For eight-GPU LoRA, keep BF16 loading and run with `torch.distributed.run`,
`--gradient-accumulation 1` and `--no-gradient-checkpointing`.

For full SFT, pass `--deepspeed`:

| Stage | DeepSpeed config | Optimizer |
| --- | --- | --- |
| ZeRO-2 | Standard `ds_z2_config.json` | `adamw_torch_fused` |
| ZeRO-3 | `zero3.json` | `adamw_torch` |

For ZeRO-3, add
`"leaf_module": {"classes": ["MiniCPM5MoESparseMoeBlock"]}` under
`zero_optimization` and keep
`stage3_gather_16bit_weights_on_model_save` enabled.

### 6. Validate the result

Set `CHECKPOINT` to a directory under `OUTPUT_DIR` containing either:

- `adapter_config.json` and `adapter_model.safetensors` for LoRA
- `config.json` and model weights for full SFT

## Inference

Save the Transformers example from
[Inference](../../docs/finetune/minicpm5-15b-a2.5b/trl.md#transformers-inference-script)
as `infer.py`.

For LoRA, use the base model plus the adapter:

```bash
CUDA_VISIBLE_DEVICES="${GPU_ID:-0}" python infer.py \
    --model "$BASE_MODEL" \
    --adapter "$CHECKPOINT"
```

For full SFT, pass the saved checkpoint as `--model` and omit `--adapter`.
Report the checkpoint path, training loss and generated reply.

## Merge for serving

Save the Unsloth export example from
[Merge LoRA for serving](../../docs/finetune/minicpm5-15b-a2.5b/unsloth.md#5-merge-lora-for-serving)
as `merge_unsloth.py`. It reads the base model path from the adapter config.

```bash
CUDA_VISIBLE_DEVICES="${GPU_ID:-0}" python merge_unsloth.py \
    --adapter "$CHECKPOINT" \
    --output-dir "$MERGED_DIR"

CUDA_VISIBLE_DEVICES="${GPU_ID:-0}" python infer.py --model "$MERGED_DIR"
```

## Reference

[Unsloth tutorial](../../docs/finetune/minicpm5-15b-a2.5b/unsloth.md)
