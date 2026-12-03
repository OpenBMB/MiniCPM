---
name: minicpm5-15b-a2p5b-finetune-trl
description: Fine-tune MiniCPM5-15B-A2.5B with TRL and PEFT on one GPU. Use for text-only BF16 LoRA SFT, adapter inference and merging the adapter for serving.
---

# Fine-tune MiniCPM5-15B-A2.5B with TRL + PEFT

## Required input

| Input | Example |
| --- | --- |
| Local checkpoint directory (step 1) | `/path/to/MiniCPM5-15B-A2.5B` |
| Messages-style JSONL dataset | `/path/to/messages.jsonl` |
| Training output directory | `./runs/trl-lora` |

## Steps

### 1. Install

Use the [NVIDIA PyTorch 25.06 container](https://catalog.ngc.nvidia.com/orgs/nvidia/containers/pytorch?version=25.06-py3)
and one BF16-capable GPU. Run the examples from the repository root.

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

**Prepare the checkpoint.**

```bash
hf download openbmb/MiniCPM5-15B-A2.5B --local-dir /path/to/MiniCPM5-15B-A2.5B
```

On the latest Transformers the checkpoint is ready to use. On an older release, native `minicpm5_moe` support is missing, so copy in the compatibility model code from [`finetune/minicpm5-15b-a2.5b/compat_model_code`](../../finetune/minicpm5-15b-a2.5b/compat_model_code/README.md); the scripts pass `trust_remote_code=True`, which picks it up. This applies to MiniCPM5-15B-A2.5B, -Base, -SFT and -Midtrain.

```bash
cp finetune/minicpm5-15b-a2.5b/compat_model_code/{config.json,configuration_minicpm.py,modeling_minicpm.py} \
    /path/to/MiniCPM5-15B-A2.5B/
```

### 2. Prepare the dataset

Use one conversation per line. Include at least one assistant reply.

```json
{"messages": [{"role": "user", "content": "What is 2 + 2?"}, {"role": "assistant", "content": "4."}]}
```

Keep `reasoning_content` or inline `<think>` traces in assistant messages. The
training template inserts the empty `<think>` block for ordinary answers.

### 3. Train

Save the tutorial's two Python blocks in order in one `train_trl.py`. The first
defines `TRAIN_CHAT_TEMPLATE`. The second loads the tokenizer, reads the data,
configures LoRA and trains. Set `BASE`, `DATA` and `OUT` at the top of the
second block. [Training template](../../docs/finetune/minicpm5-15b-a2.5b/trl.md#chat-template-patch-for-assistant-only-loss)
· [Training script](../../docs/finetune/minicpm5-15b-a2.5b/trl.md#full-training-script-skeleton)

```bash
CUDA_VISIBLE_DEVICES=0 python train_trl.py
```

The default is two epochs. For a short run, set `max_steps=25` in `SFTConfig`. Use `max_length` to adjust the 4096-token context. The script logs loss every optimizer step and restores the base chat template before saving.

The training defaults are per-device batch size 1, gradient accumulation 8,
learning rate `2e-4`, BF16 and a maximum length of 4096.

With a sequence length of 4096, per-device batch size 1, and SDPA, the
single-GPU training memory is approximately 43 GiB, measured as the PyTorch
allocated-memory peak.

### 4. Validate the adapter

Check that the loss is finite. Set `MODEL_DIR` to the same base checkpoint as `BASE`. Set `ADAPTER` to the `checkpoint-*` under `OUT` containing `adapter_config.json` and `adapter_model.safetensors`. For a 25-step run with the example paths, use `./runs/trl-lora/checkpoint-25`.

## Inference with the LoRA adapter

Save the Transformers example as `infer.py`. It uses the original tokenizer
from `MODEL_DIR`. [Inference script](../../docs/finetune/minicpm5-15b-a2.5b/trl.md#transformers-inference-script)

```bash
CUDA_VISIBLE_DEVICES=0 python infer.py \
    --model "$MODEL_DIR" \
    --adapter "$ADAPTER" \
    --prompt "Explain GQA in one sentence."
```

## Merge for serving

Save the PEFT export example as `merge_trl.py`. Merge the adapter and generate
from the exported directory in a new process. [Merge script](../../docs/finetune/minicpm5-15b-a2.5b/trl.md#4-merge-for-serving)

```bash
CUDA_VISIBLE_DEVICES=0 python merge_trl.py \
    --model "$MODEL_DIR" \
    --adapter "$ADAPTER" \
    --output-dir ./runs/trl-merged

CUDA_VISIBLE_DEVICES=0 python infer.py \
    --model ./runs/trl-merged \
    --prompt "Explain GQA in one sentence."
```

Report the adapter path and generated reply. If you exported a merged model, include its path and reply as well.

## Reference

[TRL + PEFT tutorial](../../docs/finetune/minicpm5-15b-a2.5b/trl.md)
