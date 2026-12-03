# Fine-tune MiniCPM5-15B-A2.5B with ms-swift

[ms-swift](https://github.com/modelscope/ms-swift) is the ModelScope team's official fine-tuning and serving toolkit.

## Install

This guide uses the [NVIDIA PyTorch 25.06 container](https://catalog.ngc.nvidia.com/orgs/nvidia/containers/pytorch?version=25.06-py3). Install ms-swift from PyPI in this environment.

```bash
pip install "ms-swift==4.6.1" \
  "transformers==5.6.2" "datasets==4.8.4" \
  "peft==0.18.1" "trl==0.24.0"
```

This guide uses `ms-swift==4.6.1`, `transformers==5.6.2` and the other dependency
versions above. Newer releases may also work, but check the plugin and template
APIs before upgrading.

For full SFT, also install DeepSpeed.

```bash
pip install "deepspeed==0.19.7"
```

### Register the model

Save this as `minicpm5_moe.py` in the directory where you will run `swift`. The loader identifies the MoE block for ZeRO-3. The registration uses ms-swift's built-in `minicpm5_2b` template, whose thinking behavior matches this checkpoint.

```python
from swift.model import ModelLoader, ModelMeta, register_model


class MiniCPM5MoELoader(ModelLoader):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.leaf_modules = ["MiniCPM5MoESparseMoeBlock"]


register_model(
    ModelMeta(
        "minicpm5_moe",
        [],
        loader=MiniCPM5MoELoader,
        template="minicpm5_2b",
        architectures=["MiniCPM5MoEForCausalLM"],
        additional_saved_files=["chat_template.jinja"],
    )
)
```

## Prepare the checkpoint

ms-swift 4.6.1 requires `transformers<5.23.0` and the latest `main` branch requires `transformers<5.25.0`, but native `minicpm5_moe` support starts in Transformers 5.25.0, outside both ranges. We therefore provide compatibility model code in [`finetune/minicpm5-15b-a2.5b/compat_model_code`](../../../finetune/minicpm5-15b-a2.5b/compat_model_code/README.md). Download the checkpoint and copy these files into it; the model then loads with `trust_remote_code`:

```bash
hf download openbmb/MiniCPM5-15B-A2.5B --local-dir /path/to/MiniCPM5-15B-A2.5B
cp finetune/minicpm5-15b-a2.5b/compat_model_code/{config.json,configuration_minicpm.py,modeling_minicpm.py} \
    /path/to/MiniCPM5-15B-A2.5B/
```

The same files work for MiniCPM5-15B-A2.5B-Base, -SFT and -Midtrain. Use the prepared directory as the model path below.

## 1. Dataset format

ms-swift reads **messages-style JSONL** directly. Each line is one conversation.

```json
{"messages": [{"role": "user", "content": "2 + 2?"}, {"role": "assistant", "content": "4."}]}
```

An optional `system` message goes first. Pass the JSONL file directly to `--dataset`.

## 2. LoRA SFT

In this example, we run two epochs on one GPU. Set `--model` to your 15B checkpoint and `--dataset` to your JSONL file.

```bash
CUDA_VISIBLE_DEVICES=0 swift sft \
  --model /path/to/MiniCPM5-15B-A2.5B \
  --external_plugins ./minicpm5_moe.py \
  --model_type minicpm5_moe \
  --template minicpm5_2b \
  --tuner_type lora \
  --dataset /path/to/messages.jsonl \
  --output_dir ./runs/swift-lora \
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
  --num_train_epochs 2 \
  --logging_steps 10 \
  --save_steps 200 \
  --report_to none \
  --save_only_model true \
  --add_version false
```

On a machine with eight visible GPUs, make these changes for LoRA with DDP.

| Setting | Eight-GPU DDP |
| --- | --- |
| Launch | `NPROC_PER_NODE=8 swift sft` |
| Gradient accumulation | `--gradient_accumulation_steps 1` |
| Unused expert parameters | `--ddp_find_unused_parameters true` |
| Output | `--output_dir ./runs/swift-lora-ddp` |

## 3. Full SFT

Run ZeRO-3 on eight GPUs. The plugin recognizes the model from its checkpoint and marks `MiniCPM5MoESparseMoeBlock` as a ZeRO-3 leaf.

```bash
NPROC_PER_NODE=8 swift sft \
  --model /path/to/MiniCPM5-15B-A2.5B \
  --external_plugins ./minicpm5_moe.py \
  --model_type minicpm5_moe \
  --template minicpm5_2b \
  --tuner_type full \
  --deepspeed zero3 \
  --dataset /path/to/messages.jsonl \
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

For ZeRO-2, use `--deepspeed zero2`. Set `--output_dir` to a different directory to avoid overwriting the ZeRO-3 checkpoint.

With a sequence length of 4096, per-device batch size 1, and SDPA, the training
memory is approximately 39 GiB for single-GPU LoRA, 66 GiB per GPU for
eight-GPU ZeRO-2 full SFT, and 35 GiB per GPU for eight-GPU ZeRO-3 full SFT.
These figures are based on PyTorch allocated-memory peaks; for eight-GPU runs,
the highest value across GPUs is reported.

For DPO, run the RLHF trainer instead, with the same model registration and a
preference JSONL (see section 2 for the remaining arguments); e.g.:

```bash
swift rlhf --rlhf_type dpo --model /path/to/MiniCPM5-15B-A2.5B \
  --external_plugins ./minicpm5_moe.py --model_type minicpm5_moe \
  --template minicpm5_2b --dataset /path/to/preference.jsonl ...
```

## 4. Merge LoRA and run inference

Merge the adapter with the base model. Set `--adapters` to the saved `checkpoint-*` directory under `./runs/swift-lora` or `./runs/swift-lora-ddp`.

```bash
CUDA_VISIBLE_DEVICES=0 swift export \
  --model /path/to/MiniCPM5-15B-A2.5B \
  --external_plugins ./minicpm5_moe.py \
  --adapters /path/to/adapter-checkpoint \
  --merge_lora true \
  --output_dir ./runs/swift-merged
```

Open a chat with the merged model in the training environment and enter a prompt. Use `--enable_thinking true` for reasoning.

```bash
CUDA_VISIBLE_DEVICES=0 swift infer \
  --model ./runs/swift-merged \
  --external_plugins ./minicpm5_moe.py \
  --enable_thinking false \
  --max_new_tokens 128
```

For full SFT, point `--model` at the saved `checkpoint-*` directory. To try a LoRA adapter before merging, use `--model /path/to/MiniCPM5-15B-A2.5B` and add `--adapters /path/to/adapter-checkpoint`.

## See also

[Agent Skill](../../../skills/minicpm5-15b-a2p5b-finetune-ms-swift/SKILL.md) · [MiniCPM5-1B/2B tutorial](../ms_swift.md)
