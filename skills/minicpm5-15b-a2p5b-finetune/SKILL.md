---
name: minicpm5-15b-a2p5b-finetune
description: Choose a fine-tuning framework for MiniCPM5-15B-A2.5B and route to its skill. Use when the user wants to SFT, LoRA or QLoRA the model and has not picked among LLaMA-Factory, ms-swift, TRL and Unsloth.
---

# Choose a fine-tuning framework for MiniCPM5-15B-A2.5B

Pick one framework for the goal and hardware in the request, then follow its skill. If either is unclear, settle the training mode and the GPU count first.

| Goal and hardware | Use | Skill |
| --- | --- | --- |
| YAML-driven LoRA or full SFT, broadest community support | LLaMA-Factory | [LLaMA-Factory](../minicpm5-15b-a2p5b-finetune-llamafactory/SKILL.md) |
| ModelScope-native LoRA or full SFT from the command line | ms-swift | [ms-swift](../minicpm5-15b-a2p5b-finetune-ms-swift/SKILL.md) |
| A plain Python script with assistant-only loss and no YAML | TRL + PEFT | [TRL](../minicpm5-15b-a2p5b-finetune-trl/SKILL.md) |
| Single-GPU LoRA, or QLoRA for the lowest memory use | Unsloth | [Unsloth](../minicpm5-15b-a2p5b-finetune-unsloth/SKILL.md) |

All four train a LoRA adapter on one 80 GB GPU. Full SFT needs eight. Single-GPU LoRA takes roughly 40 GiB, QLoRA about half of that, and eight-GPU full SFT 35 to 66 GiB per GPU depending on the ZeRO stage.

## Before training

The model is a sparse MoE (`minicpm5_moe`) natively supported by recent Transformers, but LLaMA-Factory, Unsloth and ms-swift pin older releases. Each skill therefore starts by downloading the checkpoint and copying in the [compatibility model code](../../finetune/minicpm5-15b-a2.5b/compat_model_code/README.md). Use a local checkpoint directory as the model path, not a Hugging Face model id. TRL can skip this when it runs on the latest Transformers.

Collect the same three inputs for every framework: the prepared checkpoint directory, a messages-style JSONL dataset, and an output directory.

```json
{"messages": [{"role": "user", "content": "2 + 2?"}, {"role": "assistant", "content": "4."}]}
```

## After training

Each skill ends with an inference check and, for LoRA, a merge step. Serve the merged directory with the [deployment skills](../minicpm5-15b-a2p5b-deploy/SKILL.md); vLLM and SGLang read the architecture from the checkpoint, so the compatibility model code does not affect them.

## Reference

[Fine-tuning guides](../../docs/finetune/minicpm5-15b-a2.5b/)
