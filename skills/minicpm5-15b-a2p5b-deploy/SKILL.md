---
name: minicpm5-15b-a2p5b-deploy
description: Choose a deployment backend for MiniCPM5-15B-A2.5B based on device, checkpoint format and client. Use when the user wants to run or serve the model and needs to select a runtime for NVIDIA, Apple Silicon, Ascend, CPU or on-device inference.
---

# Choose a backend for MiniCPM5-15B-A2.5B

Start with the available device, weight format and client. If the user already has a checkpoint, match its format to the runtime. If precision is open, choose BF16 for quality when the model and planned KV cache fit. Select a quantized target when memory is insufficient or the user prioritizes faster decoding and accepts a possible accuracy loss. For a speed comparison, use the same device, input, sampling and concurrency, and record decode tokens per second and task quality.

| Device and weights | Use | Skill |
| --- | --- | --- |
| NVIDIA GPU, BF16 or AWQ GEMM-packed GPTQ INT4 | SGLang server, prefix caching or local batches | [SGLang](../minicpm5-15b-a2p5b-deploy-sglang/SKILL.md) |
| NVIDIA GPU, the same BF16 or INT4 directory | Native vLLM serving or batch chat | [vLLM](../minicpm5-15b-a2p5b-deploy-vllm/SKILL.md) |
| CPU, Metal or CUDA, target GGUF | Native CLI or HTTP server | [llama.cpp](../minicpm5-15b-a2p5b-deploy-llama-cpp/SKILL.md) |
| Apple Silicon or Linux CUDA, target GGUF | LM Studio / llmster with a custom llama-server backend, tools and DSpark | [LM Studio](../minicpm5-15b-a2p5b-deploy-lmstudio/SKILL.md) |
| macOS or Linux laptop, target GGUF | `ollama run` via a Modelfile, one-line local deployment | [Ollama](../minicpm5-15b-a2p5b-deploy-ollama/SKILL.md) |
| Apple Silicon, MLX affine INT4 | Local Python inference or Chat Completions | [MLX-VLM](../minicpm5-15b-a2p5b-deploy-mlx/SKILL.md) |

For a BF16 one-shot Python script with no server, use the [Transformers skill](../minicpm5-15b-a2p5b-deploy-transformers/SKILL.md) on any GPU or CPU. On a Huawei Ascend NPU (CANN / torch_npu), use [vLLM-Ascend](../minicpm5-15b-a2p5b-deploy-vllm-ascend/SKILL.md). For an on-device `.litertlm` bundle (desktop or server), use the [LiteRT skill](../minicpm5-15b-a2p5b-deploy-litert/SKILL.md).

Start with the selected target. If speculative decoding is requested, add the matching MiniCPM5-15B-A2.5B DSpark draft in the format the backend accepts. The GGUF target and draft are separate files. For a local snapshot, keep the tokenizer and template with the model files.

For Chat Completions, send one request to the selected backend and use the model name in its skill. For tool calling and agent harnesses (Claude Code, Codex and more), see the [tool usage guide](../../docs/deployment/minicpm5-15b-a2.5b/tool_usage.md).
