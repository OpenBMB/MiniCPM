<div align="center">
<img src="./assets/minicpm_logo.png" width="500em" ></img> 
</div>

<h4 align="center">
    <p>
        <b>中文</b> | <a href="https://github.com/OpenBMB/MiniCPM/blob/main/README.md">English</a>
    <p>
</h4>


<p align="center">
<a href="https://arxiv.org/pdf/2506.07900" target="_blank">MiniCPM 技术报告</a> |
<a href="https://openbmb.cn/docs/" target="_blank">MiniCPM 知识库</a> |
<a href="https://github.com/OpenBMB/MiniCPM-V/" target="_blank">MiniCPM-V 仓库</a> |
<a href="https://openbmb.cn/ultradata/" target="_blank">UltraData</a> |
<a href="https://huggingface.co/spaces/openbmb/MiniCPM5-15B-A2.5B-Demo" target="_blank">在线 Demo</a>
</p>

<p align="center">
加入我们的 <a href="https://discord.gg/3cGQn9b3YM" target="_blank">discord</a> 和 <a href="https://applink.feishu.cn/client/chat/chatter/add_by_link?link_token=559o65ab-9086-442a-96c9-cf382e80b22d" target="_blank">飞书</a> |
<a href="https://mp.weixin.qq.com/s/KIhH2nCURBXuFXAtYRpuXg?poc_token=HBIsUWijxino8oJ5s6HcjcfXFRi0Xj2LJlxPYD9c">加入我们</a>
</p>

## ✨ 亮点

MiniCPM5-15B-A2.5B 是 MiniCPM5 系列的一款稀疏混合专家（MoE）模型，面向端侧智能体设计。

- 📱 **高效的端侧智能体基座**：面向端侧智能体设计，MiniCPM5-15B-A2.5B 在手机与 PC 上本地提供高效推理与无损的性能。模型兼容 Codex、Claude Code、DeepSeek Harness、WorkBuddy 等 Agent Harness，具备通用的工作智能体与代码智能体能力，在提供可靠智能体服务的同时，确保用户隐私数据全程留在端侧。
- ⚡ **端侧推理速度**：在 iPhone 18 Pro Max 上，无内存限制情况下，MiniCPM5-15B-A2.5B 的解码速度可达 52 tokens/s。在 LES 1.0 的基础上，MiniCPM5-15B-A2.5B 进一步引入原生预取路由训练，将专家预取预测准确率平均提升约 11%，在内存占用约 3 GB 的条件下，其在 iPhone 18 Pro Max 上的解码速度可达 30 tokens/s。
- 🏆 **20B 以下最强模型**：MiniCPM5-15B-A2.5B 展现出极高的能力密度，在仅使用不到一半参数量的情况下，综合能力超越 Qwen3.6-35B-A3B。在权威评测 AA-Index 榜单上取得 11 分，位列 20B 以下模型第一。
- 🧠 **达到 IMO/CMO 金牌水准的推理能力**：MiniCPM5-15B-A2.5B 正式参加 2026 年中国数学奥林匹克竞赛（CMO 2026）决赛，在 126 分满分的比赛中拿到 123 分并获得官方金牌认证。该模型在 2026 年国际数学奥林匹克（IMO 2026）的自测中取得 32 分，超过 29 分的金牌分数线。MiniCPM5-15B-A2.5B 是首个达到 IMO 金牌水平的端侧模型。

![MiniCPM5-15B-A2.5B 能力雷达图](./assets/minicpm5/minicpm5-15b-a2.5b/public_leaderboard_radar_cn.png)

## 🎬 效果展示

MiniCPM5-15B-A2.5B 在本地独立完成多个 Agent 任务：自主规划、调用工具、逐步推进直到任务完成。

<p align="center">
<a href="https://youtu.be/wLtfCsiK6BQ"><img src="https://img.youtube.com/vi/wLtfCsiK6BQ/maxresdefault.jpg" alt="MiniCPM5-15B-A2.5B 效果展示" width="720"></a>
</p>

## 🔥 更新日志
- 📌 [2026.12.03] **[MiniCPM5-15B-A2.5B](https://huggingface.co/openbmb/MiniCPM5-15B-A2.5B)** 发布：MiniCPM5 系列首个面向端侧场景的稀疏混合专家（MoE）模型，并配套部署 / 微调 [Agent Skills](./skills/)。
- [2026.09.07] **[MiniCPM5-2B](https://huggingface.co/openbmb/MiniCPM5-2B)** 发布：面向端侧与资源受限场景的 2B 稠密模型，并配套部署 / 微调 [Agent Skills](./skills/)。
- [2026.05.19] **[MiniCPM5-1B](https://huggingface.co/openbmb/MiniCPM5-1B)** 发布：面向端侧与资源受限场景的 1B 稠密模型，并配套部署 / 微调 [Agent Skills](./skills/)。
- [2026.02.11] **[MiniCPM-SALA](https://huggingface.co/openbmb/MiniCPM-SALA)** 发布：稀疏与线性混合注意力模型，支持百万词元上下文和高效推理。
- [2025.09.05] **[MiniCPM4.1](https://huggingface.co/collections/openbmb/minicpm-4-6841ab29d180257e940baa9b)** 发布：基于原生稀疏注意力架构（InfLLM-V2），支持混合思考。
- [2025.06.06] **[MiniCPM4](https://huggingface.co/collections/openbmb/minicpm-4-6841ab29d180257e940baa9b)** 发布：面向端侧场景，在典型端侧芯片上提供 5 倍以上生成加速。

<details>
<summary>更早的发布（2024 + InfLLM-V2 论文）</summary>

- [2025.09.29] **发布 [InfLLM-V2 详细技术论文](https://arxiv.org/abs/2509.24663)!** 仅需 5B 长文本词元，即可完成稀疏注意力能力的训练。
- [2024.09.05] 发布 **[MiniCPM3-4B](https://huggingface.co/openbmb/MiniCPM3-4B)**！该模型的表现超越 Phi-3.5-mini-instruct 和 GPT-3.5-Turbo-0125，并且能够比肩 Llama3.1-8B-Instruct、Qwen2-7B-Instruct、GLM-4-9B-Chat 等多个 7B-9B 参数量的模型。
- [2024.07.05] 发布 **[MiniCPM-S-1B](https://huggingface.co/openbmb/MiniCPM-S-1B-sft)**！该模型在保持下游任务性能无损的前提下，FFN 层实现了 87.89% 的平均稀疏度，将 FFN FLOPs 降低了 84%。
- [2024.04.11] 发布 **[MiniCPM-2B-128k](https://huggingface.co/openbmb/MiniCPM-2B-128k)**、**[MiniCPM-MoE-8x2B](https://huggingface.co/openbmb/MiniCPM-MoE-8x2B)** 和 **[MiniCPM-1B](https://huggingface.co/openbmb/MiniCPM-1B-sft-bf16)**！点击[这里](https://openbmb.vercel.app/?category=Chinese+Blog)查看技术博客。
- [2024.02.01] 发布 **[MiniCPM-2B](https://huggingface.co/openbmb/MiniCPM-2B-sft-bf16)**！该模型在公开评测集上与 Mistral-7B 表现相近（中文、数学、代码能力更优），整体性能超越 Llama2-13B、MPT-30B、Falcon-40B 等模型。

</details>

## 🧭 目录

- [✨ 亮点](#-亮点)
- [🎬 效果展示](#-效果展示)
- [🔥 更新日志](#-更新日志)
- [📦 模型下载](#-模型下载)
- [🚀 MiniCPM5-15B-A2.5B](#-minicpm5-15b-a25b)
  - [简介](#简介)
  - [评测结果](#评测结果)
  - [训练流程](#训练流程)
    - [RL + OPD 带来了什么？](#rl--opd-带来了什么)
  - [快速上手](#快速上手)
  - [工具调用与 Agent 接入](#工具调用与-agent-接入)
  - [API 平台](#api-平台)
  - [iOS 平台部署](#ios-平台部署)
  - [GitHub Cookbooks 与 Agent Skills](#github-cookbooks-与-agent-skills)
  - [其他支持的框架](#其他支持的框架)
- [🚀 MiniCPM5-2B](#-minicpm5-2b)
- [🚀 MiniCPM5-1B](#-minicpm5-1b)
- [🧪 MiniCPM-SALA](#-minicpm-sala)
- [⚡ MiniCPM4 和 MiniCPM4.1 系列](#-minicpm4-和-minicpm41-系列)
- [历史专题 →](./docs/README-legacy-cn.md)：BitCPM4 量化、MiniCPM4 应用
- [📄 开源协议](#-开源协议) · [🏛 开发机构](#-开发机构) · [📚 工作引用](#-工作引用)

## 📦 模型下载

**当前发布版本：MiniCPM5-15B-A2.5B**

| 模型 | 说明 | 下载 |
| --- | --- | --- |
| **MiniCPM5-15B-A2.5B** | BF16 正式版（经 RL + OPD 后训练） | [Hugging Face](https://huggingface.co/openbmb/MiniCPM5-15B-A2.5B) · [ModelScope](https://www.modelscope.cn/models/OpenBMB/MiniCPM5-15B-A2.5B) |
| **MiniCPM5-15B-A2.5B-SFT** | BF16 SFT 单独 checkpoint（RL / OPD 之前） | [Hugging Face](https://huggingface.co/openbmb/MiniCPM5-15B-A2.5B-SFT) · [ModelScope](https://www.modelscope.cn/models/OpenBMB/MiniCPM5-15B-A2.5B-SFT) |
| **MiniCPM5-15B-A2.5B-Midtrain** | BF16 mid-training checkpoint（SFT 之前） | [Hugging Face](https://huggingface.co/openbmb/MiniCPM5-15B-A2.5B-Midtrain) · [ModelScope](https://www.modelscope.cn/models/OpenBMB/MiniCPM5-15B-A2.5B-Midtrain) |
| **MiniCPM5-15B-A2.5B-Base** | BF16 base checkpoint（仅预训练） | [Hugging Face](https://huggingface.co/openbmb/MiniCPM5-15B-A2.5B-Base) · [ModelScope](https://www.modelscope.cn/models/OpenBMB/MiniCPM5-15B-A2.5B-Base) |
| **MiniCPM5-15B-A2.5B-GGUF** | GGUF，适用于 llama.cpp / Ollama / LM Studio | [Hugging Face](https://huggingface.co/openbmb/MiniCPM5-15B-A2.5B-GGUF) · [ModelScope](https://www.modelscope.cn/models/OpenBMB/MiniCPM5-15B-A2.5B-GGUF) |
| **MiniCPM5-15B-A2.5B-Q3_gud-LCO-GGUF** | Q3_gud 量化的 GGUF 版本，适用于 [llama.cpp-omni](https://github.com/tc-mb/llama.cpp-omni) | [Hugging Face](https://huggingface.co/openbmb/MiniCPM5-15B-A2.5B-Q3_gud-LCO-GGUF) · [ModelScope](https://www.modelscope.cn/models/OpenBMB/MiniCPM5-15B-A2.5B-Q3_gud-LCO-GGUF) |
| **MiniCPM5-15B-A2.5B-Q4_K_M-LCO-GGUF** | Q4_K_M 量化的 GGUF 版本，适用于 [llama.cpp-omni](https://github.com/tc-mb/llama.cpp-omni) | [Hugging Face](https://huggingface.co/openbmb/MiniCPM5-15B-A2.5B-Q4_K_M-LCO-GGUF) · [ModelScope](https://www.modelscope.cn/models/OpenBMB/MiniCPM5-15B-A2.5B-Q4_K_M-LCO-GGUF) |
| **MiniCPM5-15B-A2.5B-MLX** | MLX / 4bit，适用于 Apple Silicon | [Hugging Face](https://huggingface.co/openbmb/MiniCPM5-15B-A2.5B-MLX) · [ModelScope](https://www.modelscope.cn/models/OpenBMB/MiniCPM5-15B-A2.5B-MLX) |
| **MiniCPM5-15B-A2.5B-GPTQ** | GPTQ / 4bit 量化模型 | [Hugging Face](https://huggingface.co/openbmb/MiniCPM5-15B-A2.5B-GPTQ) · [ModelScope](https://www.modelscope.cn/models/OpenBMB/MiniCPM5-15B-A2.5B-GPTQ) |
| **MiniCPM5-15B-A2.5B-DSpark** | DSpark 草稿模型，用于推理加速 | [Hugging Face](https://huggingface.co/openbmb/MiniCPM5-15B-A2.5B-DSpark) · [ModelScope](https://www.modelscope.cn/models/OpenBMB/MiniCPM5-15B-A2.5B-DSpark) |
| **MiniCPM5-15B-A2.5B-DSpark-GGUF** | GGUF 版本的 DSpark 草稿模型 | [Hugging Face](https://huggingface.co/openbmb/MiniCPM5-15B-A2.5B-DSpark-GGUF) · [ModelScope](https://www.modelscope.cn/models/OpenBMB/MiniCPM5-15B-A2.5B-DSpark-GGUF) |
| **MiniCPM5-15B-A2.5B-LiteRT** | MiniCPM5-15B-A2.5B 的 LiteRT-LM 版本 | [Hugging Face](https://huggingface.co/openbmb/MiniCPM5-15B-A2.5B-LiteRT) · [ModelScope](https://www.modelscope.cn/models/OpenBMB/MiniCPM5-15B-A2.5B-LiteRT) |

**MiniCPM5 系列其他模型：**

**MiniCPM5-2B**

| 模型 | 说明 | 下载 |
| --- | --- | --- |
| **MiniCPM5-2B** | BF16 正式版（经 RL + OPD 后训练） | [Hugging Face](https://huggingface.co/openbmb/MiniCPM5-2B) · [ModelScope](https://www.modelscope.cn/models/OpenBMB/MiniCPM5-2B) |
| **MiniCPM5-2B-SFT** | BF16 SFT 单独 checkpoint（RL / OPD 之前） | [Hugging Face](https://huggingface.co/openbmb/MiniCPM5-2B-SFT) · [ModelScope](https://www.modelscope.cn/models/OpenBMB/MiniCPM5-2B-SFT) |
| **MiniCPM5-2B-Midtrain** | BF16 mid-training checkpoint（SFT 之前） | [Hugging Face](https://huggingface.co/openbmb/MiniCPM5-2B-Midtrain) · [ModelScope](https://www.modelscope.cn/models/OpenBMB/MiniCPM5-2B-Midtrain) |
| **MiniCPM5-2B-Base** | BF16 base checkpoint（仅预训练） | [Hugging Face](https://huggingface.co/openbmb/MiniCPM5-2B-Base) · [ModelScope](https://www.modelscope.cn/models/OpenBMB/MiniCPM5-2B-Base) |
| **MiniCPM5-2B-GGUF** | GGUF，适用于 llama.cpp / Ollama / LM Studio | [Hugging Face](https://huggingface.co/openbmb/MiniCPM5-2B-GGUF) · [ModelScope](https://www.modelscope.cn/models/OpenBMB/MiniCPM5-2B-GGUF) |
| **MiniCPM5-2B-MLX** | MLX / 4bit，适用于 Apple Silicon | [Hugging Face](https://huggingface.co/openbmb/MiniCPM5-2B-MLX) · [ModelScope](https://www.modelscope.cn/models/OpenBMB/MiniCPM5-2B-MLX) |
| **MiniCPM5-2B-GPTQ** | GPTQ / 4bit 量化模型 | [Hugging Face](https://huggingface.co/openbmb/MiniCPM5-2B-GPTQ) · [ModelScope](https://www.modelscope.cn/models/OpenBMB/MiniCPM5-2B-GPTQ) |
| **MiniCPM5-2B-DSpark** | DSpark 草稿模型，用于推理加速 | [Hugging Face](https://huggingface.co/openbmb/MiniCPM5-2B-DSpark) · [ModelScope](https://www.modelscope.cn/models/OpenBMB/MiniCPM5-2B-DSpark) |

**MiniCPM5-1B**

| 模型 | 说明 | 下载 |
| --- | --- | --- |
| **MiniCPM5-1B** | BF16 正式版（经 RL + OPD 后训练） | [Hugging Face](https://huggingface.co/openbmb/MiniCPM5-1B) · [ModelScope](https://www.modelscope.cn/models/OpenBMB/MiniCPM5-1B) |
| **MiniCPM5-1B-SFT** | BF16 SFT 单独 checkpoint（RL / OPD 之前） | [Hugging Face](https://huggingface.co/openbmb/MiniCPM5-1B-SFT) · [ModelScope](https://www.modelscope.cn/models/OpenBMB/MiniCPM5-1B-SFT) |
| **MiniCPM5-1B-Base** | BF16 base checkpoint（仅预训练） | [Hugging Face](https://huggingface.co/openbmb/MiniCPM5-1B-Base) · [ModelScope](https://www.modelscope.cn/models/OpenBMB/MiniCPM5-1B-Base) |
| **MiniCPM5-1B-GGUF** | GGUF，适用于 llama.cpp / Ollama / LM Studio | [Hugging Face](https://huggingface.co/openbmb/MiniCPM5-1B-GGUF) · [ModelScope](https://www.modelscope.cn/models/OpenBMB/MiniCPM5-1B-GGUF) |
| **MiniCPM5-1B-MLX** | MLX / 4bit，适用于 Apple Silicon | [Hugging Face](https://huggingface.co/openbmb/MiniCPM5-1B-MLX) · [ModelScope](https://www.modelscope.cn/models/OpenBMB/MiniCPM5-1B-MLX) |

**其他重点版本：**

| HuggingFace | ModelScope |
|---|---|
| [MiniCPM-SALA](https://huggingface.co/openbmb/MiniCPM-SALA) | [MiniCPM-SALA](https://www.modelscope.cn/models/OpenBMB/MiniCPM-SALA) |
| [MiniCPM4.1-8B](https://huggingface.co/openbmb/MiniCPM4.1-8B) | [MiniCPM4.1-8B](https://www.modelscope.cn/models/OpenBMB/MiniCPM4.1-8B) |
| [MiniCPM4-0.5B](https://huggingface.co/openbmb/MiniCPM4-0.5B) | [MiniCPM4-0.5B](https://www.modelscope.cn/models/OpenBMB/MiniCPM4-0.5B) |

<details>
<summary>📋 点击查看早期 MiniCPM 版本：4、BitCPM、应用模型、MiniCPM3 / 2B / 1B</summary>

**早期主力型号：**

| HuggingFace | ModelScope |
|---|---|
| [MiniCPM4-8B](https://huggingface.co/openbmb/MiniCPM4-8B) | [MiniCPM4-8B](https://www.modelscope.cn/models/OpenBMB/MiniCPM4-8B) |

**MiniCPM4.1 量化与投机变体：**

| HuggingFace | ModelScope |
|---|---|
| [MiniCPM4.1-8B-GPTQ](https://huggingface.co/openbmb/MiniCPM4.1-8B-GPTQ) | [MiniCPM4.1-8B-GPTQ](https://www.modelscope.cn/openbmb/MiniCPM4.1-8B-GPTQ) |
| [MiniCPM4.1-8B-AutoAWQ](https://huggingface.co/openbmb/MiniCPM4.1-8B-AutoAWQ) | [MiniCPM4.1-8B-AutoAWQ](https://www.modelscope.cn/openbmb/MiniCPM4.1-8B-AutoAWQ) |
| [MiniCPM-4.1-8B-Marlin](https://huggingface.co/openbmb/MiniCPM-4.1-8B-Marlin) | [MiniCPM-4.1-8B-Marlin](https://www.modelscope.cn/openbmb/MiniCPM-4.1-8B-Marlin) |
| [MiniCPM4.1-8B-GGUF](https://huggingface.co/openbmb/MiniCPM4.1-8B-GGUF) | [MiniCPM4.1-8B-GGUF](https://www.modelscope.cn/openbmb/MiniCPM4.1-8B-GGUF) |
| [MiniCPM4.1-8B-MLX](https://huggingface.co/openbmb/MiniCPM4.1-8B-MLX) | [MiniCPM4.1-8B-MLX](https://www.modelscope.cn/openbmb/MiniCPM4.1-8B-MLX) |
| [MiniCPM4.1-8B-Eagle3](https://huggingface.co/openbmb/MiniCPM4.1-8B-Eagle3) | [MiniCPM4.1-8B-Eagle3](https://www.modelscope.cn/openbmb/MiniCPM4.1-8B-Eagle3) |

**BitCPM4 三值量化 + MiniCPM4 应用：**

| HuggingFace | ModelScope |
|---|---|
| [BitCPM4-1B](https://huggingface.co/openbmb/BitCPM4-1B) | [BitCPM4-1B](https://www.modelscope.cn/models/OpenBMB/BitCPM4-1B) |
| [BitCPM4-0.5B](https://huggingface.co/openbmb/BitCPM4-0.5B) | [BitCPM4-0.5B](https://www.modelscope.cn/models/OpenBMB/BitCPM4-0.5B) |
| [MiniCPM4-Survey](https://huggingface.co/openbmb/MiniCPM4-Survey) | [MiniCPM4-Survey](https://www.modelscope.cn/models/OpenBMB/MiniCPM4-Survey) |
| [MiniCPM4-MCP](https://huggingface.co/openbmb/MiniCPM4-MCP) | [MiniCPM4-MCP](https://www.modelscope.cn/models/OpenBMB/MiniCPM4-MCP) |

**MiniCPM4 Eagle 投机解码、QAT 以及 2025 年之前的发布：**

| HuggingFace | ModelScope |
|---|---|
| [MiniCPM4-8B-Eagle-FRSpec](https://huggingface.co/openbmb/MiniCPM4-8B-Eagle-FRSpec) | [MiniCPM4-8B-Eagle-FRSpec](https://www.modelscope.cn/models/OpenBMB/MiniCPM4-8B-Eagle-FRSpec) |
| [MiniCPM4-8B-Eagle-FRSpec-QAT](https://huggingface.co/openbmb/MiniCPM4-8B-Eagle-FRSpec-QAT) | [MiniCPM4-8B-Eagle-FRSpec-QAT](https://www.modelscope.cn/models/OpenBMB/MiniCPM4-8B-Eagle-FRSpec-QAT) |
| [MiniCPM4-8B-Eagle-vLLM](https://huggingface.co/openbmb/MiniCPM4-8B-Eagle-vLLM) | [MiniCPM4-8B-Eagle-vLLM](https://www.modelscope.cn/models/OpenBMB/MiniCPM4-8B-Eagle-vLLM) |
| [MiniCPM4-8B-marlin-Eagle-vLLM](https://huggingface.co/openbmb/MiniCPM4-8B-marlin-Eagle-vLLM) | [MiniCPM4-8B-marlin-Eagle-vLLM](https://www.modelscope.cn/models/OpenBMB/MiniCPM4-8B-marlin-Eagle-vLLM) |
| [MiniCPM4-0.5B-QAT-Int4-unquantized](https://huggingface.co/openbmb/MiniCPM4-0.5B-QAT-Int4-unquantized) | [MiniCPM4-0.5B-QAT-Int4-unquantized](https://modelscope.cn/models/OpenBMB/MiniCPM4-0.5B-QAT-Int4-unquantized) |
| [MiniCPM4-0.5B-QAT-Int4-GPTQ-format](https://huggingface.co/openbmb/MiniCPM4-0.5B-QAT-Int4-GPTQ-format) | [MiniCPM4-0.5B-QAT-Int4-GPTQ-format](https://modelscope.cn/models/OpenBMB/MiniCPM4-0.5B-QAT-Int4-GPTQ-format) |
| [MiniCPM3-4B](https://huggingface.co/openbmb/MiniCPM3-4B) | [MiniCPM3-4B](https://www.modelscope.cn/models/OpenBMB/MiniCPM3-4B) |
| [MiniCPM-2B-sft](https://huggingface.co/openbmb/MiniCPM-2B-sft-bf16) | [MiniCPM-2B-sft](https://modelscope.cn/models/OpenBMB/miniCPM-bf16) |
| [MiniCPM-2B-dpo](https://huggingface.co/openbmb/MiniCPM-2B-dpo-bf16) | [MiniCPM-2B-dpo](https://modelscope.cn/models/OpenBMB/MiniCPM-2B-dpo-bf16/summary) |
| [MiniCPM-2B-128k](https://huggingface.co/openbmb/MiniCPM-2B-128k) | [MiniCPM-2B-128k](https://modelscope.cn/models/openbmb/MiniCPM-2B-128k/summary) |
| [MiniCPM-MoE-8x2B](https://huggingface.co/openbmb/MiniCPM-MoE-8x2B) | [MiniCPM-MoE-8x2B](https://modelscope.cn/models/OpenBMB/MiniCPM-MoE-8x2B) |
| [MiniCPM-1B](https://huggingface.co/openbmb/MiniCPM-1B-sft-bf16) | [MiniCPM-1B](https://modelscope.cn/models/OpenBMB/MiniCPM-1B-sft-bf16) |
| [MiniCPM-S-1B](https://huggingface.co/openbmb/MiniCPM-S-1B-sft) | [MiniCPM-S-1B](https://modelscope.cn/models/OpenBMB/MiniCPM-S-1B-sft) |

</details>


## 🚀 MiniCPM5-15B-A2.5B


### 简介

MiniCPM5-15B-A2.5B 是稀疏混合专家（MoE）模型，面向原生端侧智能体设计。模型可在手机、PC 等本地设备上运行，在有限资源下提供通用工作、代码开发、工具调用与复杂推理能力；支持混合思考模式和长上下文，能够融入真实的个人工作流，并让数据与执行过程留在用户设备上。

- **类型**：Causal Language Model
- **架构**：`MiniCPM5MoEForCausalLM`
- **参数数量**：总参数量 15B，激活参数 2.5B
- **隐藏维度**：2,048
- **词表大小**：130,560
- **层数**：28
- **门控注意力（Gated Attention）**：
  - **注意力头（GQA）**：32 个 Q heads / 2 个 KV heads
  - **Head Dimension**：128
- **前馈网络**：
  - **Layer 0**：Dense MLP，中间维度 8,192
  - **Layer 1–27**：MoE
    - **路由专家数量**：160
    - **激活专家数量**：**16 Routed + 1 Shared**
    - **专家中间维度**：512
- **上下文长度**：524,288

### 评测结果

在总参数 15B、激活参数 2.5B 的规模下，MiniCPM5-15B-A2.5B 取得了出色的表现，超越 30B 级 MoE 模型与 10B 级 Dense 模型。在全部参与对比的 MoE 模型中，它在 36 项基准中有 22 项排名第一，覆盖通用知识、数学、代码、长文本、工具调用与智能体任务。即便与部分 30B 级 Dense 模型相比，其表现依然具有竞争力，展现出极高的能力密度。

![MiniCPM5-15B-A2.5B 评测对比](./assets/minicpm5/minicpm5-15b-a2.5b/public_leaderboard_cn.png)

复现 IMO 2026 评测所需的代码和运行说明见 [`eval/imo-harness`](./eval/imo-harness/README_cn.md)。

### 训练流程

MiniCPM5-15B-A2.5B 的训练过程是 **[UltraData 分级数据管理体系](https://arxiv.org/pdf/2602.09003)** 的一次实践，覆盖预训练、mid-training 与大规模后训练三个阶段。

**预训练**采用逐级推进的训练配方，包含 stable training 与 decay training，用于建立核心语言能力。随后进入 **mid-training**，进一步强化目标能力并适配目标数据分布。部分训练语料已随模型开源为 [Ultra-FineWeb](https://huggingface.co/datasets/openbmb/Ultra-FineWeb)、[Ultra-FineWeb-L3](https://huggingface.co/datasets/openbmb/Ultra-FineWeb-L3)、[UltraX](https://huggingface.co/datasets/openbmb/UltraX-Preview)、[UltraData-Code](https://huggingface.co/datasets/openbmb/UltraData-Code) 与 [UltraData-Math](https://huggingface.co/datasets/openbmb/UltraData-Math)。

我们进行了大规模后训练，以强化模型的智能体能力与通用能力。我们构造了数百万个包含复杂任务的可交互环境，并使用 JustRL-II 进行稳定的长程强化学习。随后，我们通过大规模多教师在线策略蒸馏（MOPD），把 22 个专家模型的能力整合进同一个发布模型。部分后训练数据已开源为 [UltraData-SFT-2605](https://huggingface.co/datasets/openbmb/UltraData-SFT-2605) 与 [UltraData-SFT-Agent-2609](https://huggingface.co/datasets/openbmb/UltraData-SFT-Agent-2609)。

![MiniCPM5-15B-A2.5B 训练流程](./assets/minicpm5/minicpm5-15b-a2.5b/training_recipe.jpg)

#### RL + OPD 带来了什么？

**RL + OPD** 是 MiniCPM5-15B-A2.5B 后训练中的关键环节。

在 **RL** 阶段，我们使用大规模强化学习 [JustRL II](https://panhaoxuan.notion.site/justrl-ii-small-llms-to-128k-reasoning-with-a-critic-cn)，支持模型在多样化的环境与任务中进行持续探索与策略迭代。针对 Agent、数学、代码和写作等方向，我们训练专用 RL teacher，拓展模型的能力边界。

**OPD** 阶段，我们将 22 个 RL 训练所得到的专家模型合并为统一的通用模型，并结合离线数据生成策略，显著提升了多教师策略蒸馏（MOPD）的训练效率。训练方式上，我们在 response 序列的每个位置分别对学生模型和教师模型的全词表概率分布计算反向 KL 散度作为优势估计值，替代原有的 verification-based advantage；训练数据上，我们的 OPD 直接复用各 RL teacher 训练时 prompt 作为蒸馏数据，无需额外构造语料。

在下图所示的 Agent 基准测试中，RL + OPD 相较于 SFT 基线平均提升 **↑7.85** 分。

![MiniCPM5-15B-A2.5B RL + OPD 增益](./assets/minicpm5/minicpm5-15b-a2.5b/rl_opd_gain.png)

### 快速上手


我们建议在生成时使用以下采样参数组合：

- 通用任务：
  - 思考模式：`temperature=1.0, top_p=0.95, min_p=0.0`。如果遇到重复输出，请尝试：`temperature=1.0, top_p=0.95, min_p=0.0, repetition_penalty=1.05`。
  - 非思考模式：`temperature=0.7, top_p=0.80, top_k=20, min_p=0.0, presence_penalty=1.5, repetition_penalty=1.0`。
- 创意写作任务：
  - 思考模式：`temperature=0.7, top_p=0.95, min_p=0.0, repetition_penalty=1.05`。
  - 非思考模式：`temperature=0.7, top_p=0.80, top_k=20, min_p=0.0, presence_penalty=0.5, repetition_penalty=1.0`。

请注意，不同推理框架对采样参数的支持程度有所差异。

#### vLLM

**安装**：

MiniCPM5-15B-A2.5B 支持直接使用 [vLLM](https://github.com/vllm-project/vllm) 进行推理，请使用包含 [PR #69127](https://github.com/vllm-project/vllm/pull/69127) 和 [PR #69128](https://github.com/vllm-project/vllm/pull/69128) 的最新 main 分支：

```bash
git clone https://github.com/vllm-project/vllm.git
cd vllm
pip install -e .
```

或使用最新的 nightly wheel：

```bash
uv pip install -U vllm --torch-backend=auto --extra-index-url https://wheels.vllm.ai/nightly
```

**标准模式**：以下命令启动一个 OpenAI 兼容的 API 服务，默认上下文长度为 524,288 tokens。若显存不足，可增大 `--tensor-parallel-size` 或减小 `--max-model-len`：

```bash
vllm serve openbmb/MiniCPM5-15B-A2.5B --served-model-name MiniCPM5-15B-A2.5B --port 8000
```

也可以使用 4bit 量化版本 [MiniCPM5-15B-A2.5B-GPTQ](https://huggingface.co/openbmb/MiniCPM5-15B-A2.5B-GPTQ)，只需替换模型路径即可。

**投机采样（DSpark）**：我们同步开源了为 MiniCPM5-15B-A2.5B 训练的 DSpark 草稿模型 [MiniCPM5-15B-A2.5B-DSpark](https://huggingface.co/openbmb/MiniCPM5-15B-A2.5B-DSpark)。在 vLLM 中启用后可加速解码，且不改变目标模型的输出。使用参数 `--speculative-config '{"method":"dspark","model":"openbmb/MiniCPM5-15B-A2.5B-DSpark","num_speculative_tokens":7}'` 启用：

```bash
vllm serve openbmb/MiniCPM5-15B-A2.5B --served-model-name MiniCPM5-15B-A2.5B --port 8000 \
  --speculative-config '{"method":"dspark","model":"openbmb/MiniCPM5-15B-A2.5B-DSpark","num_speculative_tokens":7}'
```

**工具调用模式：** 你可以使用参数 `--enable-auto-tool-choice --tool-call-parser minicpm5 --reasoning-parser qwen3` 启用工具调用。

```bash
vllm serve openbmb/MiniCPM5-15B-A2.5B --served-model-name MiniCPM5-15B-A2.5B --port 8000 \
  --enable-auto-tool-choice --tool-call-parser minicpm5 --reasoning-parser qwen3
```

**请求示例**：

```bash
curl http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "MiniCPM5-15B-A2.5B",
    "messages": [{"role": "user", "content": "你是谁？可以简单介绍一下自己吗？"}],
    "max_tokens": 512, "temperature": 1.0, "top_p": 0.95
  }'
```

工具调用请求和 Agent 接入示例见下方[工具调用与 Agent 接入](#工具调用与-agent-接入)。

#### SGLang

**安装**：

MiniCPM5-15B-A2.5B 支持直接使用 [SGLang](https://github.com/sgl-project/sglang) 进行推理，请使用包含 [PR #52071](https://github.com/sgl-project/sglang/pull/52071) 和 [PR #52072](https://github.com/sgl-project/sglang/pull/52072) 的最新 main 分支：
```bash
git clone https://github.com/sgl-project/sglang.git
cd sglang
pip install -e "python[all]"
```

**标准模式**：以下命令启动一个 OpenAI 兼容的 API 服务，默认上下文长度为 524,288 tokens。若显存不足，可增大 `--tp-size` 或减小 `--context-length`：

```bash
python -m sglang.launch_server --model-path openbmb/MiniCPM5-15B-A2.5B --served-model-name MiniCPM5-15B-A2.5B --port 8000
```

也可以使用 4bit 量化版本 [MiniCPM5-15B-A2.5B-GPTQ](https://huggingface.co/openbmb/MiniCPM5-15B-A2.5B-GPTQ)，只需替换模型路径即可。

**投机采样（DSpark）**：我们同步开源了为 MiniCPM5-15B-A2.5B 训练的 DSpark 草稿模型 [MiniCPM5-15B-A2.5B-DSpark](https://huggingface.co/openbmb/MiniCPM5-15B-A2.5B-DSpark)。在 SGLang 中启用后可加速解码，且不改变目标模型的输出。使用参数 `--speculative-algorithm DSPARK --speculative-draft-model-path openbmb/MiniCPM5-15B-A2.5B-DSpark --speculative-dspark-block-size 7`启用：

```bash
python -m sglang.launch_server --model-path openbmb/MiniCPM5-15B-A2.5B --served-model-name MiniCPM5-15B-A2.5B --port 8000 \
  --speculative-algorithm DSPARK --speculative-draft-model-path openbmb/MiniCPM5-15B-A2.5B-DSpark --speculative-dspark-block-size 7
```

**工具调用模式：** 你可以使用参数 `--tool-call-parser minicpm5 --reasoning-parser qwen3` 启用工具调用。

```bash
python -m sglang.launch_server --model-path openbmb/MiniCPM5-15B-A2.5B --served-model-name MiniCPM5-15B-A2.5B --port 8000 \
  --tool-call-parser minicpm5 --reasoning-parser qwen3
```

**请求示例**：

```bash
curl http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "MiniCPM5-15B-A2.5B",
    "messages": [{"role": "user", "content": "你是谁？可以简单介绍一下自己吗？"}],
    "max_tokens": 512, "temperature": 1.0, "top_p": 0.95
  }'
```

工具调用请求和 Agent 接入示例见下方[工具调用与 Agent 接入](#工具调用与-agent-接入)。

#### Llama.cpp

**安装**：

使用官方 [llama.cpp b12847](https://github.com/ggml-org/llama.cpp/releases/tag/b12847) 或更新版本运行 GGUF 模型。以下命令从官方仓库编译 `llama-server`。

```bash
git clone https://github.com/ggml-org/llama.cpp.git
cd llama.cpp
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=ON
cmake --build build --config Release --target llama-server -j
```

若仅使用 CPU，请去掉 `-DGGML_CUDA=ON`。编译产物位于 `./build/bin/` 下，进入该目录后执行以下命令：

**部署**：以下命令使用 Q4_K_M 量化权重启动一个 OpenAI 兼容的 API 服务：

```bash
./llama-server -m MiniCPM5-15B-A2.5B-Q4_K_M.gguf -a MiniCPM5-15B-A2.5B --port 8080 -ngl 99 -fa on --min-p 0 -c 8192 --jinja
```

其中 `-c 8192` 将上下文长度设为 8192，可根据需要修改。llama.cpp 默认设置 `min_p=0.05`，会丢弃概率低于最高概率 token 5% 的 token。使用 `--min-p 0` 关闭目标模型的 min-p 采样过滤，可一定程度上减少复读的概率。

<details>
<summary>其他权重部署方式</summary>

若显存充足，可将 `-m` 替换为未量化的 `MiniCPM5-15B-A2.5B-BF16.gguf`：

```bash
./llama-server -m MiniCPM5-15B-A2.5B-BF16.gguf -a MiniCPM5-15B-A2.5B --port 8080 -ngl 99 -fa on --min-p 0 -c 8192 --jinja
```

或使用更高精度的量化权重 [MiniCPM5-15B-A2.5B-Q8_0.gguf](https://huggingface.co/openbmb/MiniCPM5-15B-A2.5B-GGUF/blob/main/MiniCPM5-15B-A2.5B-Q8_0.gguf)：

```bash
./llama-server -m MiniCPM5-15B-A2.5B-Q8_0.gguf -a MiniCPM5-15B-A2.5B --port 8080 -ngl 99 -fa on --min-p 0 -c 8192 --jinja
```

</details>

**投机采样（DSpark）**：我们同步开源了 GGUF 版本的 DSpark 草稿模型 [MiniCPM5-15B-A2.5B-DSpark-GGUF](https://huggingface.co/openbmb/MiniCPM5-15B-A2.5B-DSpark-GGUF)。使用以下命令启动：

```bash
./llama-server -m MiniCPM5-15B-A2.5B-Q4_K_M.gguf -a MiniCPM5-15B-A2.5B --port 8080 -ngl 99 -fa on --min-p 0 -c 8192 --jinja \
 -md MiniCPM5-15B-A2.5B-DSpark.gguf --spec-type draft-dspark --spec-draft-n-max 7 --spec-draft-p-min 0 --n-gpu-layers-draft 99
```

其中 `--spec-draft-n-max` 控制每轮投机解码中草稿模型最多预测的 token 数，最大为 7。如果使用量化后的模型，接受率可能降低，此时可适当调低该值（例如 2）以获得更高吞吐。

**请求示例**：

```bash
curl http://localhost:8080/v1/chat/completions \
    -H "Content-Type: application/json" \
    -d '{
        "model": "MiniCPM5-15B-A2.5B",
        "messages": [{"role": "user", "content": "你是谁？可以简单介绍一下自己吗？"}],
        "temperature": 1.0, "top_p": 0.95, "min_p": 0.0, "max_tokens": 512
    }'
```

Llama.cpp 的工具调用模式请参考 [Llama.cpp 指南的工具调用部分](https://github.com/OpenBMB/MiniCPM/blob/main/docs/deployment/minicpm5-15b-a2.5b/llama_cpp.md#tool-calling)。

#### Transformers

```bash
# MiniCPM5 支持已包含在 Transformers 5.25.0 及更新版本中
pip install -U "transformers>=5.25.0" accelerate torch
```

```python
from transformers import AutoModelForCausalLM, AutoTokenizer
model_id = "openbmb/MiniCPM5-15B-A2.5B"
tokenizer = AutoTokenizer.from_pretrained(model_id)
model = AutoModelForCausalLM.from_pretrained(model_id, dtype="auto", device_map="auto")
messages = [{"role": "user", "content": "你是谁？可以简单介绍一下自己吗？"}]
inputs = tokenizer.apply_chat_template(
    messages,
    tokenize=True,
    add_generation_prompt=True,
    enable_thinking=True, # 使用 enable_thinking=False 关闭 think 模式
    return_dict=True,
    return_tensors="pt",
).to(model.device)
outputs = model.generate(**inputs, max_new_tokens=512)
print(tokenizer.decode(outputs[0][inputs["input_ids"].shape[-1]:], skip_special_tokens=True))
```

### 工具调用与 Agent 接入

MiniCPM5-15B-A2.5B 原生支持思考模式（Thinking Mode）、单轮并行多工具调用与多轮复杂 Agent 任务。

#### 快速示例（默认开启思考 / 关闭思考）

> **注意**：
>
> - 本模型默认**开启思考模式**（生成 `<think>...</think>` 后输出工具调用或正文）。如需关闭思考以降低延迟，请显式传入 `enable_thinking: false`（Chat Completions 传 `chat_template_kwargs: {"enable_thinking": false}`，Responses 传 `reasoning: {"effort": "none"}`，Anthropic Messages 传 `thinking: {"type": "disabled"}`）。
> - 当前 `chat_template.jinja`**不会丢弃历史思考**。在多步工具调用与 Agent 轨迹中，**强烈建议将历史思考（`reasoning_content` / `reasoning` / `thinking`）随历史消息一并回传**，以保持推理连贯性并最大化 Prefix KV Cache 命中率。

```python
from openai import OpenAI

client = OpenAI(base_url="http://localhost:8000/v1", api_key="EMPTY")

tools = [{
    "type": "function",
    "function": {
        "name": "get_weather",
        "description": "Get current weather for a city.",
        "parameters": {
            "type": "object",
            "properties": {
                "city": {"type": "string", "description": "City name"},
                "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]},
            },
            "required": ["city"],
        },
    },
}]

resp = client.chat.completions.create(
    model="MiniCPM5-15B-A2.5B",
    messages=[{"role": "user", "content": "请同时帮我查询北京和上海今天的天气（摄氏度）。"}],
    tools=tools,
    temperature=1.0, top_p=0.95,
    max_tokens=2048,
    # 如需关闭思考模式，取消下一行注释：
    # extra_body={"chat_template_kwargs": {"enable_thinking": False}},
)
print(resp.choices[0].message.tool_calls)
```

#### Agent Harness 接入

已验证可通过开源管理工具 [**CC Switch**](https://github.com/farion1231/cc-switch) 便捷接入以下主流 Agent Harness：

- **Claude Code**（Anthropic Messages 协议）

- **Codex CLI / Desktop**（OpenAI Responses 协议，支持 `namespace` 多 Agent 工具透传）

- **DeepSeek Harness**（支持 OpenAI Chat Completions / Responses / Anthropic Messages 三协议）

- **腾讯 WorkBuddy**（OpenAI Chat Completions 协议）

👉 完整的请求/参数/返回/错误格式规范、多轮并行调用与历史思考保留机制、`transformers` 本地适配、各 Harness 详细接入步骤与常见问题，请参阅 [工具调用完整指南](https://github.com/OpenBMB/MiniCPM/blob/main/docs/deployment/minicpm5-15b-a2.5b/tool_usage.md)。

### API 平台

MiniCPM5-15B-A2.5B 也已上线 [MiniCPM 端侧开源模型开放平台](https://platform.modelbest.cn/)。该平台提供 MiniCPM 系列端侧开源模型的在线体验与云端 API 服务，覆盖文本、多模态、语音合成、实时通话与文档解析等模型，并兼容 OpenAI 接口规范。

在控制台创建 API Key 后，将 Base URL 设为 `https://api.modelbest.cn/v1`、模型名填 `MiniCPM5-15B-A2.5B`，并填写你的 API Key，就可以直接调用。API Key 申请与完整调用说明见 [API 文档](https://platform.modelbest.cn/console/docs)。

遇到问题或有建议，欢迎到 [Discord](https://discord.gg/3cGQn9b3YM) 或 [飞书群](https://applink.feishu.cn/client/chat/chatter/add_by_link?link_token=559o65ab-9086-442a-96c9-cf382e80b22d) 反馈。

### iOS 平台部署

MiniCPM5-15B-A2.5B 可以通过 MiniCPM-V-Apps 在 iOS 平台运行：

1. 通过 TestFlight 安装 [MiniCPM-V-Apps](https://testflight.apple.com/join/yNKyFZwW)。

2. 在模型列表中选择 MiniCPM5-15B-A2.5B 并下载。

为了在iOS设备上以较快的速度运行，我们推荐使用量化版本：[`MiniCPM5-15B-A2.5B-Q3_gud-LCO-GGUF`](https://huggingface.co/openbmb/MiniCPM5-15B-A2.5B-Q3_gud-LCO-GGUF)。
App 与源码见 [MiniCPM-V-Apps 仓库](https://github.com/OpenBMB/MiniCPM-V-Apps)。具体的安装步骤与常见问题见 [在 iOS 平台使用 MiniCPM5-15B-A2.5B](https://github.com/OpenBMB/MiniCPM/blob/main/docs/deployment/minicpm5-15b-a2.5b/minicpm5_on_ios.md)。

### GitHub Cookbooks 与 Agent Skills

MiniCPM5-15B-A2.5B 采用 MiniCPM5 MoE 架构（`MiniCPM5MoEForCausalLM`），已原生支持 Hugging Face Transformers（`minicpm5_moe`），无需 `trust_remote_code`；逐步部署与微调说明见下方 GitHub cookbooks；Agent Skills 以 GitHub 资源形式提供，供 Cursor、Claude Code 等 coding agent 按流程完成部署与验证。

#### 部署

| 后端            | 模型格式 / 适用场景                                           | Cookbook                                                                                                           | Agent Skill                                                                                                     |
| --------------- | ------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------ | --------------------------------------------------------------------------------------------------------------- |
| HF Transformers | BF16 / FP16，本地 Python 推理，GPU + CPU                      | [transformers.md](https://github.com/OpenBMB/MiniCPM/blob/main/docs/deployment/minicpm5-15b-a2.5b/transformers.md) | [SKILL.md](https://github.com/OpenBMB/MiniCPM/blob/main/skills/minicpm5-15b-a2p5b-deploy-transformers/SKILL.md) |
| vLLM            | BF16 / FP16 OpenAI server                                     | [vllm.md](https://github.com/OpenBMB/MiniCPM/blob/main/docs/deployment/minicpm5-15b-a2.5b/vllm.md)                 | [SKILL.md](https://github.com/OpenBMB/MiniCPM/blob/main/skills/minicpm5-15b-a2p5b-deploy-vllm/SKILL.md)         |
| SGLang          | BF16 / FP16 OpenAI server，推荐用于 tool calling              | [sglang.md](https://github.com/OpenBMB/MiniCPM/blob/main/docs/deployment/minicpm5-15b-a2.5b/sglang.md)             | [SKILL.md](https://github.com/OpenBMB/MiniCPM/blob/main/skills/minicpm5-15b-a2p5b-deploy-sglang/SKILL.md)       |
| llama.cpp       | GGUF，CPU/GPU 本地推理                                        | [llama_cpp.md](https://github.com/OpenBMB/MiniCPM/blob/main/docs/deployment/minicpm5-15b-a2.5b/llama_cpp.md)       | [SKILL.md](https://github.com/OpenBMB/MiniCPM/blob/main/skills/minicpm5-15b-a2p5b-deploy-llama-cpp/SKILL.md)    |
| Ollama          | GGUF，本地端侧运行                                            | [ollama.md](https://github.com/OpenBMB/MiniCPM/blob/main/docs/deployment/minicpm5-15b-a2.5b/ollama.md)             | [SKILL.md](https://github.com/OpenBMB/MiniCPM/blob/main/skills/minicpm5-15b-a2p5b-deploy-ollama/SKILL.md)       |
| LM Studio       | GGUF，Mac 桌面应用与 OpenAI server                            | [lmstudio.md](https://github.com/OpenBMB/MiniCPM/blob/main/docs/deployment/minicpm5-15b-a2.5b/lmstudio.md)         | [SKILL.md](https://github.com/OpenBMB/MiniCPM/blob/main/skills/minicpm5-15b-a2p5b-deploy-lmstudio/SKILL.md)     |
| MLX             | MLX / 4bit，Apple Silicon 本地推理                            | [mlx.md](https://github.com/OpenBMB/MiniCPM/blob/main/docs/deployment/minicpm5-15b-a2.5b/mlx.md)                   | [SKILL.md](https://github.com/OpenBMB/MiniCPM/blob/main/skills/minicpm5-15b-a2p5b-deploy-mlx/SKILL.md)          |
| vLLM Ascend     | BF16 / FP16 OpenAI server                                     | [vllm_ascend.md](https://github.com/OpenBMB/MiniCPM/blob/main/docs/deployment/minicpm5-15b-a2.5b/vllm_ascend.md)   | [SKILL.md](https://github.com/OpenBMB/MiniCPM/blob/main/skills/minicpm5-15b-a2p5b-deploy-vllm-ascend/SKILL.md)  |
| LiteRT-LM       | `.litertlm` 端侧运行时：桌面 / server，CPU + GPU | [litert.md](https://github.com/OpenBMB/MiniCPM/blob/main/docs/deployment/minicpm5-15b-a2.5b/litert.md)             | [SKILL.md](https://github.com/OpenBMB/MiniCPM/blob/main/skills/minicpm5-15b-a2p5b-deploy-litert/SKILL.md)       |

#### 微调

| 框架          | 适用场景        | Cookbook                                                                                                         | Agent Skill                                                                                                       |
| ------------- | --------------- | ---------------------------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------- |
| TRL + PEFT    | LoRA / SFT 微调 | [trl.md](https://github.com/OpenBMB/MiniCPM/blob/main/docs/finetune/minicpm5-15b-a2.5b/trl.md)                   | [SKILL.md](https://github.com/OpenBMB/MiniCPM/blob/main/skills/minicpm5-15b-a2p5b-finetune-trl/SKILL.md)          |
| LLaMA-Factory | 微调            | [llamafactory.md](https://github.com/OpenBMB/MiniCPM/blob/main/docs/finetune/minicpm5-15b-a2.5b/llamafactory.md) | [SKILL.md](https://github.com/OpenBMB/MiniCPM/blob/main/skills/minicpm5-15b-a2p5b-finetune-llamafactory/SKILL.md) |
| ms-swift      | 微调            | [ms_swift.md](https://github.com/OpenBMB/MiniCPM/blob/main/docs/finetune/minicpm5-15b-a2.5b/ms_swift.md)         | [SKILL.md](https://github.com/OpenBMB/MiniCPM/blob/main/skills/minicpm5-15b-a2p5b-finetune-ms-swift/SKILL.md)     |
| unsloth       | 微调            | [unsloth.md](https://github.com/OpenBMB/MiniCPM/blob/main/docs/finetune/minicpm5-15b-a2.5b/unsloth.md)           | [SKILL.md](https://github.com/OpenBMB/MiniCPM/blob/main/skills/minicpm5-15b-a2p5b-finetune-unsloth/SKILL.md)      |

#### 其他支持的框架

除上文列出的部署与微调框架外，MiniCPM5-15B-A2.5B 也支持通过 FlagOS 进行多芯片部署，包括面向**平头哥（T-Head）、NVIDIA、华为昇腾、海光、昆仑芯、沐曦、摩尔线程和天数智芯的 BF16 版本**，以及面向 **ARM CPU 的 W4A8 版本**。

##### FlagOS 介绍

FlagOS 是一套完全开源的系统软件栈，旨在打通「模型-系统-芯片」三层，构建开放协作的技术生态。它支持在多种 AI 加速芯片上实现「一次开发，跨芯运行」，释放硬件计算潜力，消除不同厂商软件栈之间的生态割裂，大幅降低 AI 应用的迁移与维护成本。FlagOS 的使命是推动 AI 计算的开放，降低全球范围内 AI 使用与创新的门槛。

官网：[flagos.io](https://flagos.io/) · 开发者文档：[docs.flagos.io](https://docs.flagos.io/zh-cn/latest/)

<details>
<summary>FlagOS 多芯片支持与使用方式</summary>

##### FlagOS 多芯片支持与下载

FlagRelease 提供跨 AI 芯片架构的模型迁移、适配、评测与发布工具。请根据目标硬件，在下表中选择对应版本。

| 芯片 / 平台      | 精度 | MiniCPM5-15B-A2.5B                                                                                                                                                                            |
| ---------------- | ---- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| 平头哥（T-Head） | BF16 | [ModelScope](https://modelscope.cn/models/FlagRelease/MiniCPM5-15B-A2.5B-BF16-zhenwu-FlagOS) / [Hugging Face](https://huggingface.co/FlagRelease/MiniCPM5-15B-A2.5B-BF16-zhenwu-FlagOS)       |
| NVIDIA           | BF16 | [ModelScope](https://modelscope.cn/models/FlagRelease/MiniCPM5-15B-A2.5B-BF16-nvidia-FlagOS) / [Hugging Face](https://huggingface.co/FlagRelease/MiniCPM5-15B-A2.5B-BF16-nvidia-FlagOS)       |
| 华为昇腾         | BF16 | [ModelScope](https://modelscope.cn/models/FlagRelease/MiniCPM5-15B-A2.5B-BF16-ascend-FlagOS) / [Hugging Face](https://huggingface.co/FlagRelease/MiniCPM5-15B-A2.5B-BF16-ascend-FlagOS)       |
| 海光             | BF16 | [ModelScope](https://modelscope.cn/models/FlagRelease/MiniCPM5-15B-A2.5B-BF16-hygon-FlagOS) / [Hugging Face](https://huggingface.co/FlagRelease/MiniCPM5-15B-A2.5B-BF16-hygon-FlagOS)         |
| 昆仑芯           | BF16 | [ModelScope](https://modelscope.cn/models/FlagRelease/MiniCPM5-15B-A2.5B-BF16-kunlunxin-FlagOS) / [Hugging Face](https://huggingface.co/FlagRelease/MiniCPM5-15B-A2.5B-BF16-kunlunxin-FlagOS) |
| 沐曦             | BF16 | [ModelScope](https://modelscope.cn/models/FlagRelease/MiniCPM5-15B-A2.5B-BF16-metax-FlagOS) / [Hugging Face](https://huggingface.co/FlagRelease/MiniCPM5-15B-A2.5B-BF16-metax-FlagOS)         |
| 摩尔线程         | BF16 | [ModelScope](https://modelscope.cn/models/FlagRelease/MiniCPM5-15B-A2.5B-BF16-mthreads-FlagOS) / [Hugging Face](https://huggingface.co/FlagRelease/MiniCPM5-15B-A2.5B-BF16-mthreads-FlagOS)   |
| 天数智芯         | BF16 | [ModelScope](https://modelscope.cn/models/FlagRelease/MiniCPM5-15B-A2.5B-BF16-iluvatar-FlagOS) / [Hugging Face](https://huggingface.co/FlagRelease/MiniCPM5-15B-A2.5B-BF16-iluvatar-FlagOS)   |
| ARM CPU          | W4A8 | [ModelScope](https://modelscope.cn/models/FlagRelease/MiniCPM5-15B-A2.5B-W4A8-arm-FlagOS) / [Hugging Face](https://huggingface.co/FlagRelease/MiniCPM5-15B-A2.5B-W4A8-arm-FlagOS)             |

ARM W4A8 版本有独立的部署流程，支持的设备、操作系统与推理命令请参考其 model card。

##### FlagOS 安装与使用

请先按所选平台 model card 的要求准备驱动与运行环境，并下载对应的模型文件。以下示例下载 **T-Head BF16 版本**：

```bash
python -m pip install --upgrade huggingface_hub
hf download FlagRelease/MiniCPM5-15B-A2.5B-BF16-zhenwu-FlagOS \
  --local-dir ./models/MiniCPM5-15B-A2.5B-BF16-zhenwu-FlagOS
```

其他平台请使用上表中对应的仓库。模型文件也可通过 ModelScope 获取。

**方式一：使用 FlagRelease 镜像**

如果所选 model card 提供了容器镜像：

1. 拉取对应平台指定的镜像。
2. 按要求配置设备映射和模型目录挂载，启动容器。
3. 按 model card 中的命令与硬件配置运行推理示例或启动服务。

**方式二：从源码安装**

源码部署时，请使用所选 model card 指定的推理框架及各组件版本。FlagOS 提供了推理插件的安装指南：

- **vLLM-plugin-FL**：[GitHub](https://github.com/flagos-ai/vllm-plugin-FL/blob/main/README.md)
- **SGLang-plugin-FL**：[GitHub](https://github.com/flagos-ai/sglang-plugin-FL/blob/main/README.md)

以下为 **T-Head + vLLM-plugin-FL** 的安装步骤。请先准备兼容的 PyTorch 版本与所需构建工具，再将 `MINICPM5_VLLM_REF`、`MINICPM5_PLUGIN_REF` 和 `MINICPM5_GEMS_REF` 设置为 T-Head model card 中指定的 tag 或 commit ID。

```bash
: "${MINICPM5_VLLM_REF:?Set the vLLM revision required by the model card}"
: "${MINICPM5_PLUGIN_REF:?Set the vLLM-plugin-FL revision required by the model card}"
: "${MINICPM5_GEMS_REF:?Set the FlagGems revision required by the model card}"

# 1. 安装 T-Head 后端的 vLLM。
git clone https://github.com/vllm-project/vllm.git
cd vllm
git checkout "$MINICPM5_VLLM_REF"
VLLM_TARGET_DEVICE=empty python -m pip install -v --no-build-isolation --no-deps .
cd ..

# 2. 安装 vLLM-plugin-FL。
git clone https://github.com/flagos-ai/vllm-plugin-FL.git
cd vllm-plugin-FL
git checkout "$MINICPM5_PLUGIN_REF"
python -m pip install --no-build-isolation -e .
cd ..

# 3. 安装 FlagGems。
git clone https://github.com/flagos-ai/FlagGems.git
cd FlagGems
git checkout "$MINICPM5_GEMS_REF"
python -m pip install --no-build-isolation -e .
cd ..
```

请根据平台需要安装 [FlagTree 编译器](https://github.com/flagos-ai/FlagTree) 和 [FlagCX 通信库](https://github.com/flagos-ai/FlagCX)。运行推理前，请先应用模型所需的补丁与环境配置。

**运行推理**

以下文本生成示例使用已下载的 BF16 模型文件，运行在已配置好、支持 MiniCPM5-15B-A2.5B 的 **T-Head vLLM-plugin-FL 环境**中。将其保存为 `inference.py`，并根据硬件与 model card 的要求，在 `LLM` 调用中设置 `tensor_parallel_size` 等运行参数。

```python
from vllm import LLM, SamplingParams


if __name__ == "__main__":
    prompts = ["Explain why the sky appears blue."]
    sampling_params = SamplingParams(max_tokens=512, temperature=0.0)

    llm = LLM(
        model="./models/MiniCPM5-15B-A2.5B-BF16-zhenwu-FlagOS",
        trust_remote_code=True,
    )
    outputs = llm.generate(prompts, sampling_params)
    for output in outputs:
        print(f"Prompt: {output.prompt!r}")
        print(f"Generated: {output.outputs[0].text!r}")
```

```bash
VLLM_PLUGINS=fl python inference.py
```

</details>


## 🚀 MiniCPM5-2B

> MiniCPM5-2B 是 MiniCPM5 系列的第二个模型，它面向本地助手、coding agent、工具调用流程以及需要紧凑模型的推理场景，在较小部署成本下提供原生长上下文能力。

<details>
<summary> 点击展开：亮点、简介、评测、推理 </summary>

### 亮点

我们正式发布 **MiniCPM5-2B**，这是继 [MiniCPM5-1B](https://huggingface.co/openbmb/MiniCPM5-1B) 之后 **MiniCPM5** 系列的第二个模型。它是一款面向端侧、本地部署和资源受限场景的 2B 稠密 Transformer，能够达到同尺寸开源模型 SOTA 水平。

🏆 **同尺寸开源模型 SOTA**：与同尺寸优秀开源模型相比，MiniCPM5-2B 在该对比范围内达到 SOTA 水平，整体表现可与 4B 级模型竞争，并在代码、数学、长文本、工具调用和 Agent 任务上展现出明显优势。

![MiniCPM5-2B 各领域能力对比](./assets/minicpm5/minicpm5_2b_public_leaderboard_radar_cn.png)

📂 **开放高质量数据**：与模型一同开源其背后的高质量训练数据，均属于 [UltraData](https://openbmb.cn/ultradata/) 数据体系：[UltraX](https://huggingface.co/datasets/openbmb/UltraX-Preview)，高质量网页预训练数据集；[UltraData-Code](https://huggingface.co/datasets/openbmb/UltraData-Code)，L0–L3 分级代码治理，推动代码能力显著跃升；[UltraData-SFT-Agent-2609](https://huggingface.co/datasets/openbmb/UltraData-SFT-Agent-2609)，50 万 Agent 训练样本，赋能端侧 Agent 综合能力提升；[UltraData-RL-2609](https://huggingface.co/datasets/openbmb/UltraData-RL-2609)，超 8 万条高质量 RL 训练样本，覆盖数学、代码、通用知识与长文本推理。

### 简介

MiniCPM5-2B 是 MiniCPM5 系列的第二个模型，将 MiniCPM5-1B 的训练方案扩展到 2B 参数规模，为愿意以更大体积换取更强能力的用户提供选择。它面向本地助手、coding agent、工具调用流程以及需要紧凑模型的推理场景，在较小部署成本下提供原生长上下文能力。

| | |
|---|---|
| **架构** | 标准 `LlamaForCausalLM` |
| **参数量** | 2,516,756,480（非 Embedding：1,981,982,720） |
| **层数** | 42 |
| **注意力头（GQA）** | Q 16 / KV 2 |
| **上下文长度** | 131,072 |

### 评测结果

我们选取 **LFM2.5-2.6B**、**Qwen3.5-2B**、**Gemma-4-E2B-it** 等同尺寸开源模型进行横向比较，并同时列出 **Qwen3.5-4B**、**granite-4.2-3B**、**Nemotron-3-Nano-4B**、**Gemma-4-E4B-it**、**LFM2.5-8B-A1B** 等更大规模模型作为参考。

在这组对比中，MiniCPM5-2B 达到同尺寸开源模型 SOTA 水平（平均分 53.9 ），也超过了参与对比的全部更大规模模型（最高 51.1）。其优势主要体现在代码推理、数学推理、长文本、工具调用与多个智能体任务上。

![MiniCPM5-2B 公开评测结果](./assets/minicpm5/minicpm5_2b_public_leaderboard_cn.png)

### 训练流程

MiniCPM5-2B 的训练过程是 **[UltraData 分级数据管理体系](https://arxiv.org/pdf/2602.09003)** 的一次完整实践，覆盖 base training、mid-training 与后训练三个阶段。

**Base training** 采用逐级推进的训练配方，包含 stable training 与 decay training，用于建立基础语言能力与训练稳定性。随后进入 **mid-training**，进一步强化目标能力并适配数据分布。训练语料来自我们同步开源的 [Ultra-FineWeb](https://huggingface.co/datasets/openbmb/Ultra-FineWeb)、[Ultra-FineWeb-L3](https://huggingface.co/datasets/openbmb/Ultra-FineWeb-L3)、[UltraX](https://huggingface.co/datasets/openbmb/UltraX-Preview)、[UltraData-Code](https://huggingface.co/datasets/openbmb/UltraData-Code) 与 [UltraData-Math](https://huggingface.co/datasets/openbmb/UltraData-Math)。

**后训练阶段**分为 **SFT**、**RL** 与 **OPD** 三步。我们先使用 **400B tokens deep-thinking SFT** 建立深度思考和通用对话能力，相关 SFT 数据已同步开源为 [UltraData-SFT-2605](https://huggingface.co/datasets/openbmb/UltraData-SFT-2605)与[UltraData-SFT-Agent-2609](https://huggingface.co/datasets/openbmb/UltraData-SFT-Agent-2609)。随后针对数学、代码、Agent 和写作等方向训练专用 **RL teacher**（相关数据已同步开源为[UltraData-RL-2609](https://huggingface.co/datasets/openbmb/UltraData-RL-2609)），并通过 **On-Policy Distillation (OPD)** 将这些 teacher 的能力蒸馏回同一个发布模型。

![MiniCPM5-2B 训练流程](assets/minicpm5/minicpm5_2b_training_recipe.jpg)

#### RL + OPD 带来了什么？

**RL + OPD** 是 MiniCPM5-2B 后训练中的关键环节。**RL** 阶段，使用了 [JustRL II](https://panhaoxuan.notion.site/justrl-ii-small-llms-to-128k-reasoning-with-a-critic-cn) 阐述的 critic-based 算法，大幅提升训练稳定性，并在多个领域取得了显著的收益。在下面列出的基准中，RL + OPD 在推理与通用能力上平均提升 **↑ 10.96 分**，Agent 能力平均提升 **↑ 6.96 分**。


**OPD** 阶段对 16 个 RL 训练所得到的专家模型（含 5 个 agentic 专家模型）实现了能力合并。训练方式上，我们在 response 序列的每个位置分别对学生模型和教师模型 logits 计算全词表的反向 KL 散度作为优势估计值，替代原有的 verification-based advantage；训练数据上，我们的 OPD 直接复用各 RL teacher 训练时 prompt 作为蒸馏数据，无需额外构造语料。

![MiniCPM5-2B RL + OPD 增益](assets/minicpm5/minicpm5_2b_rl_opd_score_gains.png)

### 快速上手

我们建议在生成时使用以下采样参数组合：`temperature=1.0, top_p=0.95, min_p=0.0`。

如果遇到重复输出，请尝试：`temperature=1.0, top_p=0.95, min_p=0.0, repetition_penalty=1.05`。

请注意，不同推理框架对采样参数的支持程度有所差异。

#### vLLM

```bash
pip install "vllm>=0.21"
vllm serve openbmb/MiniCPM5-2B --port 8000
```

```bash
curl http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "openbmb/MiniCPM5-2B",
    "messages": [{"role": "user", "content": "你是谁？可以简单介绍一下自己吗？"}],
    "max_tokens": 128,
    "temperature": 1.0, "top_p": 0.95
  }'
```

#### SGLang

```bash
pip install "sglang[srt]>=0.5.16"
python -m sglang.launch_server --model-path openbmb/MiniCPM5-2B --port 30000
```

```bash
curl http://localhost:30000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "openbmb/MiniCPM5-2B",
    "messages": [{"role": "user", "content": "你是谁？可以简单介绍一下自己吗？"}],
    "max_tokens": 128,
    "temperature": 1.0, "top_p": 0.95
  }'
```

**投机采样（DSpark）**：我们同步开源了为 MiniCPM5-2B 训练的 DSpark 草稿模型 [MiniCPM5-2B-DSpark](https://huggingface.co/openbmb/MiniCPM5-2B-DSpark)。在 SGLang 中启用后可加速解码，且不改变目标模型的输出：

```bash
python -m sglang.launch_server \
  --model-path openbmb/MiniCPM5-2B \
  --trust-remote-code \
  --speculative-algorithm DSPARK \
  --speculative-draft-model-path openbmb/MiniCPM5-2B-DSpark \
  --speculative-dspark-block-size 7 \
  --port 30000
```

#### Llama.cpp

```bash
llama-server -m MiniCPM5-2B-F16.gguf -a MiniCPM5-2B --port 8080 -ngl 99 -c 8192 --jinja
```

在这个例子里 `-c 8192` 设置了上下文长度为 8192，可以根据需要修改上下文长度。

```bash
curl http://localhost:8080/v1/chat/completions \
    -H "Content-Type: application/json" \
    -d '{
        "model": "MiniCPM5-2B",
        "messages": [{"role": "user", "content": "1+1=?"}],
        "temperature": 1.0, "top_p": 0.95, "min_p": 0.0, "max_tokens": 256
    }'
```

llama.cpp 默认设置 `min_p=0.05`，会过滤掉概率低于最高概率 token 5% 的 token。这种过滤反而可能引发重复——它恰恰过滤掉了模型摆脱重复循环所需的那些 token。我们明确将 `min_p` 设为 `0.0` 以禁用该过滤。

#### Transformers

```bash
pip install -U "transformers>=5.6" accelerate torch
```

```python
from transformers import AutoModelForCausalLM, AutoTokenizer
model_id = "openbmb/MiniCPM5-2B"
tokenizer = AutoTokenizer.from_pretrained(model_id)
model = AutoModelForCausalLM.from_pretrained(
    model_id,
    torch_dtype="auto",
    device_map="auto",
)
messages = [{"role": "user", "content": "你是谁？可以简单介绍一下自己吗？"}]
inputs = tokenizer.apply_chat_template(
    messages,
    tokenize=True,
    add_generation_prompt=True,
    enable_thinking=True,
    return_dict=True,
    return_tensors="pt",
).to(model.device)
outputs = model.generate(**inputs, max_new_tokens=128)
print(tokenizer.decode(outputs[0][inputs["input_ids"].shape[-1]:], skip_special_tokens=True))
```

### 工具调用

工具调用**推荐使用 SGLang**。MiniCPM5-2B 以 XML 格式产出工具调用，SGLang 内置的 `minicpm5` parser 会自动将其转换为 OpenAI 兼容的 `tool_calls` 字段。

```bash
python -m sglang.launch_server --model-path openbmb/MiniCPM5-2B --port 30000 \
    --tool-call-parser minicpm5      # 或：--tool-call-parser auto
```

### GitHub Cookbooks 与 Agent Skills

MiniCPM5-2B 使用**标准** `LlamaForCausalLM` **架构**，主流推理引擎可直接加载，**无需自定义算子，也无模型代码 fork**。逐步部署和微调说明请参考下方 GitHub cookbooks；Agent Skills 作为 GitHub 资源提供给使用 Cursor / Claude Code 类 coding agent 的用户。

#### 部署

| 后端           | 模型格式 / 适用场景                                 | Cookbook                                                                                        | Agent Skill                                                                                                               |
| ------------ | ------------------------------------------- | ----------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------- |
| Transformers | BF16 / FP16，本地 Python 推理，GPU + CPU          | [transformers.md](https://github.com/OpenBMB/MiniCPM/blob/main/docs/deployment/transformers.md) | [minicpm5-deploy-transformers](https://github.com/OpenBMB/MiniCPM/blob/main/skills/minicpm5-deploy-transformers/SKILL.md) |
| vLLM         | BF16 / FP16 OpenAI server                   | [vllm.md](https://github.com/OpenBMB/MiniCPM/blob/main/docs/deployment/vllm.md)                 | [minicpm5-deploy-vllm](https://github.com/OpenBMB/MiniCPM/blob/main/skills/minicpm5-deploy-vllm/SKILL.md)                 |
| SGLang       | BF16 / FP16 OpenAI server，推荐用于 tool calling | [sglang.md](https://github.com/OpenBMB/MiniCPM/blob/main/docs/deployment/sglang.md)             | [minicpm5-deploy-sglang](https://github.com/OpenBMB/MiniCPM/blob/main/skills/minicpm5-deploy-sglang/SKILL.md)             |
| llama.cpp    | GGUF，CPU/GPU 本地推理                           | [llama_cpp.md](https://github.com/OpenBMB/MiniCPM/blob/main/docs/deployment/llama_cpp.md)       | [minicpm5-deploy-llama-cpp](https://github.com/OpenBMB/MiniCPM/blob/main/skills/minicpm5-deploy-llama-cpp/SKILL.md)       |
| Ollama       | GGUF，本地端侧运行                                 | [ollama.md](https://github.com/OpenBMB/MiniCPM/blob/main/docs/deployment/ollama.md)             | [minicpm5-deploy-ollama](https://github.com/OpenBMB/MiniCPM/blob/main/skills/minicpm5-deploy-ollama/SKILL.md)             |
| LM Studio    | GGUF，Mac 桌面应用与 OpenAI server                | [lmstudio.md](https://github.com/OpenBMB/MiniCPM/blob/main/docs/deployment/lmstudio.md)         | [minicpm5-deploy-lmstudio](https://github.com/OpenBMB/MiniCPM/blob/main/skills/minicpm5-deploy-lmstudio/SKILL.md)         |
| MLX          | MLX / 4bit，Apple Silicon 本地推理               | [mlx.md](https://github.com/OpenBMB/MiniCPM/blob/main/docs/deployment/mlx.md)                   | [minicpm5-deploy-mlx](https://github.com/OpenBMB/MiniCPM/blob/main/skills/minicpm5-deploy-mlx/SKILL.md)                   |
| ArcLight     | GGUF 本地端侧 / CPU / 桌面 / 服务器                  | [arclight.md](https://github.com/OpenBMB/MiniCPM/blob/main/docs/deployment/arclight.md)         | [minicpm5-deploy-arclight](https://github.com/OpenBMB/MiniCPM/blob/main/skills/minicpm5-deploy-arclight/SKILL.md)         |
| LiteRT-LM    | `.litertlm` 端侧运行时：Android / iOS / 桌面 / IoT，CPU + GPU | [litert.md](https://github.com/OpenBMB/MiniCPM/blob/main/docs/deployment/litert.md)             | [minicpm5-deploy-litert](https://github.com/OpenBMB/MiniCPM/blob/main/skills/minicpm5-deploy-litert/SKILL.md)             |
| vLLM Ascend         | BF16 / FP16 OpenAI server                   | [vllm_ascend.md](https://github.com/OpenBMB/MiniCPM/blob/main/docs/deployment/vllm_ascend.md)                 | [minicpm5-deploy-vllm-ascend](https://github.com/OpenBMB/MiniCPM/blob/main/skills/minicpm5-deploy-vllm-ascend/SKILL.md)  | 

#### 微调

| 框架            | 适用场景          | Cookbook                                                                                      | Agent Skill                                                                                                                   |
| ------------- | ------------- | --------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------- |
| TRL + PEFT    | LoRA / SFT 微调 | [trl.md](https://github.com/OpenBMB/MiniCPM/blob/main/docs/finetune/trl.md)                   | [minicpm5-finetune-trl](https://github.com/OpenBMB/MiniCPM/blob/main/skills/minicpm5-finetune-trl/SKILL.md)                   |
| LLaMA-Factory | 微调            | [llamafactory.md](https://github.com/OpenBMB/MiniCPM/blob/main/docs/finetune/llamafactory.md) | [minicpm5-finetune-llamafactory](https://github.com/OpenBMB/MiniCPM/blob/main/skills/minicpm5-finetune-llamafactory/SKILL.md) |
| ms-swift      | 微调            | [ms_swift.md](https://github.com/OpenBMB/MiniCPM/blob/main/docs/finetune/ms_swift.md)         | [minicpm5-finetune-ms-swift](https://github.com/OpenBMB/MiniCPM/blob/main/skills/minicpm5-finetune-ms-swift/SKILL.md)         |
| unsloth       | 微调            | [unsloth.md](https://github.com/OpenBMB/MiniCPM/blob/main/docs/finetune/unsloth.md)           | [minicpm5-finetune-unsloth](https://github.com/OpenBMB/MiniCPM/blob/main/skills/minicpm5-finetune-unsloth/SKILL.md)           |

#### 其他支持的框架

除上文列出的部署与微调框架外，MiniCPM5-2B 也支持通过 FlagOS 进行多芯片部署。

##### FlagOS 介绍

为解决不同 AI 芯片大规模落地应用，北京智源研究院联合众多科研机构、芯片企业、系统厂商、算法和软件相关单位等国内外机构共同发起并创立了 FlagOS 开源社区。

FlagOS 社区致力于打造面向多种 AI 芯片的统一、开源的系统软件栈，包括大型算子库、统一AI编译器、并行训推框架、统一通信库等核心开源项目，构建「模型-系统-芯片」三层贯通的开放技术生态，通过“一次开发跨芯迁移”释放硬件计算潜力，打破不同芯片软件栈之间生态隔离，有效降低开发者的迁移成本。FlagOS 社区构建人工智能软硬件生态，突破单一闭源垄断，推动AI硬件技术大范围落地发展，立足中国、拥抱全球合作。

官网速递：[https://flagos.io](https://flagos.io/)

##### FlagOS 多 AI 芯片支持

基于 FlagOS 极短时间内适配 MiniCPM5-2B 到 9 种不同的 AI 芯片，得益于众智 FlagOS 的多芯片统一 AI 系统软件栈的能力。目前，在 FlagOS 团队构建的面向多架构人工智能芯片的大模型自动迁移、适配与发布平台 FlagRelease 上，已发布 MiniCPM5-2B 的多芯片版本。细节如下：

| Vendor    | ModelScope                                                                                                    | Huggingface                                                                                         |
| --------- | ------------------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------- |
| Nvidia    | [MiniCPM5-2B-nvidia-FlagOS](https://www.modelscope.cn/models/FlagRelease/MiniCPM5-2B-nvidia-FlagOS)       | [MiniCPM5-2B-nvidia-FlagOS](https://huggingface.co/FlagRelease/MiniCPM5-2B-nvidia-FlagOS)       |
| Hygon     | [MiniCPM5-2B-hygon-FlagOS](https://www.modelscope.cn/models/FlagRelease/MiniCPM5-2B-hygon-FlagOS)         | [MiniCPM5-2B-hygon-FlagOS](https://huggingface.co/FlagRelease/MiniCPM5-2B-hygon-FlagOS)         |
| Metax     | [MiniCPM5-2B-metax-FlagOS](https://www.modelscope.cn/models/FlagRelease/MiniCPM5-2B-metax-FlagOS)         | [MiniCPM5-2B-metax-FlagOS](https://huggingface.co/FlagRelease/MiniCPM5-2B-metax-FlagOS)         |
| Iluvatar  | [MiniCPM5-2B-iluvatar-FlagOS](https://www.modelscope.cn/models/FlagRelease/MiniCPM5-2B-iluvatar-FlagOS)   | [MiniCPM5-2B-iluvatar-FlagOS](https://huggingface.co/FlagRelease/MiniCPM5-2B-iluvatar-FlagOS)   |
| Zhenwu    | [MiniCPM5-2B-zhenwu-FlagOS](https://www.modelscope.cn/models/FlagRelease/MiniCPM5-2B-zhenwu-FlagOS)       | [MiniCPM5-2B-zhenwu-FlagOS](https://huggingface.co/FlagRelease/MiniCPM5-2B-zhenwu-FlagOS)       |
| Mthreads  | [MiniCPM5-2B-mthreads-FlagOS](https://www.modelscope.cn/models/FlagRelease/MiniCPM5-2B-mthreads-FlagOS)   | [MiniCPM5-2B-mthreads-FlagOS](https://huggingface.co/FlagRelease/MiniCPM5-2B-mthreads-FlagOS)   |
| Kunlunxin | [MiniCPM5-2B-kunlunxin-FlagOS](https://www.modelscope.cn/models/FlagRelease/MiniCPM5-2B-kunlunxin-FlagOS) | [MiniCPM5-2B-kunlunxin-FlagOS](https://huggingface.co/FlagRelease/MiniCPM5-2B-kunlunxin-FlagOS) |
| Ascend    | [MiniCPM5-2B-ascend-FlagOS](https://modelscope.cn/models/FlagRelease/MiniCPM5-2B-ascend-FlagOS)           | [MiniCPM5-2B-ascend-FlagOS](https://huggingface.co/FlagRelease/MiniCPM5-2B-ascend-FlagOS)       |
| ARM-v9    | [MiniCPM5-2B-Armv9-FlagOS](https://modelscope.cn/models/FlagRelease/MiniCPM5-2B-Armv9-FlagOS)             | [MiniCPM5-2B-Armv9-FlagOS](https://huggingface.co/FlagRelease/MiniCPM5-2B-Armv9-FlagOS)         |

##### FlagOS 使用方式

###### 使用 FlagOS 在 Nvidia 体验性能加速

**From FlagRelease（推荐）**

FlagRelease是FlagOS团队构建的一套面向多架构人工智能芯片的大模型自动迁移、适配与发布平台，已发布MiniCPM5-2B的多芯片版本。FlagRelease 已内置相关软件包，无需用户安装。

**FlagRelease 使用速递**

| Vendor    | ModelScope                                                                                                    | Huggingface                                                                                         |
| --------- | ------------------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------- |
| Nvidia    | [MiniCPM5-2B-nvidia-FlagOS](https://www.modelscope.cn/models/FlagRelease/MiniCPM5-2B-nvidia-FlagOS)       | [MiniCPM5-2B-nvidia-FlagOS](https://huggingface.co/FlagRelease/MiniCPM5-2B-nvidia-FlagOS)       |
| Hygon     | [MiniCPM5-2B-hygon-FlagOS](https://www.modelscope.cn/models/FlagRelease/MiniCPM5-2B-hygon-FlagOS)         | [MiniCPM5-2B-hygon-FlagOS](https://huggingface.co/FlagRelease/MiniCPM5-2B-hygon-FlagOS)         |
| Metax     | [MiniCPM5-2B-metax-FlagOS](https://www.modelscope.cn/models/FlagRelease/MiniCPM5-2B-metax-FlagOS)         | [MiniCPM5-2B-metax-FlagOS](https://huggingface.co/FlagRelease/MiniCPM5-2B-metax-FlagOS)         |
| Iluvatar  | [MiniCPM5-2B-iluvatar-FlagOS](https://www.modelscope.cn/models/FlagRelease/MiniCPM5-2B-iluvatar-FlagOS)   | [MiniCPM5-2B-iluvatar-FlagOS](https://huggingface.co/FlagRelease/MiniCPM5-2B-iluvatar-FlagOS)   |
| Zhenwu    | [MiniCPM5-2B-zhenwu-FlagOS](https://www.modelscope.cn/models/FlagRelease/MiniCPM5-2B-zhenwu-FlagOS)       | [MiniCPM5-2B-zhenwu-FlagOS](https://huggingface.co/FlagRelease/MiniCPM5-2B-zhenwu-FlagOS)       |
| Mthreads  | [MiniCPM5-2B-mthreads-FlagOS](https://www.modelscope.cn/models/FlagRelease/MiniCPM5-2B-mthreads-FlagOS)   | [MiniCPM5-2B-mthreads-FlagOS](https://huggingface.co/FlagRelease/MiniCPM5-2B-mthreads-FlagOS)   |
| Kunlunxin | [MiniCPM5-2B-kunlunxin-FlagOS](https://www.modelscope.cn/models/FlagRelease/MiniCPM5-2B-kunlunxin-FlagOS) | [MiniCPM5-2B-kunlunxin-FlagOS](https://huggingface.co/FlagRelease/MiniCPM5-2B-kunlunxin-FlagOS) |
| Ascend    | [MiniCPM5-2B-ascend-FlagOS](https://modelscope.cn/models/FlagRelease/MiniCPM5-2B-ascend-FlagOS)           | [MiniCPM5-2B-ascend-FlagOS](https://huggingface.co/FlagRelease/MiniCPM5-2B-ascend-FlagOS)       |
| ARM-v9    | [MiniCPM5-2B-Armv9-FlagOS](https://modelscope.cn/models/FlagRelease/MiniCPM5-2B-Armv9-FlagOS)             | [MiniCPM5-2B-Armv9-FlagOS](https://huggingface.co/FlagRelease/MiniCPM5-2B-Armv9-FlagOS)         |

**从零开始**

- 依赖Python3.12, GLIBC_2.39, GLIBCXX_3.4.33, CXXABI_1.3.15 环境

**安装 FlagOS 算子库**

官方仓库：[https://github.com/flagos-ai/FlagGems](https://github.com/flagos-ai/FlagGems)

```PowerShell
pip install flag-gems==4.2.1rc0
pip install triton==3.5.1
```

**开启加速**

通过在vllm执行推理的源码中增加flagGems的导入即可开启flagGems加速

```Bash
import flag_gems
flag_gems.enable(record=True, once=True, path="/root/gems.txt")
```

```Bash
vllm serve ${model_path} \
--trust-remote-code \
--dtype bfloat16 \
--enforce-eager \
--port ${Port} \
--served-model-name ${model_name} \
--gpu-memory-utilization 0.85
```

###### 使用 FlagOS 统一多芯片后端插件

**[vllm-plugin-FL](https://github.com/flagos-ai/vllm-plugin-FL)** 是一个为 **vLLM** 推理/服务框架构建的插件，它基于 **FlagOS 的统一多芯片后端**开发，旨在扩展 vLLM 在多种硬件环境下的功能和性能表现。

**vllm-plugin-FL 使用**

| 厂商  | 从零开始                                                                                                             | 从 FlagRelease 开始                                                                                     |                                                                                               |
| --- | ---------------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------- |
| 英伟达 | [vllm-plugin-FL/MiniCPM5-2B](https://github.com/flagos-ai/vllm-plugin-FL/blob/main/examples/minicpm/README.md) | [MiniCPM5-2B-ModelScope](https://www.modelscope.cn/models/FlagRelease/MiniCPM5-2B-nvidia-FlagOS) | [MiniCPM5-2B-nvidia-FlagOS](https://huggingface.co/FlagRelease/MiniCPM5-2B-nvidia-FlagOS) |

</details>

## 🚀 MiniCPM5-1B

> **MiniCPM5-1B** 是 **MiniCPM5** 系列的首个模型。它是一款面向端侧、本地部署和资源受限场景的 1B 稠密 Transformer，能够达到同尺寸开源模型 SOTA 水平。

<details>
<summary>点击展开：亮点、简介、评测、推理</summary>

### 亮点

🏆 **同尺寸开源模型 SOTA**：与同尺寸优秀开源模型相比，MiniCPM5-1B 在该对比范围内达到 SOTA 水平，优势主要体现在 Agentic 工具调用、代码生成和高难推理。

![MiniCPM5-1B 各领域能力对比](./assets/minicpm5/public_leaderboard_radar_cn.png)

🧠 **双模式推理**：内置 `<think>` chat template，可通过 `enable_thinking` 在思考模式和非思考模式之间切换。同一份权重既可以作为快速助手，也可以承担更复杂的推理任务。

🛠️ **部署 / 微调资源**：MiniCPM GitHub 仓库提供面向主要推理后端和微调框架的单页 cookbook，并配套 Agent Skills，方便复现部署和微调流程。

🐱 **桌宠**：我们也提供了由 MiniCPM5-1B 本地驱动的桌宠应用。

### 简介

MiniCPM5-1B 是 MiniCPM5 系列的首个模型，面向本地助手、coding agent、工具调用流程以及需要紧凑模型的推理场景。它在较小部署成本下提供原生长上下文能力，并通过同一份权重支持 Think / No Think 两种对话模式。

### 评测结果

我们选取 **LFM2.5-1.2B-Thinking**、**Qwen3-0.6B/think**、**Qwen3.5-0.8B/think** 等同尺寸优秀开源模型进行横向比较。这些模型本身已经很强；在这组对比中，MiniCPM5-1B 达到同尺寸开源模型 SOTA 水平，优势主要体现在工具调用、代码生成和高难推理上，也更适合承担本地 coding agent、工具助手和推理助手的角色。

![MiniCPM-5 1B 基准评测成绩](./assets/minicpm5/public_leaderboard_cn.png)

### 训练流程

MiniCPM5-1B 的训练过程是 **[UltraData 分级数据管理体系](https://arxiv.org/pdf/2602.09003)** 的一次完整实践，覆盖 base training、mid-training 与后训练三个阶段。

**Base training** 采用逐级推进的训练配方，包含 stable training 与 decay training，用于建立基础语言能力与训练稳定性。随后进入 **mid-training**，进一步强化目标能力并适配数据分布。训练语料来自我们同步开源的 [Ultra-FineWeb](https://huggingface.co/datasets/openbmb/Ultra-FineWeb)、[Ultra-FineWeb-L3](https://huggingface.co/datasets/openbmb/Ultra-FineWeb-L3) 与 [UltraData-Math](https://huggingface.co/datasets/openbmb/UltraData-Math)。

**后训练阶段**分为 **SFT**、**RL** 与 **OPD** 三步。我们先使用 **200B tokens deep-thinking SFT** 与 **200B tokens hybrid-thinking SFT** 建立深度思考、混合思考和通用对话能力，相关 SFT 数据已同步开源为 [UltraData-SFT-2605](https://huggingface.co/datasets/openbmb/UltraData-SFT-2605)。随后针对数学、代码、闭卷问答和写作等方向训练专用 **RL teacher**，并通过 **On-Policy Distillation (OPD)** 将这些 teacher 的能力蒸馏回同一个发布模型。

![MiniCPM5-1B 训练流程](./assets/minicpm5/training_recipe.png)

#### RL + OPD 带来了什么？

**RL + OPD** 是 MiniCPM5-1B 后训练中的关键环节。在数学、代码、指令跟随三类任务上，RL + OPD 将平均分提升 **↑16 分**，同时将回复触顶 max-tokens 预算的比例降低 **↓29 个百分点**。下方图示展示 Reasoning RL 两阶段流程、分数提升和超长率下降。

**RL** 阶段组合了推理、闭卷问答、写作、指令跟随、长上下文理解和通用对话等多类互补训练信号。Reasoning RL 基于 [DAPO-Math-17k](https://huggingface.co/datasets/BytedTsinghua-SIA/DAPO-Math-17k) (借鉴 [JustRL](https://arxiv.org/pdf/2512.16649) 极简配方思想），并采用两阶段长度调度，以减少过长回复的同时提升推理准确性。我们还使用 [TriviaQA](https://huggingface.co/datasets/mandarjoshi/trivia_qa)、[NQ-Open](https://huggingface.co/datasets/google-research-datasets/nq_open)、[LongWriter-Zero-RLData](https://huggingface.co/datasets/THU-KEG/LongWriter-Zero-RLData)、合成可验证 RLVR 数据与 pair-wise RLHF 信号，提升可靠性、指令跟随和用户体验。

![MiniCPM5-1B RL 两阶段流程](./assets/minicpm5/rl_two_stage_overview.png)

**OPD** 阶段参考 Thinking Machines Lab 的 [On-Policy Distillation](https://thinkingmachines.ai/blog/on-policy-distillation/) 思路，并结合 [Rethinking On-Policy Distillation](https://arxiv.org/pdf/2604.13016) 做了实现改进。我们在强化学习框架中使用反向 KL 散度作为优势估计值，替代原有的 verification-based advantage；同时在 response 序列的每个位置分别对学生模型和教师模型 logits 做双边 top-k 采样，取并集后计算反向 KL 散度，以平衡监督信号准确性和训练效率。OPD 直接复用各 RL teacher 训练时的同分布 prompt 作为蒸馏数据，无需额外构造语料。

![MiniCPM5-1B RL + OPD 增益](./assets/minicpm5/rl_gains.png)

![MiniCPM5-1B RL + OPD 超长率下降](./assets/minicpm5/rl_overlong.png)

### 快速上手

对三种最常用的推理路径，可以按下面方式启动服务或本地推理：

**vLLM**（OpenAI 兼容服务，NVIDIA GPU）：

```bash
pip install "vllm>=0.21" && vllm serve openbmb/MiniCPM5-1B --port 8000
```

测试请求：

```bash
curl http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "openbmb/MiniCPM5-1B",
    "messages": [{"role": "user", "content": "你是谁？可以简单介绍一下自己吗？"}],
    "max_tokens": 128,
    "temperature": 0.7
  }'
```

**SGLang**（OpenAI 兼容服务，NVIDIA GPU）：

```bash
pip install "sglang[srt]>=0.5.12" && python -m sglang.launch_server --model-path openbmb/MiniCPM5-1B --port 30000
```

测试请求：

```bash
curl http://localhost:30000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "openbmb/MiniCPM5-1B",
    "messages": [{"role": "user", "content": "你是谁？可以简单介绍一下自己吗？"}],
    "max_tokens": 128,
    "temperature": 0.7
  }'
```

**Transformers**（Python 本地推理，CPU 或 GPU）：

```bash
pip install -U "transformers>=5.6" accelerate torch
```

本地推理测试：

```python
from transformers import AutoModelForCausalLM, AutoTokenizer

model_id = "openbmb/MiniCPM5-1B"
tokenizer = AutoTokenizer.from_pretrained(model_id)
model = AutoModelForCausalLM.from_pretrained(
    model_id,
    torch_dtype="auto",
    device_map="auto",
)

messages = [{"role": "user", "content": "你是谁？可以简单介绍一下自己吗？"}]
inputs = tokenizer.apply_chat_template(
    messages,
    tokenize=True,
    add_generation_prompt=True,
    enable_thinking=False,
    return_dict=True,
    return_tensors="pt",
).to(model.device)

outputs = model.generate(**inputs, max_new_tokens=128)
print(tokenizer.decode(outputs[0][inputs["input_ids"].shape[-1]:], skip_special_tokens=True))
```

推荐的 chat template 采样参数：

| 模式 | 推荐采样参数 | 启用方式 |
| --- | --- | --- |
| **Think** | `temperature=0.9, top_p=0.95` | `enable_thinking=True` |
| **No Think** | `temperature=0.7, top_p=0.95` | `enable_thinking=False` |

其余后端（llama.cpp / Ollama / LM Studio / MLX）见下方 cookbook 表格。

#### 带工具调用（tool calling）

工具调用 / function calling **推荐使用 SGLang**：MiniCPM5-1B 以 XML 格式产出工具调用，SGLang 原生内置的 `minicpm5` parser 会自动把它转成 OpenAI 兼容的 `tool_calls` 字段。

```bash
python -m sglang.launch_server --model-path openbmb/MiniCPM5-1B --port 30000 \
    --tool-call-parser minicpm5      # 或：--tool-call-parser auto
```

### 部署与微调 Cookbook 与 Agent Skills

MiniCPM5-1B 使用**标准 `LlamaForCausalLM` 架构**，主流推理引擎可直接加载，**无需自定义算子，也无模型代码 fork**。为方便开发者快速复现部署和微调流程，我们提供单页 cookbook，并配套一一对应的 [Cursor Agent Skill](https://docs.cursor.com/agent/skills)：cookbook 适合手动执行，Agent Skills 适合在 Cursor / Claude Code 中由 agent 根据目标后端、硬件和数据路径选择执行路线。

两个顶层 Skill 分别覆盖部署和微调入口：

| 顶层 Skill | 作用 | 路由到 |
| --- | --- | --- |
| **[`minicpm5-deploy`](./skills/minicpm5-deploy/SKILL.md)** | 推理路由 | `transformers` · `vllm` · `sglang` · `llama-cpp` · `ollama` · `lmstudio` · `mlx` · `litert` |
| **[`minicpm5-finetune`](./skills/minicpm5-finetune/SKILL.md)** | 微调路由 | `trl` · `llamafactory` · `ms-swift` · `unsloth` · `xtuner` |

在 Cursor / Claude Code 中可以这样调用：agent 会读取顶层 Skill，并根据目标后端、硬件和数据路径选择对应的子 Skill 与 cookbook，再执行命令并回报结果。

```
@minicpm5-deploy   用 vLLM 在 8000 端口起 openbmb/MiniCPM5-1B
@minicpm5-finetune 用 unsloth + LoRA 微调 /data/my_chat.jsonl，输出到 ./out
```

下方按推理后端和微调框架列出对应的 cookbook 与子 Skill。量化模型不单独作为后端列出，而是在可加载对应格式的推理后端中说明。

**推理部署**（9 个后端）

| 后端 | 适用模型 / 场景 | Cookbook | 对应 Agent Skill |
| --- | --- | --- | --- |
| [Transformers](https://github.com/huggingface/transformers) | BF16 / FP16，本地 Python 推理，GPU + CPU | [`docs/deployment/transformers.md`](./docs/deployment/transformers.md) | [`minicpm5-deploy-transformers`](./skills/minicpm5-deploy-transformers/SKILL.md) |
| [vLLM](https://github.com/vllm-project/vllm) | BF16 / FP16 OpenAI server | [`vllm.md`](./docs/deployment/vllm.md) | [`minicpm5-deploy-vllm`](./skills/minicpm5-deploy-vllm/SKILL.md) |
| [SGLang](https://github.com/sgl-project/sglang) | BF16 / FP16 OpenAI server，推荐用于 tool calling | [`docs/deployment/sglang.md`](./docs/deployment/sglang.md) | [`minicpm5-deploy-sglang`](./skills/minicpm5-deploy-sglang/SKILL.md) |
| [llama.cpp](https://github.com/ggml-org/llama.cpp) | GGUF，CPU/GPU 本地推理 | [`docs/deployment/llama_cpp.md`](./docs/deployment/llama_cpp.md) | [`minicpm5-deploy-llama-cpp`](./skills/minicpm5-deploy-llama-cpp/SKILL.md) |
| [Ollama](https://github.com/ollama/ollama) | GGUF，本地端侧运行 | [`docs/deployment/ollama.md`](./docs/deployment/ollama.md) | [`minicpm5-deploy-ollama`](./skills/minicpm5-deploy-ollama/SKILL.md) |
| [LM Studio](https://lmstudio.ai) | GGUF，Mac 桌面应用与 OpenAI server | [`docs/deployment/lmstudio.md`](./docs/deployment/lmstudio.md) | [`minicpm5-deploy-lmstudio`](./skills/minicpm5-deploy-lmstudio/SKILL.md) |
| [MLX](https://github.com/ml-explore/mlx-lm) | MLX / 4bit，Apple Silicon 本地推理 | [`docs/deployment/mlx.md`](./docs/deployment/mlx.md) | [`minicpm5-deploy-mlx`](./skills/minicpm5-deploy-mlx/SKILL.md) |
| [LiteRT-LM](https://github.com/google-ai-edge/LiteRT-LM) | `.litertlm` 端侧运行时：Android / iOS / 桌面 / IoT，CPU + GPU | [`docs/deployment/litert.md`](./docs/deployment/litert.md) | [`minicpm5-deploy-litert`](./skills/minicpm5-deploy-litert/SKILL.md) |
| [ArcLight](https://github.com/OpenBMB/ArcLight) | GGUF 本地端侧 / CPU / 桌面 / 服务器 | [`docs/deployment/arclight.md`](./docs/deployment/arclight.md) | [`minicpm5-deploy-arclight`](./skills/minicpm5-deploy-arclight/SKILL.md) |

**微调**（5 个框架）

| 框架 | Cookbook | 对应 Agent Skill |
| --- | --- | --- |
| [TRL](https://github.com/huggingface/trl) + [PEFT](https://github.com/huggingface/peft) | [`docs/finetune/trl.md`](./docs/finetune/trl.md) | [`minicpm5-finetune-trl`](./skills/minicpm5-finetune-trl/SKILL.md) |
| [LLaMA-Factory](https://github.com/hiyouga/LLaMA-Factory) | [`docs/finetune/llamafactory.md`](./docs/finetune/llamafactory.md) | [`minicpm5-finetune-llamafactory`](./skills/minicpm5-finetune-llamafactory/SKILL.md) |
| [ms-swift](https://github.com/modelscope/ms-swift) | [`docs/finetune/ms_swift.md`](./docs/finetune/ms_swift.md) | [`minicpm5-finetune-ms-swift`](./skills/minicpm5-finetune-ms-swift/SKILL.md) |
| [unsloth](https://github.com/unslothai/unsloth) | [`docs/finetune/unsloth.md`](./docs/finetune/unsloth.md) | [`minicpm5-finetune-unsloth`](./skills/minicpm5-finetune-unsloth/SKILL.md) |
| [xtuner](https://github.com/InternLM/xtuner) | [`docs/finetune/xtuner.md`](./docs/finetune/xtuner.md) | [`minicpm5-finetune-xtuner`](./skills/minicpm5-finetune-xtuner/SKILL.md) |

### 其他支持的框架

除上文列出的部署与微调框架外，MiniCPM5-1B 也支持通过 FlagOS 进行多芯片部署。

### 桌宠

我们同步发布了 **[OpenBMB/MiniCPM-Desk-Pet](https://github.com/OpenBMB/MiniCPM-Desk-Pet)**，一个由 MiniCPM5-1B 本地驱动的桌宠应用。它通过轻量 `llama.cpp` `llama-server` sidecar 加载 GGUF 模型，并向 Electron 桌宠 UI 提供 OpenAI 兼容的本地接口。

<a href="https://youtu.be/Ee0slMW8SEk"><img src="https://img.youtube.com/vi/Ee0slMW8SEk/0.jpg" alt="MiniCPM Desk Pet video demo" width="720"></a>

桌宠支持 Apple Silicon / NVIDIA GPU / CPU 路线，可以与 Cursor、Claude Code、Codex 等编码 agent 联动，并支持 LoRA 人格切换。

- **用户安装**：从 [Releases](https://github.com/OpenBMB/MiniCPM-Desk-Pet/releases) 下载 `Clawd-on-Desk-*-arm64.dmg`，按引导完成环境检查、模型下载和 sidecar 启动。
- **开发者运行**：`git clone git@github.com:OpenBMB/MiniCPM-Desk-Pet.git && ./go.sh`，详见 [`MiniCPM-Desk-Pet/README.md`](https://github.com/OpenBMB/MiniCPM-Desk-Pet#给开发者)。

> 桌宠 UI 层 fork 自 [@rullerzhou-afk/clawd-on-desk](https://github.com/rullerzhou-afk/clawd-on-desk)（AGPL-3.0）。我们在上游桌宠运行时、动画包和多 agent 集成基础上，加入本地 MiniCPM5-1B sidecar、Onboarding 和 LoRA 人格切换。完整致谢见 [`NOTICE.md`](https://github.com/OpenBMB/MiniCPM-Desk-Pet/blob/main/NOTICE.md)。


</details>


## 🧪 MiniCPM-SALA

> 首个大规模 **稀疏 + 线性注意力混合** 模型，原生支持百万 token 上下文（2026-02）。[HuggingFace](https://huggingface.co/openbmb/MiniCPM-SALA) · [ModelScope](https://www.modelscope.cn/models/OpenBMB/MiniCPM-SALA)

<details>
<summary>点击展开：亮点、评测、推理</summary>

#### 亮点

MiniCPM-SALA（稀疏注意力与线性注意力）是首个高效融合稀疏与线性注意力机制、支持百万令牌上下文建模的大规模混合模型

✅ 混合架构：融合 25% 稀疏注意力（InfLLM-v2）进行长文本建模，搭配 75% 线性注意力（Lightning Attention）提升全局处理效率。

✅ 推理效率：相比密集注意力基线实现 3.5 倍推理加速，并降低 KV 缓存开销。

✅ 百万令牌上下文：依托长上下文感知位置编码技术 HyPE，可扩展至 100 万+ 令牌容量，并保持长文本泛化能力。

✅ HALO 适应机制：采用 HALO 分层优化混合注意力技术，通过蒸馏方案将密集注意力能力迁移至混合架构，缓解纯线性模型常见的性能衰减问题。

#### 简介

MiniCPM-SALA 是一种高效的混合模型，其中 25% 的层采用 [InfLLM-V2](https://arxiv.org/abs/2509.24663)，其余 75% 使用 Lightning Attention。这种架构能在 NVIDIA RTX 5090 等消费级 GPU 上进行一百万令牌（tokens）的推理。

- **SALA 混合注意力机制**
  - 整合了 25% 的 InfLLM-V2 和 75% 的 Lightning Attention，有效地利用了稀疏注意力对局部细节的细粒度聚焦，以及线性注意力对广泛上下文的高效率。

- **Transformer 到混合架构的持续训练**
  - 通过对预训练权重进行架构转换，规避了冷启动训练的低效性，从而将总训练预算降至从头训练同类模型的约 25%。

- **[HyPE](https://arxiv.org/abs/2601.22156) (混合位置编码)**
  - 协调短上下文和长上下文性能，能够保持与 Qwen3-8B 等全注意力模型相近的通用能力（如知识、数学和编程），并在多个长上下文基准测试中取得更高分数。

- **长序列的高效推理**
  - 在 NVIDIA A6000D 上、序列长度为 256K 令牌时，推理速度达到 Qwen3-8B 的 3.5 倍；支持在 NVIDIA A6000D 和 RTX 5090 GPU 上进行高达 1M 令牌的上下文长度推理，而 Qwen3-8B 在此长度下因显存溢出（OOM）而失败。

### 评测结果

#### 效率评测

我们针对 MiniCPM-SALA (9B) 与 Qwen3-8B 在 NVIDIA A6000D 和 RTX 5090 GPU 上的表现进行了推理效率测试。MiniCPM-SALA 在首字响应时间（TTFT）上实现了高达 2.5 倍的加速，并降低了全注意力架构在超长上下文下的显存压力。在测试设置中，Qwen3-8B 在更长上下文上出现显存溢出（OOM），MiniCPM-SALA 可在单块消费级 RTX 5090 显卡上处理一百万词元上下文。

![inference_speed_a6000d](./assets/minicpm_sala/inference_speed_a600d.png)

![inference_speed_5090](./assets/minicpm_sala/inference_speed_5090.png)

#### 长文本评测

在大多数长上下文基准测试中，MiniCPM-SALA 的表现高于所测试的其他同等规模开源模型。MiniCPM-SALA 在 RULER 和 NoLiMa 测试的所有长度范围（最高 128K）内取得最高分，综合平均分为 38.97。

![long_text_evaluation](./assets/minicpm_sala/long_text_evaluation.png)

#### 超长文本评测

MiniCPM-SALA 具备长度外推能力。尽管其训练长度最长为 520K 词元，在 2048K 的上下文长度下仍取得 81.6 分。该模型未使用 YaRN 等辅助技术，这可能与其在稀疏注意力层中采用的无位置编码（NoPE）配置有关。

![ultra_long_text_evaluation](./assets/minicpm_sala/ultra_long_text_evaluation.png)

#### 综合评测

MiniCPM-SALA 在多项标准基准测试中的平均得分为 76.53，优于 Qwen3-8B 和 Falcon-H1R-7B 等同类模型。该架构在常识知识、代码生成及数学逻辑等维度均保持了稳健的性能表现。

![benchmark](./assets/minicpm_sala/benchmark.png)

### 推理

推荐推理时使用 `Temperature=0.9`。

#### HuggingFace

我们的模型与 🤗 Hugging Face transformers 完全兼容。你可以通过以下代码进行推理：

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

model_path = "openbmb/MiniCPM-SALA"
tokenizer = AutoTokenizer.from_pretrained(model_path)
model = AutoModelForCausalLM.from_pretrained(model_path, trust_remote_code=True, device_map="auto")
model.eval()

prompts = ["My name is", "The capital of China is"]
with torch.no_grad():
    inputs = tokenizer(prompts, return_tensors="pt").to(model.device)
    outputs = model.generate(**inputs)
output_texts = tokenizer.batch_decode(outputs)
print(output_texts)
```

#### SGLang

##### 环境要求

- CUDA 12.x 或更高版本
- `gcc` / `g++` 编译器
- `uv` 包管理器（脚本会自动检测）

##### 安装

```bash
# 克隆仓库
git clone -b minicpm_sala https://github.com/OpenBMB/sglang.git
cd sglang

# 一键安装（自动创建虚拟环境并编译所有依赖）
bash install_minicpm_sala.sh

# 或指定 PyPI 镜像源
bash install_minicpm_sala.sh https://mirrors.tuna.tsinghua.edu.cn/pypi/web/simple
```

安装脚本会自动完成以下步骤：

1. 创建 `sglang_minicpm_sala_env` 虚拟环境（Python 3.12）
2. 克隆依赖到 `3rdparty/` 目录 (infllmv2) 并初始化子模块 (sparse_kernel)
3. 安装 MiniCPM-SALA (当前仓库)
4. 编译安装 `infllmv2_cuda_impl`
5. 编译安装 `sparse_kernel`
6. 安装 `tilelang` 和 `flash-linear-attention`

##### 使用

```bash
# 激活环境
source sglang_minicpm_sala_env/bin/activate

# 启动推理服务（将 MODEL_PATH 替换为实际模型路径）
MODEL_PATH=/path/to/your/model

python3 -m sglang.launch_server \
    --model ${MODEL_PATH} \
    --trust-remote-code \
    --disable-radix-cache \
    --attention-backend minicpm_flashinfer \
    --chunked-prefill-size 8192 \
    --max-running-requests 32 \
    --skip-server-warmup \
    --port 31111 \
    --dense-as-sparse
```

| 参数 | 说明 |
|------|------|
| `--trust-remote-code` | 允许加载模型自带的自定义代码 |
| `--disable-radix-cache` | 禁用 RadixAttention 前缀缓存 |
| `--attention-backend minicpm_flashinfer` | 使用 MiniCPM FlashInfer 注意力后端 |
| `--chunked-prefill-size 8192` | chunked prefill 大小 |
| `--max-running-requests 32` | 最大并发推理请求数 |
| `--skip-server-warmup` | 跳过服务预热 |
| `--port 31111` | 服务端口 |
| `--dense-as-sparse` | 使用 dense-as-sparse 模式 |

##### 手动安装

如果一键脚本不满足需求，可以分步执行：

```bash
# 0. 确保 uv 可用
pip install uv

# 1. 创建虚拟环境
uv venv --python 3.12 sglang_minicpm_sala_env
source sglang_minicpm_sala_env/bin/activate

# 2. 安装 SGLang
uv pip install --upgrade pip setuptools wheel
uv pip install -e ./python[all]

# 3. 编译安装 CUDA 扩展
# (确保依赖已克隆到 3rdparty/ 目录)
cd 3rdparty/infllmv2_cuda_impl && python setup.py install && cd ../..
cd 3rdparty/sparse_kernel && python setup.py install && cd ../..

# 4. 安装额外依赖
uv pip install tilelang flash-linear-attention
```

##### Q&A

**Q: CUDA 扩展编译失败怎么办？**

- 确保系统安装了 CUDA 12 以上（`nvcc --version` 检查）。
- 确保 `gcc` / `g++` 可用。
- 如果 `CXX` 环境变量被设为 `clang++ -pthread`，手动 `export CXX=g++`。

</details>

## ⚡ MiniCPM4 和 MiniCPM4.1 系列

> 8B 级 **可训练稀疏注意力** + 混合思考（2025-09 / 2025-06）。[MiniCPM4.1-8B](https://huggingface.co/openbmb/MiniCPM4.1-8B) · [MiniCPM4-8B](https://huggingface.co/openbmb/MiniCPM4-8B) · [ModelScope](https://www.modelscope.cn/models/OpenBMB/MiniCPM4.1-8B)

<details>
<summary>点击展开：亮点、评测、推理（HF / vLLM / SGLang / CPM.cu / llama.cpp / Ollama）、微调</summary>

<div align="center">
  <a href="https://www.youtube.com/watch?v=VouXjLHKDUY"><img src="https://img.youtube.com/vi/VouXjLHKDUY/0.jpg", width=70%></a>
</div>

#### 亮点
MiniCPM4.1具有如下亮点：

✅ 推理能力：在 15 项任务中高于同等规模模型。

✅ 快速生成：相比同等规模模型，推理解码速度提升3倍！

✅ 高效架构：使用可训练的稀疏注意力机制、高效投机解码加速生成！

#### 简介
MiniCPM4 和 MiniCPM4.1 系列是面向端侧的大语言模型，从模型架构、学习算法、训练数据与推理系统四个层面进行效率优化。
- 🏗️ 高效模型架构：
  - InfLLM-V2 -- 可训练的稀疏注意力机制：采用可训练的稀疏注意力机制架构，在 128K 长文本处理中，每个词元仅需与不足 5% 的词元进行相关性计算，显著降低长文本的计算开销 （[训练算子](https://github.com/OpenBMB/infllmv2_cuda_impl)）
- 🧠 高效学习算法：
  - 模型风洞 2.0 -- 高效 Predictable Scaling：引入下游任务的 Scaling 预测方法，实现更精准的模型训练配置搜索
  - BitCPM -- 三值量化：将模型参数位宽压缩至 3 值，实现模型位宽 90% 压缩
  - 高效训练工程优化：采用 FP8 低精度计算技术，结合多词元预测（Multi-token Prediction）训练策略
- 📚 高知识密度训练数据：
  - UltraClean -- 高质量预训练数据的清洗与合成：构建基于高效验证的迭代式数据清洗策略，开源高质量中英文预训练数据集 [UltraFineweb](https://huggingface.co/datasets/openbmb/Ultra-FineWeb)
  - UltraChat v2 -- 高质量有监督微调数据合成：构建大规模高质量有监督微调数据集，涵盖知识密集型数据、推理密集型数据、指令遵循数据、长文本理解数据、工具调用数据等多个维度
- ⚡ 高效推理系统：
  - CPM.cu -- 轻量级的高效CUDA推理框架：融合了稀疏注意力机制、模型量化与投机采样，充分体现MiniCPM4/MiniCPM4.1的效率优势 （[推理算子与框架](https://github.com/openbmb/cpm.cu)）
  - ArkInfer -- 跨平台部署系统：支持多后端环境的一键部署，提供灵活的跨平台适配能力

### 评测结果
#### 效率评测
在 Jetson AGX Orin 和 RTX 4090 两款典型端侧芯片上，MiniCPM4 和 MiniCPM4.1 在长文本处理任务中有更高处理速度。随着文本长度增加，两者的速度收益更明显。在 Jetson AGX Orin 平台上，相较于 Qwen3-8B，MiniCPM4 实现了约 7 倍的生成速度提升。

![benchmark](./assets/minicpm4/efficiency.png)

MiniCPM4.1 在推理速度上实现了 3 倍的生成速度提升。

![benchmark](./assets/minicpm4/minicpm4.1_speed.png)

#### 综合评测
MiniCPM4.1 推出端侧 8B 参数规模版本，深思考模式在同级别模型中表现较好。
![benchmark](./assets/minicpm4/benchmark4.1.png)

MiniCPM4 推出端侧 8B、0.5B 两种参数规模版本，在同级别模型中表现较好。
![benchmark](./assets/minicpm4/benchmark.png)


#### 长文本评测
MiniCPM4 基于 32K 长文本进行预训练，并通过 YaRN 技术实现长度扩展。在 128K 长文本的大海捞针任务中，MiniCPM4 保持了稳定表现。MiniCPM4.1 基于 64K 长文本进行预训练，并通过 YaRN 技术实现长度扩展，在 128K 长文本的大海捞针任务中同样保持稳定表现。

![long-niah](./assets/minicpm4/128k-niah.png)


### 模型推理
你可以使用Huggingface Transformers、vLLM、SGLang、CPM.cu对模型进行推理。若关注推理效率，可以优先尝试 CPM.cu。

MiniCPM4/MiniCPM4.1 支持稠密推理与稀疏推理两种模式，其中vLLM与SGLang目前只支持了稠密推理模式。如果想要使用稀疏推理模式，请使用Huggingface Transformers及CPM.cu。

- 稠密注意力推理：vLLM、SGLang、Huggingface Transformers
- 稀疏注意力推理：Huggingface Transformers、CPM.cu


#### 混合思考

MiniCPM4.1 支持混合思考模式，可以用于深度思考和非思考模式。用户可以通过设置 `enable_thinking=True` 来启用混合思考模式，设置 `enable_thinking=False` 来启用非思考模式。同样，用户可以直接在查询末尾添加 `/no_think` 来启用非思考模式。如果未添加任何特殊标记或在查询末尾添加 `/think`，模型将启用思考模式。

```python
# Enable reasoning mode
prompt_text = tokenizer.apply_chat_template(
    messages,
    tokenize=False,
    add_generation_prompt=True,
    enable_thinking=True
)
# Enable non-reasoning mode
prompt_text = tokenizer.apply_chat_template(
    messages,
    tokenize=False,
    add_generation_prompt=True,
    enable_thinking=False
)
```



#### HuggingFace

- **稠密注意力推理**
```python
from transformers import AutoModelForCausalLM, AutoTokenizer
import torch
torch.manual_seed(0)

path = 'openbmb/MiniCPM4.1-8B'
device = "cuda"
tokenizer = AutoTokenizer.from_pretrained(path)
model = AutoModelForCausalLM.from_pretrained(path, torch_dtype=torch.bfloat16, device_map=device, trust_remote_code=True)

# User can directly use the chat interface
# responds, history = model.chat(tokenizer, "Write an article about Artificial Intelligence.", temperature=0.7, top_p=0.7)
# print(responds)

# User can also use the generate interface
messages = [
    {"role": "user", "content": "Write an article about Artificial Intelligence."},
]
prompt_text = tokenizer.apply_chat_template(
    messages,
    tokenize=False,
    add_generation_prompt=True,
)
model_inputs = tokenizer([prompt_text], return_tensors="pt").to(device)

model_outputs = model.generate(
    **model_inputs,
    max_new_tokens=32768,
    top_p=0.95,
    temperature=0.6
)
output_token_ids = [
    model_outputs[i][len(model_inputs[i]):] for i in range(len(model_inputs['input_ids']))
]

responses = tokenizer.batch_decode(output_token_ids, skip_special_tokens=True)[0]
print(responses)
```

- **稀疏注意力推理**
本模型支持稀疏注意力机制 InfLLM v2，可高效处理长序列推理。如需启用该功能，请先安装依赖库 [infllmv2_cuda_impl](https://github.com/OpenBMB/infllmv2_cuda_impl)


运行以下命令即可安装：

```bash
git clone -b feature_infer https://github.com/OpenBMB/infllmv2_cuda_impl.git
cd infllmv2_cuda_impl
git submodule update --init --recursive
pip install -e . # or python setup.py install 
```

启用 InfLLM v2 需在 `config.json` 配置文件中添加 `sparse_config` 字段：

```json
{
    ...,
    "sparse_config": {
        "kernel_size": 32,
        "kernel_stride": 16,
        "init_blocks": 1,
        "block_size": 64,
        "window_size": 2048,
        "topk": 64,
        "use_nope": false,
        "dense_len": 8192
    }
}
```

这些参数控制 InfLLM v2 的行为:

* `kernel_size`（默认值：32）：语义核的大小。  
* `kernel_stride`（默认值：16）：相邻语义核的步长。  
* `init_blocks`（默认值：1）：每个 query token 关注的初始的块数量，用于确保关注序列开头部分。  
* `block_size`（默认值：64）：key-value blocks 的块大小。  
* `window_size`（默认值：2048）：局部滑动窗口大小。  
* `topk`（默认值：64）：每个 token 仅与最相关的 top-k 个 key-value blocks 计算注意力。  
* `use_nope`（默认值：false）：是否在块选择中使用NOPE技术以提升性能。  
* `dense_len`（默认值：8192）：稀疏注意力对短序列收益有限，当 token 长度低于此阈值时自动切换为标准注意力。设为 `-1` 则强制始终使用稀疏注意力。

- **长度扩展**
Minicpm4.1 原生支持 65,536 tokens 的上下文长度。若对话总长度（输入 + 输出）远超此限制，建议通过 RoPE 缩放技术扩展上下文。通过调整 LongRoPE 因子，模型可稳定支持 131,072 tokens 的超长上下文。

修改方法：在 `config.json` 文件中调整 `rope_scaling` 字段参数即可。

```json
{
    ...,
    "rope_scaling": {
        "rope_type": "longrope", 
        "long_factor": [0.9982316082870437, 1.033048153422584, 1.0749920956484724, 1.1255096879436193, 1.1863348602111476, 1.259543828902579, 1.3476188888731149, 1.4535223827776373, 1.5807816745852985, 1.7335856049489526, 1.9168922912975785, 2.1365471404135326, 2.3994084200118646, 2.713475511863602, 3.0880118452194134, 3.533650295140154, 4.062463396503134, 4.687974098908333, 5.425075306704039, 6.289818967956352, 7.29902962722721, 8.6357018163639, 10.210822723989212, 12.053807765671676, 14.193944598909404, 16.65780676784363, 19.463620727694074, 22.628311203524586, 26.150106147261315, 30.02526691405111, 34.23183327975347, 38.73811934094828, 43.502489489729555, 48.47627117965394, 53.61139491762471, 58.857366522037935, 64.16798299215064, 69.51359464319125, 74.86555458220285, 80.21497790341579, 85.55322183307433, 90.89611806932027, 96.26245306514224, 101.68269304046481, 107.18619510219668, 112.82253283014026, 118.63764063163615, 119.88866203644656, 120.9462882391725, 121.837565139014, 122.58663780572562, 123.2147719894291, 123.74049454862576, 124.17980424685767, 124.54641761955492, 124.85202548028222, 125.10654406389756, 125.31835105170659, 125.49450117164764, 125.64091910903052, 125.76256945356558, 125.86360463815589, 125.94749252260765, 126.01712561287873],
        "short_factor": [0.9982316082870437, 1.033048153422584, 1.0749920956484724, 1.1255096879436193, 1.1863348602111476, 1.259543828902579, 1.3476188888731149, 1.4535223827776373, 1.5807816745852985, 1.7335856049489526, 1.9168922912975785, 2.1365471404135326, 2.3994084200118646, 2.713475511863602, 3.0880118452194134, 3.533650295140154, 4.062463396503134, 4.687974098908333, 5.425075306704039, 6.289818967956352, 7.29902962722721, 8.6357018163639, 10.210822723989212, 12.053807765671676, 14.193944598909404, 16.65780676784363, 19.463620727694074, 22.628311203524586, 26.150106147261315, 30.02526691405111, 34.23183327975347, 38.73811934094828, 43.502489489729555, 48.47627117965394, 53.61139491762471, 58.857366522037935, 64.16798299215064, 69.51359464319125, 74.86555458220285, 80.21497790341579, 85.55322183307433, 90.89611806932027, 96.26245306514224, 101.68269304046481, 107.18619510219668, 112.82253283014026, 118.63764063163615, 119.88866203644656, 120.9462882391725, 121.837565139014, 122.58663780572562, 123.2147719894291, 123.74049454862576, 124.17980424685767, 124.54641761955492, 124.85202548028222, 125.10654406389756, 125.31835105170659, 125.49450117164764, 125.64091910903052, 125.76256945356558, 125.86360463815589, 125.94749252260765, 126.01712561287873],
        "original_max_position_embeddings": 65536
    }
}
```

#### vLLM

你可以使用投机采样加速模型生成，也可以使用标准模式部署模型。
##### 投机采样

使用 vLLM 进行加速推理的投机采样步骤如下：

###### 1. 下载 MiniCPM4.1 草稿模型

首先，下载 MiniCPM4.1 草稿模型：

```bash
cd /your_path
git clone https://huggingface.co/openbmb/MiniCPM4.1-8B-Eagle3
```

###### 2. 安装 EAGLE3 兼容的 vLLM

EAGLE3 的 vLLM PR 已经提交。目前请使用我们的仓库进行安装：

```bash
git clone https://github.com/LDLINGLINGLING/vllm.git
cd vllm 
pip install -e .
```

###### 3. 启动带有投机采样的 vLLM 服务

启动启用了投机采样的 vLLM 推理服务。请确保在 speculative-config 中将模型路径更新为下载的 MiniCPM4_1-8B-Eagle3-bf16 文件夹：

```bash
VLLM_USE_V1=1 \
vllm serve openbmb/MiniCPM4.1-8B \
--seed 42 \
--trust-remote-code \
--speculative-config '{
  "model": "your/path/MiniCPM4_1-8B-Eagle3-bf16",
  "num_speculative_tokens": 3,
  "method": "eagle3",
  "draft_tensor_parallel_size": 1
}'
```

###### 4. 客户端使用示例

客户端使用方式在标准解码和投机采样下保持一致：

```python
import openai

client = openai.Client(base_url="http://localhost:8000/v1", api_key="EMPTY")

response = client.chat.completions.create(
    model="openbmb/MiniCPM4.1-8B",
    messages=[
        {"role": "user", "content": "Write an article about Artificial Intelligence."},
    ],
    temperature=0.6,
    max_tokens=32768,
    extra_body=dict(add_special_tokens=True),  # 确保在聊天模板中加入特殊符号
    
)

print(response.choices[0].message.content)
```

###### vLLM 配置参数说明

-	`VLLM_USE_V1=1`: 启用 vLLM v1 API
-	`--speculative-config`: 投机采样的 JSON 配置
  -	`model`: 草稿模型的路径
  -	`num_speculative_tokens`: 推测的 token 数量（默认：3）
  -	`method`: 投机采样方法（eagle3）
  -	`draft_tensor_parallel_size`: 草稿模型的张量并行大小（默认：1）
-	`--seed`: 随机种子，用于可复现性
-	`--trust-remote-code`: 允许执行远程代码以支持自定义模型

##### 标准推理（不使用投机采样）

目前你需要安装最新版本的 vLLM。

```bash
pip install -U vllm \
    --pre \
    --extra-index-url https://wheels.vllm.ai/nightly
```

然后可以用 vLLM 推理 MiniCPM4.1-8B：

```python
from transformers import AutoTokenizer
from vllm import LLM, SamplingParams

model_name = "openbmb/MiniCPM4.1-8B"
prompt = [{"role": "user", "content": "Write an article about Artificial Intelligence."}]

tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
input_text = tokenizer.apply_chat_template(prompt, tokenize=False, add_generation_prompt=True)

llm = LLM(
    model=model_name,
    trust_remote_code=True,
    max_num_batched_tokens=65536,
    dtype="bfloat16", 
    gpu_memory_utilization=0.8, 
)
sampling_params = SamplingParams(top_p=0.95, temperature=0.6, max_tokens=32768)

outputs = llm.generate(prompts=input_text, sampling_params=sampling_params)

print(outputs[0].outputs[0].text)
```

你也可以通过以下命令启动推理服务：

> 注意: 在 vLLM 的 chat API 中，add_special_tokens 默认是 False。这意味着重要的特殊符号——比如序列开始符（BOS token）——不会被自动加入。为了确保输入提示对模型格式正确，建议显式设置 extra_body={"add_special_tokens": True}。

```bash
vllm serve openbmb/MiniCPM4.1-8B --trust-remote-code
```

然后可以通过以下代码使用聊天接口：

```python
import openai

client = openai.Client(base_url="http://localhost:8000/v1", api_key="EMPTY")

response = client.chat.completions.create(
    model="openbmb/MiniCPM4.1-8B",
    messages=[
        {"role": "user", "content": "Write an article about Artificial Intelligence."},
    ],
    temperature=0.6,
    max_tokens=32768,
    extra_body=dict(add_special_tokens=True),  # 确保在聊天模板中加入特殊符号
)

print(response.choices[0].message.content)
```

#### SGLang

你可以使用投机采样加速模型生成，也可以使用标准模式部署模型。

##### 投机采样

使用投机采样进行加速推理的步骤如下：

###### 1. 下载 MiniCPM4.1 草稿模型

首先，下载 MiniCPM4.1 草稿模型：

```bash
cd /your_path
git clone https://huggingface.co/openbmb/MiniCPM4.1-8B-Eagle3
```

###### 2. 安装 EAGLE3 兼容的 SGLang

EAGLE3 的适配 PR 已经提交。目前请使用我们的仓库进行安装：

```bash
git clone https://github.com/LDLINGLINGLING/sglang.git
cd sglang
pip install -e .
```

###### 3. 启动带有投机采样的 SGLang 服务

启动启用了投机采样的 SGLang 服务：

```bash
python -m sglang.launch_server \
  --model-path "openbmb/MiniCPM4.1-8B" \
  --host "127.0.0.1" \
  --port 30002 \
  --mem-fraction-static 0.9 \
  --speculative-algorithm EAGLE3 \
  --speculative-draft-model-path "your/path/MiniCPM4_1-8B-Eagle3-bf16" \
  --speculative-num-steps 3 \
  --speculative-eagle-topk 1 \
  --speculative-num-draft-tokens 32 \
  --temperature 0.7
```

###### 4. 客户端使用

客户端使用方式在标准解码和投机采样下保持一致：

```python
import openai

client = openai.Client(base_url=f"http://localhost:30002/v1", api_key="None")

response = client.chat.completions.create(
    model="openbmb/MiniCPM4.1-8B",
    messages=[
        {"role": "user", "content": "Write an article about Artificial Intelligence."},
    ],
    temperature=0.6,
    max_tokens=32768,
)

print(response.choices[0].message.content)
```

> 注意：请确保在客户端代码中更新端口号，以匹配服务端端口（在投机采样示例中为 30002）。

###### 配置参数说明
-	`--speculative-algorithm EAGLE3`: 启用 EAGLE3 投机采样
-	`--speculative-draft-model-path`: 草稿模型路径
-	`--speculative-num-steps`: 推测步数（默认：3）
-	`--speculative-eagle-topk`: EAGLE 的 top-k 参数（默认：1）
-	`--speculative-num-draft-tokens`: 草稿 token 数量（默认：32）
-	`--mem-fraction-static`: 静态分配的显存比例（默认：0.9）

##### 标准推理（不使用投机采样）

目前你需要安装我们 fork 的 SGLang 版本。

```bash
git clone -b openbmb https://github.com/OpenBMB/sglang.git
cd sglang

pip install --upgrade pip
pip install -e "python[all]"
```

你可以通过以下命令启动推理服务：

```bash
python -m sglang.launch_server --model openbmb/MiniCPM4.1-8B --trust-remote-code --port 30000 --chat-template chatml
```

然后可以通过以下代码使用聊天接口：

```python
import openai

client = openai.Client(base_url=f"http://localhost:30000/v1", api_key="None")

response = client.chat.completions.create(
    model="openbmb/MiniCPM4.1-8B",
    messages=[
        {"role": "user", "content": "Write an article about Artificial Intelligence."},
    ],
    temperature=0.6,
    max_tokens=32768,
)

print(response.choices[0].message.content)
```


#### CPM.cu

我们**推荐**使用 [CPM.cu](https://github.com/OpenBMB/CPM.cu) 对 MiniCPM4 和 MiniCPM4.1 模型进行推理。CPM.cu 是面壁开发的一个集合了高效稀疏、投机采样、量化等技术的 CUDA 推理框架，能够完全发挥 MiniCPM4 和 MiniCPM4.1 的效率优势。

你可以通过以下脚本安装 CPM.cu 并进行推理：

```bash
git clone https://github.com/OpenBMB/CPM.cu.git --recursive
cd CPM.cu
python3 setup.py install
```

你可以通过以下命令进行推理并查看模型的运行速度。

```bash
python3 tests/long_prompt_gen.py # 生成 prompt.txt
python3 tests/test_generate.py --prompt-file prompt.txt
```

你可以通过一下命令使用 EAGLE3 进行投机推理。

```bash
python3 -m cpmcu.cli \
    --model-path $BASE_MODEL_PATH \
    --draft-model-path $EAGLE3_DRAFT_MODEL_PATH \
    --prompt-text "Tell me about Tsinghua University" \
    --use-eagle3 true
```

更多关于 CPM.cu 的细节，请参考 [CPM.cu 仓库](https://github.com/OpenBMB/CPM.cu)。


#### llama.cpp and Ollama

我们同样支持使用 [llama.cpp](https://github.com/ggml-org/llama.cpp) 和 [Ollama](https://ollama.com/) 进行模型推理。

#### llama.cpp

你可以从 [huggingface](https://huggingface.co/openbmb/MiniCPM4.1-8B-GGUF) 下载 MiniCPM4.1-8B 的 GGUF 格式模型，并使用 llama.cpp 进行推理。
```
# case 1: main-cli
./build/bin/llama-cli -m MiniCPM4.1-8B-Q4_K_M.gguf -p "Write an article about Artificial 
Intelligence." -n 1500

# case 2: server
## launch server
./build/bin/llama-server -m MiniCPM4.1-8B-Q4_K_M.gguf --host 127.0.0.1 --port 8080 -c 
4096 -fa on &

## send request
curl -X POST http://127.0.0.1:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "gpt-3.5-turbo",
    "messages": [{"role": "user", "content": "Write an article about Artificial 
    Intelligence."}],
    "max_tokens": 1500
  }'
```

#### Ollama
请前往 [模型库](https://ollama.com/openbmb/minicpm4.1) 下载模型。安装好 Ollama 后，可以通过以下命令使用 MiniCPM4.1：
```
ollama run openbmb/minicpm4.1
```

### 模型微调
#### LLaMA-Factory
目前模型微调支持 [LLaMA-Factory](https://github.com/hiyouga/LLaMA-Factory)，使用方法参考 [LLaMA-Factory 微调](https://t0mvtyikswc.feishu.cn/docx/Gv6ld1yCTodckBxysKgcpepJnKg?from=from_copylink)

</details>

> 模型量化（**BitCPM4**）与 MiniCPM4 应用（**Survey** / **MCP** / **Intel AIPC Client**）：见 [`docs/README-legacy-cn.md`](./docs/README-legacy-cn.md)。


## 📄 开源协议

#### 模型协议

* 本仓库中代码与 MiniCPM 模型权重依照 [Apache-2.0](https://github.com/OpenBMB/MiniCPM/blob/main/LICENSE) 协议开源

#### 声明

* 作为一个语言模型，MiniCPM 通过学习大量的文本来生成内容，但它无法理解、表达个人观点或价值判断，它所输出的任何内容都不代表模型开发者的观点和立场。
* 因此用户在使用 MiniCPM 生成的内容时，应自行负责对其进行评估和验证。
* 如果由于使用 MiniCPM 开源模型而导致的任何问题，包括但不限于数据安全问题、公共舆论风险，或模型被误导、滥用、传播或不当利用所带来的任何风险和问题，我们将不承担任何责任。

## 🏛 开发机构

本项目由以下机构共同开发：

- <img src="assets/modelbest.png" width="28px"> [面壁智能](https://modelbest.cn/)
- <img src="assets/thunlp.png" width="28px"> [清华大学自然语言处理实验室](https://nlp.csai.tsinghua.edu.cn/)
- <img src="assets/RUC.png" width="28px"> [人大高瓴人工智能学院](https://linyankai.github.io/)

## 📚 工作引用

* 如果觉得 MiniCPM 有助于您的工作，请引用我们的论文：[MiniCPM4](https://arxiv.org/abs/2506.07900)

```
@article{minicpm4,
  title={Minicpm4: Ultra-efficient llms on end devices},
  author={MiniCPM, Team},
  journal={arXiv preprint arXiv:2506.07900},
  year={2025}
}
```
