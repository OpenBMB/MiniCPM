# IMO GVR Harness

[English](README.md)

面向 IMO 2026 六道题目的生成–验证–改进（GVR）评测框架，附带 **MiniCPM5-15B-A2.5B** 的最终证明。提供用于检查执行流程的本地合成 Mock，以及用于运行真实模型的 Chat Completions 客户端。需要 Python 3.10 或更高版本。

## GVR 原理

1. **生成（Generate）：** 为每道题采样生成首批候选证明，默认每题 512 条，可通过配置中的 `n_proof_gen` 调整。
2. **验证（Verify）：** 对候选进行多次评审，过滤无效输出，并用内部验证结果排序。配置中的筛选流程先对每个候选验证 4 次，再将前 32 个候选增至 8 次、前 16 个增至 16 次；持续获得满分的候选最多验证 64 次。
3. **改进（Refine）：** 根据验证反馈改进优质候选。后续轮次最多选取 16 条原证明，每条生成 8 个改进版本，再次验证。当某个候选达到配置的内部解出阈值（64 个 `1` 分），或该题用尽轮数预算时停止。

| 代码 | 职责 |
| --- | --- |
| [src/imo_harness/engine.py](src/imo_harness/engine.py) — `MathEngine` | GVR 调度、响应处理、改进轮次、最终选稿及引擎检查点状态。 |
| [src/imo_harness/_math/core.py](src/imo_harness/_math/core.py) — `GVRMath` | 数学策略：验证筛选流程、候选排序和停止规则。 |
| [src/imo_harness/_math/templates.py](src/imo_harness/_math/templates.py) | 生成、验证和改进提示词。 |
| [src/imo_harness/live.py](src/imo_harness/live.py) | 并发执行、检查点持久化和响应证据。 |
| [src/imo_harness/cli.py](src/imo_harness/cli.py) | 安装后的 `imo-harness` 入口及配置加载。 |

## 数据说明

| 文件 | 内容 |
| --- | --- |
| [data/imo2026-problems.jsonl](data/imo2026-problems.jsonl) | 六条输入记录，每条包含 `problem_id` 和完整的 `question`。三份预算配置均使用此文件。 |
| [data/imo2026-final-outputs/final_outputs.jsonl](data/imo2026-final-outputs/final_outputs.jsonl) | 六条最终证明，每题一条；每题首轮生成 128 个候选，最多运行 8 轮。 |
| [data/imo2026-gvr-process.tar.gz](data/imo2026-gvr-process.tar.gz) | 截至各题冻结轮次的历史生成、自验证和修订记录。 |

每条最终输出恰好包含五个字段：

| 字段 | 类型 | 含义 |
| --- | --- | --- |
| `problem_id` | string | 题目编号，从 `IMO2026-P1` 到 `IMO2026-P6`。 |
| `source_proof_id` | integer | 原实验中该题的候选证明编号，不是全局唯一标识。 |
| `frozen_round` | integer | 提取最终证明所用冻结检查点的轮次，不一定是该证明的生成轮次。 |
| `question` | string | 完整题面。 |
| `proof` | string | 保留的完整证明文本。 |

两个 JSONL 文件的题目编号与题面一致。运行时只读取编号和题面，保留的证明及外评分数不作为 GVR 循环的输入。最终输出目录中仅有这个六行 JSONL 文件。请将这份历史快照视为只读数据。

### GVR 过程数据

压缩包收录同一次历史运行截至各题冻结轮次（含该轮）的 **20,876 条记录**，包括 **2,939 条生成或修订得到的候选证明**和 **17,937 条内部自验证记录**。包内有两个文件：

- `events.jsonl`：每行是一条生成（`G`）、自验证（`V`）或修订（`R`）记录。自验证记录包含评分和评语。
- `manifest.json`：记录纳入轮次、逐题计数、六条最终证明的对应关系，以及 `events.jsonl` 的 SHA-256 校验值。

下表依据每题首轮预算为 128 的历史运行检查点，逐题统计至 `final_outputs.jsonl` 记录的冻结轮次（含该轮），保留未选中的候选和零分验证。G 和 R 分别统计首轮生成、后续修订得到的候选数，V 统计纳入轮次中的全部内部自验证记录。最终证明的自验证次数和均分仅针对该题选中的证明，其 ID 对应快照中的 `source_proof_id`。

| 题目编号 | 纳入轮次 | 生成候选（G） | 自验证记录（V） | 修订候选（R） | 冻结轮次 | 最终证明 ID | 最终证明自验证次数 | 最终证明内部均分（满分 1） |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| IMO2026-P1 | 1 | 128 | 700 | 0 | 1 | 11 | 64 | 1.0 |
| IMO2026-P2 | 1–5 | 128 | 4,711 | 512 | 5 | 21 | 64 | 1.0 |
| IMO2026-P3 | 1–7 | 128 | 5,376 | 768 | 7 | 37 | 16 | 0.71875 |
| IMO2026-P4 | 1 | 127 | 626 | 0 | 1 | 22 | 64 | 1.0 |
| IMO2026-P5 | 1 | 124 | 324 | 0 | 1 | 11 | 64 | 1.0 |
| IMO2026-P6 | 1–8 | 128 | 6,200 | 896 | 8 | 54 | 64 | 0.9609375 |
| **合计** | **23 个题目轮次** | **763** | **17,937** | **2,176** | — | — | — | — |

## 最终输出评分

每题满分 7 分，六题合计满分 42 分。

| 题目编号 | 人类专家打分 / 7 |
| --- | ---: |
| IMO2026-P1 | 7 |
| IMO2026-P2 | 7 |
| IMO2026-P3 | 1 |
| IMO2026-P4 | 7 |
| IMO2026-P5 | 7 |
| IMO2026-P6 | 3 |
| **合计 / 42** | **32** |

**人类专家评分合计 32/42，超过 [IMO 2026 官方金牌线](https://www.imo-official.org/editions/2026/) 29/42，共高出 3 分。**

GVR 内部验证分数（`0`、`0.5`、`1`）与上述 0–7 分评审量表相互独立。

## 运行

以下命令均在本目录执行，即父仓库中的 `eval/imo-harness/`。

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install .
```

| 预算方案 | 配置 | 每题首轮证明数 | 最大轮数 | 全局 API 并发数 |
| --- | --- | ---: | ---: | ---: |
| 小规模运行 | `configs/proof16-r3.json` | 16 | 3 | 16 |
| 保留结果对应预算 | `configs/proof128-r8.json` | 128 | 8 | 2400 |
| 完整运行 | `configs/proof512-r8.json` | 512 | 8 | 2400 |

`--config` 选择 GVR 策略、题目输入和随机种子，两种 provider 都直接使用 `configs/` 中的同一个文件。通过 `--provider mock` 或 `--provider http` 选择执行方式，默认值为 `mock`。HTTP 连接信息单独传入。

### Mock

```sh
imo-harness run --provider mock \
  --config configs/proof16-r3.json \
  --output outputs/mock16-r3

# 可选：运行完整的 proof512 配置。
imo-harness run --provider mock \
  --config configs/proof512-r8.json \
  --output outputs/mock512-r8
```

Mock 自动启动本地回环 HTTP 服务，使用相同的引擎和传输流程，无需 HTTP 端点配置或 API 密钥。Mock 证明文本和采样分数均为合成测试数据，不代表数学解题能力。

### 真实模型

使用与完整 Mock 命令相同的 GVR 配置，在命令行传入 HTTP 连接参数。将示例 URL 替换为模型服务 API 的基础地址（若服务要求则包含 `/v1`）；客户端会追加 `/chat/completions`。运行前在环境中设置 `MODEL_API_KEY`：

```sh
imo-harness run --provider http \
  --config configs/proof512-r8.json \
  --base-url "https://your-model-server/v1" \
  --model MiniCPM5-15B-A2.5B \
  --output outputs/http512-r8
```

`--model` 使用服务端的模型标识。可通过 `--key-env OTHER_API_KEY` 指定其他密钥环境变量，或通过 `--no-auth` 连接无需认证的端点。仅支持 Chat Completions（`api: chat`）。

### 复用 provider 连接配置

若要在不同 GVR 预算间复用模型端点，可创建独立的 provider 配置文件：

```sh
cp providers/http.example.json providers/http.local.json
```

在该文件中填写 `endpoint.base_url` 和 `endpoint.model`。它只包含连接设置：

| `endpoint` 下的字段 | 含义 | 默认值 |
| --- | --- | --- |
| `base_url` | API 基础地址。 | HTTP 模式必填 |
| `model` | 服务端模型标识。 | HTTP 模式必填；示例使用 `MiniCPM5-15B-A2.5B` |
| `api` | API 协议。 | `chat` |
| `key_env` | 存放 API 密钥的环境变量名；`null` 表示无需认证。 | `MODEL_API_KEY` |
| `connect_timeout` | 建立连接的超时秒数。 | 30 |
| `read_timeout` | 读取响应的超时秒数。 | 3900 |
| `max_attempts` | 每个逻辑请求跨重启累计的传输尝试上限。 | 1 |

同一个 provider 配置可同时用于 proof512 和 proof128：

```sh
imo-harness run --provider http \
  --config configs/proof512-r8.json \
  --provider-config providers/http.local.json \
  --output outputs/http512-r8

imo-harness run --provider http \
  --config configs/proof128-r8.json \
  --provider-config providers/http.local.json \
  --output outputs/http128-r8
```

连接设置按“内置默认值 → `--provider-config` → 显式 `--base-url`、`--model`、`--key-env` 或 `--no-auth`”的顺序生效。provider 文件不能包含 GVR `policy`、题目输入或策略随机种子。可选的请求设置（`wire_defaults`、`output_tokens`）及合成 Mock 控制参数（`mock`）也放在 provider 文件中；HTTP 模式会拒绝 Mock 专属控制参数。Mock 模式下，URL 和模型由本地服务确定，并关闭密钥读取，协议及传输设置仍然共用。Git 会忽略 `providers/*.local.json` 文件。

`problems` 路径相对于 GVR 配置文件解析。可通过 `--problems data/imo2026-problems.jsonl` 显式覆盖输入。真实运行必须指定 `--provider http` 并配置端点。

策略值按“包内默认值 → 配置文件 → 显式 `--set` 覆盖”的顺序生效。例如，追加 `--set api_concurrency=32` 可按服务容量调整并发数。也可按模型服务需要配置生成及验证的 token 上限；这些覆盖会改变本次运行配置。

### 运行产物与恢复

每次运行在 `--output` 下写入 `report.json`（结果和最终选稿）、`state.sqlite3`（检查点）及 `transport/`（完整请求/响应证据）。Mock 还在同一目录保存独立的 API 调用证据和摘要。使用相同配置、相同输出目录重新执行同一命令，即可从检查点恢复并复用已完成响应。配置、代码或模型发生变化时，应使用新的输出目录。
