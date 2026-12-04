# IMO GVR Harness

[中文](README_cn.md)

A generation–verification–refinement (GVR) harness for the six IMO 2026 problems, with retained final proofs from **MiniCPM5-15B-A2.5B**. It provides a local synthetic mock for checking execution and a Chat Completions client for running a real model. Requires Python 3.10 or later.

## How GVR works

1. **Generate:** sample an initial pool of candidate proofs for each problem, with 512 proofs per problem by default, configurable via `n_proof_gen`.
2. **Verify:** review candidates repeatedly, filter invalid outputs, and rank candidates using internal verification results. The configured funnel starts with 4 reviews per candidate, extends the top 32 to 8 and the top 16 to 16; candidates with consistently perfect reviews receive up to 64 reviews.
3. **Refine:** use verification feedback to improve promising candidates. Later rounds refine up to 16 source proofs with 8 variants each, then repeat verification. A problem stops when a candidate reaches the configured internal solved threshold (64 scores of `1`) or its round budget is exhausted.

| Code | Responsibility |
| --- | --- |
| [src/imo_harness/engine.py](src/imo_harness/engine.py) — `MathEngine` | GVR scheduling, response application, refinement rounds, final selection, and engine checkpoint state. |
| [src/imo_harness/_math/core.py](src/imo_harness/_math/core.py) — `GVRMath` | Mathematical strategy: verification funnel, candidate ranking, and stopping rules. |
| [src/imo_harness/_math/templates.py](src/imo_harness/_math/templates.py) | Generation, verification, and refinement prompts. |
| [src/imo_harness/live.py](src/imo_harness/live.py) | Concurrent execution, checkpoint persistence, and response evidence. |
| [src/imo_harness/cli.py](src/imo_harness/cli.py) | The installed `imo-harness` entry point and configuration loading. |

## Data

| File | Contents |
| --- | --- |
| [data/imo2026-problems.jsonl](data/imo2026-problems.jsonl) | Six input records, each containing `problem_id` and the complete `question`. All three budget configurations use this file. |
| [data/imo2026-final-outputs/final_outputs.jsonl](data/imo2026-final-outputs/final_outputs.jsonl) | Six retained final proofs, one per problem; 128 initial candidates per problem and a maximum of 8 rounds. |
| [data/imo2026-gvr-process.tar.gz](data/imo2026-gvr-process.tar.gz) | Historical generation, self-verification, and refinement records through each problem's frozen round. |

Each final-output record has exactly five fields:

| Field | Type | Meaning |
| --- | --- | --- |
| `problem_id` | string | Problem identifier, `IMO2026-P1` through `IMO2026-P6`. |
| `source_proof_id` | integer | Candidate identifier in the source experiment for that problem; not a globally unique identifier. |
| `frozen_round` | integer | Round of the frozen checkpoint from which the final proof was retained; not necessarily the round in which it was generated. |
| `question` | string | Complete problem statement. |
| `proof` | string | Complete retained proof text. |

The two JSONL files have matching problem IDs and question text. Runs load only the IDs and questions; retained proofs and external grades are not inputs to the GVR loop. The final-output directory contains only this six-line JSONL. Treat the historical snapshot as read-only.

### Intermediate GVR data

The archive contains **20,876 records** from the same historical run through each problem's frozen round, inclusive: **2,939 generated or refined candidates** and **17,937 internal self-verification records**. It contains two files:

- `events.jsonl`: one generation (`G`), self-verification (`V`), or refinement (`R`) event per line. Verification records include scores and feedback.
- `manifest.json`: round coverage, per-problem counts, references to the six final proofs, and the SHA-256 checksum of `events.jsonl`.

The table uses checkpoints from the historical run with an initial budget of 128 candidates per problem. It counts records through the frozen round in `final_outputs.jsonl` for each problem, including unselected candidates and verifications scored zero. G and R count candidates from initial generation and later refinement, respectively; V counts all internal self-verification records within the included rounds. The verification count and mean for each final proof apply only to the selected candidate, whose ID is `source_proof_id` in the snapshot.

| Problem ID | Included rounds | Generated candidates (G) | Self-verification records (V) | Refined candidates (R) | Frozen round | Final proof ID | Final proof verifications | Final proof mean (max 1) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| IMO2026-P1 | 1 | 128 | 700 | 0 | 1 | 11 | 64 | 1.0 |
| IMO2026-P2 | 1–5 | 128 | 4,711 | 512 | 5 | 21 | 64 | 1.0 |
| IMO2026-P3 | 1–7 | 128 | 5,376 | 768 | 7 | 37 | 16 | 0.71875 |
| IMO2026-P4 | 1 | 127 | 626 | 0 | 1 | 22 | 64 | 1.0 |
| IMO2026-P5 | 1 | 124 | 324 | 0 | 1 | 11 | 64 | 1.0 |
| IMO2026-P6 | 1–8 | 128 | 6,200 | 896 | 8 | 54 | 64 | 0.9609375 |
| **Total** | **23 problem-rounds** | **763** | **17,937** | **2,176** | — | — | — | — |

## Final-output scores

Each problem is scored out of 7, for a maximum total of 42.

| Problem ID | Human expert score / 7 |
| --- | ---: |
| IMO2026-P1 | 7 |
| IMO2026-P2 | 7 |
| IMO2026-P3 | 1 |
| IMO2026-P4 | 7 |
| IMO2026-P5 | 7 |
| IMO2026-P6 | 3 |
| **Total / 42** | **32** |

The **total score from human expert grading is 32/42, exceeding the [official IMO 2026 gold-medal cutoff](https://www.imo-official.org/editions/2026/) of 29/42 by 3 points**.

GVR's internal verifier scores (`0`, `0.5`, `1`) are separate from the 0–7 assessment scale.

## Run

Run the commands below from this directory (`eval/imo-harness/` in the parent repository).

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install .
```

| Budget | Configuration | Initial proofs per problem | Maximum rounds | Global API concurrency |
| --- | --- | ---: | ---: | ---: |
| Small run | `configs/proof16-r3.json` | 16 | 3 | 16 |
| Retained-output budget | `configs/proof128-r8.json` | 128 | 8 | 2400 |
| Full run | `configs/proof512-r8.json` | 512 | 8 | 2400 |

`--config` selects the GVR strategy, problem input, and random seed. Both providers use the same file in `configs/`. Select execution with `--provider mock` or `--provider http`; the default is `mock`. HTTP connection settings are supplied separately.

### Mock

```sh
imo-harness run --provider mock \
  --config configs/proof16-r3.json \
  --output outputs/mock16-r3

# Optional: exercise the full proof512 configuration.
imo-harness run --provider mock \
  --config configs/proof512-r8.json \
  --output outputs/mock512-r8
```

Mock starts a local loopback HTTP service automatically and exercises the same engine and transport path. It requires no HTTP endpoint configuration or API key. Mock proof text and sampled scores are synthetic test data, not mathematical performance results.

### Real model

Use the same GVR configuration as the full Mock command and supply the HTTP connection parameters on the command line. Replace the example URL with your serving API base URL (including `/v1` if required); the client appends `/chat/completions`. Set `MODEL_API_KEY` in your environment before running:

```sh
imo-harness run --provider http \
  --config configs/proof512-r8.json \
  --base-url "https://your-model-server/v1" \
  --model MiniCPM5-15B-A2.5B \
  --output outputs/http512-r8
```

`--model` is the server's model identifier. Use `--key-env OTHER_API_KEY` to select a different credential environment variable, or `--no-auth` for an endpoint without authentication. Only Chat Completions (`api: chat`) is supported.

### Reusable provider settings

To reuse a model endpoint across different GVR budgets, create a provider settings file:

```sh
cp providers/http.example.json providers/http.local.json
```

Edit `endpoint.base_url` and `endpoint.model` in that file. It contains connection settings only:

| Field under `endpoint` | Meaning | Default |
| --- | --- | --- |
| `base_url` | API base URL. | Required for HTTP |
| `model` | Server model identifier. | Required for HTTP; the example uses `MiniCPM5-15B-A2.5B` |
| `api` | API protocol. | `chat` |
| `key_env` | Environment variable containing the API key; `null` disables authentication. | `MODEL_API_KEY` |
| `connect_timeout` | Connection timeout in seconds. | 30 |
| `read_timeout` | Read timeout in seconds. | 3900 |
| `max_attempts` | Transport attempt budget per logical request across restarts. | 1 |

The same provider file can serve both proof512 and proof128:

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

Connection settings follow this precedence: built-in defaults, then `--provider-config`, then explicit `--base-url`, `--model`, `--key-env` or `--no-auth`. The provider file cannot contain GVR `policy`, problem input, or the strategy seed. Optional request settings (`wire_defaults`, `output_tokens`) and synthetic Mock controls (`mock`) belong in the provider file; HTTP mode rejects Mock-only controls. In Mock mode, the URL and model are assigned to the local service and credential lookup is disabled, while protocol and transport settings remain shared. Files matching `providers/*.local.json` are ignored by Git.

The `problems` path is resolved relative to the GVR configuration file. Use `--problems data/imo2026-problems.jsonl` for an explicit input override. Real runs require `--provider http` and a configured endpoint.

Policy values come from packaged defaults, then the configuration, then explicit `--set` overrides. For example, append `--set api_concurrency=32` to adjust concurrency to your server. Configure generation and verification token limits for the serving model as needed; these overrides change the selected run configuration.

### Run outputs and recovery

Each run writes `report.json` (results and selected proofs), `state.sqlite3` (checkpoints), and `transport/` (complete request/response evidence) beneath `--output`. Mock also writes its independent API call evidence and summary there. Rerun the same command with the same configuration and output directory to recover from checkpoints and reuse completed responses. Use a new output directory when changing the configuration, code, or model.
