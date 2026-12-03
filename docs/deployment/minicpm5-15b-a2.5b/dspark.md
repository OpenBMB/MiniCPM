# DSpark decoding for MiniCPM5-15B-A2.5B

DSpark uses the matching small draft model to propose multiple tokens and the target model to verify them together. Accepted prefixes reduce the number of target decode iterations needed to produce a response. Draft inference, verification and additional memory also cost time, so enable it when measured decoding improves for your workload.

Use the matching MiniCPM5-15B-A2.5B draft in the format required by the runtime. The draft is a separate model, not a quantized copy of the target. Quantizing the target can change its agreement with the draft; tune each target precision separately. Target verification remains active.

## Choose the number of draft tokens

The released draft provides up to seven proposals per step. Compare these settings where the runtime exposes a proposal cap:

- **2 tokens:** A conservative candidate when acceptance is low, the target is quantized, or replies are short. It limits verification of proposals likely to be discarded.
- **4 tokens:** An intermediate candidate when two tokens help and accepted prefixes frequently reach that limit.
- **7 tokens:** Try the full block for long generations at low concurrency when many proposals are accepted and the target decode dominates latency.
- **Target only:** Keep this baseline. Very short tool replies, high concurrency that already saturates the GPU, or memory pressure can make drafting slower than ordinary decoding.

These are starting points, not measured universal optima. Larger caps can amortize target decoding over more accepted tokens, but rejected suffixes waste verification work. A smaller cap does not necessarily reduce all draft computation: a block-based draft may still compute the full block before truncation. Measure total decoding time rather than choosing the largest acceptance percentage.

## Configure each runtime

- [llama.cpp](llama_cpp.md#4-speculative-decoding-with-dspark-optional): `--spec-draft-n-max N` caps draft tokens. The target and draft each use a GGUF file.
- [LM Studio](lmstudio.md#8-enable-dspark-with-tool-calling): the supplied JavaScript loading helper uses `DRAFT_N_MAX=N` to pass that same llama.cpp option through `llamaCppArgumentsOverride`. Select the custom backend and reload the model when changing load-time options. Tool calling uses the same LM Studio API with or without DSpark.
- [vLLM](vllm.md#speculative-decoding-with-dspark): set `num_speculative_tokens` in `--speculative-config` with `method: "dspark"` and the matching draft model.
- [MLX-VLM](mlx.md#speculative-decoding-with-dspark-optional): pass the matching draft with `--draft-model`. Its optional `--draft-block-size` includes one target position; a width of 8 allows up to seven draft tokens.
- [SGLang](sglang.md#speculative-decoding-with-dspark): the documented launch reads block size from the draft configuration. Keep the matching checkpoint configuration; do not translate another framework's proposal cap into a different checkpoint block size. Compare DSpark enabled versus disabled unless the selected SGLang version documents an independent proposal limit.

For llama.cpp, `--spec-draft-p-min` controls confidence-based truncation of a proposal. Zero disables that cutoff, while target verification still decides which tokens can be emitted. It is different from the target's `min_p` sampling filter. Keep the model card's target sampling settings fixed while tuning draft settings; see the [sampling explanation](llama_cpp.md#3-start-the-server).

## Decide whether DSpark helps

Compare target-only serving and DSpark with the same target precision, prompts, output budget, sampling settings, context lengths, device placement and concurrency. Warm up each configuration before measuring. For interactive use, compare decode latency or inter-token latency; for a shared service, compare total output throughput and tail request latency at the intended concurrency. Account for actual generated token counts, early stopping and tool-call pauses.

Check runtime logs or metrics for proposed and accepted draft tokens, and whether the target and draft fit without extra CPU offload or swapping. Acceptance proves the draft contributed; it does not by itself establish a speedup. Keep a configuration only when its wall-clock measurements improve the intended workload, and retain representative answer-quality checks when changing target quantization.
