# Agentic Inspection Copilot

An agent system that answers road-inspection questions by querying data, looking at images, reading maintenance standards and drafting reports, with a human approving anything that acts.

## Phase 0: GPU inference server
Status: in progress

### Exit criteria
- p50/p95 latency and throughput at 1, 4 and 16 concurrent requests, vLLM vs Ollama
- Chat turn under 5 s: 1 request, ~500-token prompt, 200-token answer, temperature 0
- Measured peak VRAM for every model

### Measurements so far
Setup: RTX 4060 Ti 16 GB, vLLM 0.34.0, Qwen2.5-7B-Instruct-AWQ, `--gpu-memory-utilization 0.60`, `--max-model-len 8192`

| What | Value |
|---|---|
| Weights in VRAM | 5.29 GiB |
| KV cache | 3.27 GiB ≈ 61,200 tokens (calculated), ≈ 7.5 full 8k-token requests |
| vLLM working memory | ~1.04 GiB |
| 1 request, 51-token prompt, 162-token answer | TTFT 41 ms, 54.5 tokens/s, 2.99 s total |
| Decode speed vs bandwidth ceiling (~65 tokens/s) | ~84% |

### Quantization on Qwen2.5-3B-Instruct (vLLM 0.34.0, 1 request, temperature 0)
| Version | Decode tok/s | vs BF16 | WikiText-2 perplexity | vs BF16 | % of bandwidth ceiling (est.) |
|---|---|---|---|---|---|
| BF16 | 42.3 | 1.0× | 9.510 | none | ~91% |
| FP8 (converted at load) | 66.7 | 1.6× | 9.592 | +0.9% | ~79% |
| AWQ 4-bit | 113.8 | 2.7× | 10.137 | +6.6% | ~81% |
| GPTQ 4-bit | 114.5 | 2.7× | 10.241 | +7.7% | ~82% |

Decision: 7B stays AWQ. FP8 7B would need ~8.1 GiB of weights and decode at ~30 tok/s, missing the 5 s target. Final quality check: the Phase 2 tool-call eval.

### vLLM load test: Qwen2.5-7B-Instruct-AWQ
Closed loop, 60 requests per level, ~535 tokens in / 200 out, temperature 0. Raw data: `results/load_vllm_qwen7b_20261204_235519.json`

| Concurrent | TTFT p50 / p95 (s) | Latency p50 / p95 (s) | Decode tok/s per user | Total tok/s | Req/s |
|---|---|---|---|---|---|
| 1 | 0.18 / 0.18 | 3.69 / 3.69 | 56.8 | 54.5 | 0.27 |
| 4 | 0.70 / 0.70 | 4.33 / 4.33 | 54.9 | 184.9 | 0.92 |
| 16 | 1.50 / 2.78 | 6.75 / 7.46 | 39.4 | 457.3 | 2.29 |

- Exit check (1 request): 3.69 s p50 → **PASS** (< 5 s). At 16 concurrent, 6.75 s would fail.
- Prefill ≈ 2,900 tok/s vs decode 56.8 tok/s (~50×).
- Decode capacity at 16 users = 630 tok/s (11× one user); measured 457 because ~¼ of the time goes to reading prompts.
- Prefix caching (identical prompt, 1 request): TTFT 0.183 → 0.024 s; decode unchanged.
- Caveat: fixed 200-token answers keep requests in lockstep waves; random arrivals are tested in Phase 10.