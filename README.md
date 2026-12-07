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

### VRAM per model (vLLM 0.34.0, `gpu_memory_utilization` 0.60 ≈ 9.6 GiB budget)
| Model | Weights | KV cache | Working memory | KV capacity (tokens, calculated) |
|---|---|---|---|---|
| Qwen2.5-7B-Instruct-AWQ | 5.29 GiB | 3.27 GiB | 1.04 GiB | ~61,200 at 56 KB/token (to be confirmed via /metrics) |
| Qwen2.5-3B-Instruct BF16 | 5.79 GiB | 2.69 GiB | 1.12 GiB | ~78,400 at 36 KB/token |
| Qwen2.5-3B-Instruct FP8 | 3.23 GiB | 5.24 GiB | 1.13 GiB | ~152,600 |
| Qwen2.5-3B-Instruct AWQ | 1.95 GiB | 6.56 GiB | 1.09 GiB | ~191,100 |
| Qwen2.5-3B-Instruct GPTQ-Int4 | 1.95 GiB | 6.56 GiB | 1.09 GiB | ~191,100 |

Rule: budget = weights + ~1.1 GiB working memory + KV cache. 3B rows come from offline runs with `max_model_len` 2048.

### Ollama vs vLLM: Qwen2.5-7B-Instruct, same session, same script
vLLM 0.34.0 with AWQ; Ollama with `qwen2.5:7b-instruct-q4_K_M` (GGUF), context 4096. ~535 tokens in / 200 out, temperature 0, 60 requests per level.

| Server | Users | TTFT p50 / p95 (s) | Latency p50 / p95 (s) | Decode tok/s per user | Total tok/s |
|---|---|---|---|---|---|
| vLLM | 1 | 0.18 / 0.18 | 3.69 / 3.69 | 56.8 | 54.2 |
| vLLM | 4 | 0.70 / 0.70 | 4.33 / 4.33 | 54.9 | 184.9 |
| vLLM | 16 | 1.50 / 2.78 | 6.75 / 7.46 | 39.4 | 457.3 |
| Ollama, default (1 slot) | 1 | 0.14 / 0.15 | 3.60 / 3.61 | 57.5 | 55.5 |
| Ollama, default (1 slot) | 4 | 10.95 / 14.78 | 14.40 / 18.23 | 57.5 | 54.6 |
| Ollama, default (1 slot) | 16 | 54.15 / 54.21 | 57.60 / 57.67 | 57.5 | 55.5 |

- 1 user: a tie (Ollama 2% faster end to end), and Ollama uses ~4.7 GB of VRAM vs vLLM's ~10 GB reservation.
- 16 users on Ollama defaults: requests queue. Little's law predicts 16 ÷ 0.28 req/s ≈ 57 s; measured 57.6 s. vLLM: 8.2× the throughput, 36× lower TTFT.
- Pending: Ollama with 16 slots, to separate the default setting from the engine.

### Ollama with 16 slots (`OLLAMA_NUM_PARALLEL=16`), Ollama 0.40.21
| Users | TTFT p50 / p95 (s) | Latency p50 / p95 (s) | Decode tok/s per user | Total tok/s |
|---|---|---|---|---|
| 1 | 0.15 / 0.16 | 3.61 / 3.63 | 57.5 | 55.4 |
| 4 | 0.61 / 0.63 | 4.48 / 8.10 | 51.6 | 147.1 |
| 16 | 1.33 / 2.64 | 7.86 / 9.20 | 30.5 | 394.2 |

- One setting closed most of the gap: at 16 users vLLM leads by 1.16× throughput (was 8.2× vs Ollama defaults).
- vLLM keeps a better tail (p95 7.46 vs 9.20 s at 16 users); Ollama has the lowest TTFT.
- Ollama VRAM: 4.8 GB with 1 slot, 8.7 GB with 16 slots (16 × 4,096 tokens booked in advance; longer prompts are cut).

## Phase 0 conclusion
Serving engine for this project: **vLLM** (shared KV memory for long agent contexts, better tail latency, multi-LoRA serving for Phase 8). Ollama is a valid choice for one developer.
Vision-model VRAM check deferred to Phase 6.