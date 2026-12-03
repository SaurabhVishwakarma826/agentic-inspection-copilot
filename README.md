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
