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
