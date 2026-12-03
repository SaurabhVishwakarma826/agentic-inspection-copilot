# Agentic Inspection Copilot

An agent system that answers road-inspection questions by querying data, looking at images, reading maintenance standards and drafting reports, with a human approving anything that acts.

## Phase 0: GPU inference server
Status: in progress

### Exit criteria
- p50/p95 latency and throughput at 1, 4 and 16 concurrent requests, vLLM vs Ollama
- Chat turn under 5 s: 1 request, ~500-token prompt, 200-token answer, temperature 0
- Measured peak VRAM for every model
