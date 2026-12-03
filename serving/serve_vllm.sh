#!/usr/bin/env bash
# Start vLLM serving Qwen2.5-7B-Instruct (AWQ 4-bit) on this machine only
set -euo pipefail
cd "$(dirname "$0")/.."
source .venvs/vllm/bin/activate

vllm serve Qwen/Qwen2.5-7B-Instruct-AWQ \
  --served-model-name qwen7b \
  --host 127.0.0.1 \
  --port 8000 \
  --gpu-memory-utilization 0.60 \
  --max-model-len 8192
