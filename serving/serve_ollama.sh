#!/usr/bin/env bash
# Start Ollama in the foreground on this machine only.
# Usage: ./serving/serve_ollama.sh            -> Ollama's default slots
#        ./serving/serve_ollama.sh 16         -> 16 parallel slots
set -euo pipefail
export OLLAMA_HOST=127.0.0.1:11434
export OLLAMA_CONTEXT_LENGTH=4096     # pin the default so both runs match
if [ $# -ge 1 ]; then
  export OLLAMA_NUM_PARALLEL="$1"
fi
exec ollama serve