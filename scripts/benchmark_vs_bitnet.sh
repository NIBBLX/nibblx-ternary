#!/usr/bin/env bash
set -euo pipefail

# Head-to-head real model benchmark: NIBBLX-Ternary v1.1 vs official microsoft/BitNet (bitnet.cpp)
# Usage:
#   bash scripts/benchmark_vs_bitnet.sh /path/to/bitnet_2b4t.nblx /path/to/bitnet_2b4t.ntok [threads] [bitnet_llama_cli_path] [bitnet_gguf_path]

NBLX_MODEL="${1:-}"
NTOK_FILE="${2:-}"
THREADS="${3:-4}"
BITNET_CLI="${4:-}"
BITNET_GGUF="${5:-}"
PROMPT="Explain ternary neural networks and CPU memory bandwidth in three concise sentences."
MAX_TOKENS=64

if [[ -z "$NBLX_MODEL" || ! -f "$NBLX_MODEL" ]]; then
    echo "Usage: bash scripts/benchmark_vs_bitnet.sh <model.nblx> <tokenizer.ntok> [threads=4] [bitnet_llama_cli] [bitnet.gguf]"
    exit 1
fi

if [[ ! -x ./build/nibblx_cli ]]; then
    bash build.sh
fi

echo "================================================================"
echo "  NIBBLX-Ternary v1.1 Real-Model Benchmark (threads=$THREADS)"
echo "================================================================"
./build/nibblx_cli \
    --model "$NBLX_MODEL" \
    --tokenizer "$NTOK_FILE" \
    --prompt "$PROMPT" \
    --max-tokens "$MAX_TOKENS" \
    --threads "$THREADS" \
    --ctx 4096 \
    --shortlist 4096

if [[ -n "$BITNET_CLI" && -x "$BITNET_CLI" && -n "$BITNET_GGUF" && -f "$BITNET_GGUF" ]]; then
    echo ""
    echo "================================================================"
    echo "  Official microsoft/BitNet (bitnet.cpp) Baseline (threads=$THREADS)"
    echo "================================================================"
    /usr/bin/time -f "Peak RSS: %M KB" \
        "$BITNET_CLI" -m "$BITNET_GGUF" -p "$PROMPT" -n "$MAX_TOKENS" -t "$THREADS" -c 4096 --temp 0
else
    echo ""
    echo "Note: Pass [bitnet_llama_cli] and [bitnet.gguf] as args 4 and 5 to run side-by-side microsoft/BitNet baseline."
fi
