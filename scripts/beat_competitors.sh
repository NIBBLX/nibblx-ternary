#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
ROOT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$ROOT_DIR"

MODEL="${1:-./bitnet_2b4t.nblx}"
TOK="${2:-./bitnet_2b4t.ntok}"
THREADS="${3:-4}"
MAX_TOKENS="${4:-64}"
PROMPT="${5:-Explain why 1.58-bit ternary neural networks run faster on CPUs than FP16 models in 4 bullet points.}"

BITNET_CPP_CLI="${BITNET_CPP_CLI:-$HOME/BitNet/build/bin/llama-cli}"
BITNET_CPP_GGUF="${BITNET_CPP_GGUF:-$HOME/BitNet/models/BitNet-b1.58-2B-4T/ggml-model-i2_s.gguf}"
LLAMA_CPP_CLI="${LLAMA_CPP_CLI:-$HOME/llama.cpp/build/bin/llama-cli}"
LLAMA_CPP_GGUF="${LLAMA_CPP_GGUF:-$BITNET_CPP_GGUF}"

if [ ! -x "./build/nibblx_cli" ]; then
    echo "Building NIBBLX-Ternary v3.0..."
    ./build.sh
fi

if [ ! -f "$MODEL" ] || [ ! -f "$TOK" ]; then
    echo "ERROR: Model ($MODEL) or tokenizer ($TOK) not found."
    echo "Usage: ./scripts/beat_competitors.sh [model.nblx] [tokenizer.ntok] [threads] [max_tokens]"
    exit 1
fi

echo "========================================================================"
echo "  NIBBLX-Ternary v3.0 Head-to-Head Competitor Proof Harness"
echo "========================================================================"
echo "Host CPU   : $(grep -m1 'model name' /proc/cpuinfo 2>/dev/null | cut -d: -f2 | xargs || uname -m)"
echo "Threads    : $THREADS"
echo "Max Tokens : $MAX_TOKENS"
echo "Model Disk : $(du -Lh "$MODEL" | cut -f1) ($MODEL)"
echo "========================================================================"
echo ""

run_nibblx() {
    local label="$1"
    local spec_k="$2"
    local spec_mode="$3"
    local thr="$4"
    local out
    out="$(./build/nibblx_cli \
        --model "$MODEL" \
        --tokenizer "$TOK" \
        --chat \
        --threads "$thr" \
        --speculate "$spec_k" \
        --speculate-mode "$spec_mode" \
        --max-tokens "$MAX_TOKENS" \
        --repeat-penalty 1.0 --ignore-eos \
        --prompt "$PROMPT" 2>&1)"
    local stats
    stats="$(echo "$out" | grep '\[STATS\]' | tail -n 1)"
    local prefill decode rss spec
    prefill="$(echo "$stats" | sed -n 's/.*prompt=[0-9]* tok ([^,]*, \([0-9.]* tok\/s\)).*/\1/p')"
    decode="$(echo "$stats" | sed -n 's/.*decode=[0-9]* tok ([^,]*, \([0-9.]* tok\/s\)).*/\1/p')"
    rss="$(echo "$stats" | sed -n 's/.*Peak RSS=\([0-9.]* MB\).*/\1/p')"
    spec="$(echo "$stats" | sed -n 's/.*spec=\([^ ]*\).*/\1/p')"
    printf "%-32s | %-12s | %-12s | %-10s | %s\n" "$label" "${prefill:-N/A}" "${decode:-N/A}" "${rss:-N/A}" "${spec:-0/0}"
}

printf "%-32s | %-12s | %-12s | %-10s | %s\n" "Engine / Config" "Prefill" "Decode" "Peak RSS" "Spec Acc"
printf "%-32s-+-%-12s-+-%-12s-+-%-10s-+-%s\n" "--------------------------------" "------------" "------------" "----------" "----------"

# Warm up OS page cache once
./build/nibblx_cli --model "$MODEL" --tokenizer "$TOK" --chat --threads "$THREADS" --speculate 0 --max-tokens 4 --prompt "Hi" >/dev/null 2>&1 || true

run_nibblx "NIBBLX v3.0 (${THREADS}T, spec=0)"       0 off        "$THREADS"
run_nibblx "NIBBLX v3.0 (${THREADS}T, ngram K=4)"   4 ngram      "$THREADS"
run_nibblx "NIBBLX v3.0 (${THREADS}T, hybrid K=4)"  4 hybrid     "$THREADS"
run_nibblx "NIBBLX v3.0 (6T, spec=0)"               0 off        6

# Optional real baseline 1: microsoft/BitNet (bitnet.cpp)
if [ -x "$BITNET_CPP_CLI" ] && [ -f "$BITNET_CPP_GGUF" ]; then
    tmp_bn="$(mktemp)"
    /usr/bin/time -v "$BITNET_CPP_CLI" -m "$BITNET_CPP_GGUF" -p "$PROMPT" -n "$MAX_TOKENS" -t "$THREADS" --no-display-prompt >"$tmp_bn" 2>&1 || true
    bn_prefill="$(grep -E 'prompt eval time' "$tmp_bn" | sed -n 's/.*(\([0-9.]*\) tokens per second).*/\1 tok\/s/p' | tail -n 1)"
    bn_decode="$(grep -E '^llama_perf_context_print:.*eval time' "$tmp_bn" | grep -v 'prompt' | sed -n 's/.*(\([0-9.]*\) tokens per second).*/\1 tok\/s/p' | tail -n 1)"
    bn_rss_kb="$(grep 'Maximum resident set size' "$tmp_bn" | awk '{print $NF}')"
    bn_rss="$(awk -v kb="${bn_rss_kb:-0}" 'BEGIN { printf "%.1f MB", kb/1024.0 }')"
    printf "%-32s | %-12s | %-12s | %-10s | %s\n" "microsoft/BitNet (${THREADS}T, GGUF)" "${bn_prefill:-N/A}" "${bn_decode:-N/A}" "$bn_rss" "N/A"
    rm -f "$tmp_bn"
else
    echo ""
    echo "[INFO] Official microsoft/BitNet binary not detected at: $BITNET_CPP_CLI"
    echo "       To run direct side-by-side comparison, set BITNET_CPP_CLI and BITNET_CPP_GGUF env vars."
fi

# Optional real baseline 2: llama.cpp
if [ -x "$LLAMA_CPP_CLI" ] && [ -f "$LLAMA_CPP_GGUF" ]; then
    tmp_lc="$(mktemp)"
    /usr/bin/time -v "$LLAMA_CPP_CLI" -m "$LLAMA_CPP_GGUF" -p "$PROMPT" -n "$MAX_TOKENS" -t "$THREADS" --no-display-prompt >"$tmp_lc" 2>&1 || true
    lc_prefill="$(grep -E 'prompt eval time' "$tmp_lc" | sed -n 's/.*(\([0-9.]*\) tokens per second).*/\1 tok\/s/p' | tail -n 1)"
    lc_decode="$(grep -E 'eval time' "$tmp_lc" | grep -v 'prompt' | sed -n 's/.*(\([0-9.]*\) tokens per second).*/\1 tok\/s/p' | tail -n 1)"
    lc_rss_kb="$(grep 'Maximum resident set size' "$tmp_lc" | awk '{print $NF}')"
    lc_rss="$(awk -v kb="${lc_rss_kb:-0}" 'BEGIN { printf "%.1f MB", kb/1024.0 }')"
    printf "%-32s | %-12s | %-12s | %-10s | %s\n" "llama.cpp (${THREADS}T, GGUF)" "${lc_prefill:-N/A}" "${lc_decode:-N/A}" "$lc_rss" "N/A"
    rm -f "$tmp_lc"
fi

echo ""
echo "========================================================================"
echo "  Cold-Cache 30-Layer Architectural Benchmark (NIBBLX vs bitnet.cpp)"
echo "========================================================================"
./build/nibblx_bench "$THREADS"
