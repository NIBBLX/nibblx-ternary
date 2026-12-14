#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$SCRIPT_DIR"

echo "=== [1/6] Release Build (-O3 -Wall -Wextra -Werror) ==="
"$SCRIPT_DIR/build.sh"

echo ""
echo "=== [2/6] Release Unit Tests (8/8 Bit-Exact Suite) ==="
./build/nibblx_tests

echo ""
echo "=== [3/6] ASan + UBSan Build & Verification ==="
g++ -std=c++20 -O1 -g -fsanitize=address,undefined -Wall -Wextra -Werror -Wno-maybe-uninitialized -march=native \
    -Iinclude \
    tests/test_all.cpp \
    src/cpu_detect.cpp src/nblx_format.cpp src/math_ops.cpp src/kv_cache.cpp src/lm_head.cpp \
    src/kernel_scalar.cpp src/kernel_avx2.cpp src/kernel_avx512.cpp src/kernel_neon.cpp \
    src/kernel_dispatch.cpp src/transformer.cpp src/tokenizer.cpp src/model.cpp src/c_api.cpp \
    -pthread -o build/nibblx_tests_asan
./build/nibblx_tests_asan

echo ""
echo "=== [4/6] Synthetic v2.0 .nblx + .ntok Generation ==="
python3 tools/convert_to_nblx.py --synthetic --layers 2 --hidden 256 --intermediate 640 --vocab 512 \
    --output build/synth_v20.nblx --tokenizer-out build/synth_v20.ntok

echo ""
echo "=== [5/6] nibblx_cli v2.0 End-to-End Inference Smoke Test (Batched Prefill + Speculative Decode) ==="
./build/nibblx_cli \
    --model build/synth_v20.nblx \
    --tokenizer build/synth_v20.ntok \
    --prompt "Hello NIBBLX Hello NIBBLX Hello" \
    --max-tokens 16 \
    --speculate 4 \
    --ignore-eos \
    --threads 2

echo ""
echo "=== [6/6] Shared Library C-ABI & OpenAI Server Binary Check ==="
test -f build/libnibblx.so
test -x build/nibblx_server
nm -D build/libnibblx.so | grep -E "nibblx_version|nibblx_engine_create|nibblx_engine_generate|nibblx_engine_destroy"

echo ""
echo "=== ALL 6 VERIFICATION GATES PASSED ==="
