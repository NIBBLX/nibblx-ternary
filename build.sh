#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$SCRIPT_DIR"

CXX="${CXX:-g++}"
ARCH_FLAGS="-march=native"
if [[ "$(uname -m)" == "aarch64" || "$(uname -m)" == "arm64" ]]; then
    if [[ "$(uname -s)" == "Darwin" ]]; then
        ARCH_FLAGS=""
    else
        ARCH_FLAGS="-mcpu=native"
    fi
fi

EXTRA_WARN=""
if "${CXX}" --version 2>&1 | grep -qi "g++\|gcc"; then
    EXTRA_WARN="-Wno-maybe-uninitialized"
fi

SHARED_EXT="so"
if [[ "$(uname -s)" == "Darwin" ]]; then
    SHARED_EXT="dylib"
fi

COMMON_FLAGS="-std=c++20 -O3 -fPIC -Wall -Wextra -Werror ${EXTRA_WARN} ${ARCH_FLAGS} -Iinclude"
STRICT_FP_FLAGS="-std=c++20 -O3 -fPIC -Wall -Wextra -Werror -fno-fast-math -ffp-contract=off ${ARCH_FLAGS} -Iinclude"

mkdir -p build

echo "[1/3] Compiling NIBBLX-Ternary v3.0 core objects with ${CXX}..."
${CXX} ${STRICT_FP_FLAGS} -c src/math_ops.cpp -o build/math_ops.o
for src in cpu_detect nblx_format kv_cache lm_head kernel_scalar kernel_avx2 kernel_avx512 kernel_neon kernel_dispatch transformer tokenizer model c_api; do
    ${CXX} ${COMMON_FLAGS} -c "src/${src}.cpp" -o "build/${src}.o"
done

OBJS="build/cpu_detect.o build/nblx_format.o build/math_ops.o build/kv_cache.o build/lm_head.o build/kernel_scalar.o build/kernel_avx2.o build/kernel_avx512.o build/kernel_neon.o build/kernel_dispatch.o build/transformer.o build/tokenizer.o build/model.o build/c_api.o"

echo "[2/3] Linking nibblx_tests, nibblx_bench, nibblx_cli, nibblx_server, and libnibblx.${SHARED_EXT}..."
${CXX} ${COMMON_FLAGS} tests/test_all.cpp ${OBJS} -pthread -o build/nibblx_tests
${CXX} ${COMMON_FLAGS} benchmarks/bench_all.cpp ${OBJS} -pthread -o build/nibblx_bench
${CXX} ${COMMON_FLAGS} cli/nibblx_cli.cpp ${OBJS} -pthread -o build/nibblx_cli
${CXX} ${COMMON_FLAGS} cli/nibblx_server.cpp ${OBJS} -pthread -o build/nibblx_server
${CXX} -shared ${OBJS} -pthread -o "build/libnibblx.${SHARED_EXT}"

echo "[3/3] Build complete! Targets: nibblx_tests, nibblx_bench, nibblx_cli, nibblx_server, libnibblx.${SHARED_EXT}"
