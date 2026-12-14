# NIBBLX-Ternary v1.0 Architecture

## 1. Design Philosophy
Autoregressive LLM decoding (`batch=1`) on CPUs is strictly **DRAM bandwidth-bound**. `NIBBLX-Ternary` attacks every component of the per-token DRAM read budget simultaneously:
1. **Ternary Body Weights:** Register-tiled `Mode 0 (TL2_ALIGNED, 1.667 bpw)` and zero-shift `Mode 1 (SHERRY_125, 1.250 bpw)`.
2. **FFN `down_proj` (25.5% of body):** `Mode 2 (COL_MAJOR_RELU2_SKIP)` exploits `BitNet b1.58`'s native `ReLU²` ~70% activation sparsity to skip DRAM reads entirely for zero activations.
3. **128K Vocabulary LM Head:** 2-Stage Coarse-to-Fine Shortlist (`1-bit XNOR+POPCNT` screening $\to$ exact `Q4_0` Top-K rescoring) cuts LM Head DRAM traffic from `176.1 MB` to `45.25 MB`.
4. **KV Cache:** Hadamard 3-Bit KV Cache with Hybrid Sink (4) + Recent (64) FP32 windows cuts 4K context KV RAM from `300.0 MB` to `75.59 MB`.

## 2. Unified 20-Byte/Group SIMD LUT Engine (`Mode 0` & `Mode 1`)
Both `TL2_ALIGNED` (3 cols/group) and `SHERRY_125` (4 cols/group) share the exact same **64-byte aligned, 32-row tiled, 20-byte/group** memory layout:
- **Bytes `0..15`:** 32 packed 4-bit unsigned LUT indices (rows `0..15` in low nibbles, rows `16..31` in high nibbles).
- **Bytes `16..19`:** 32-bit sign mask (`1` = negate LUT value, `0` = keep positive).
- **Shared LUT Pre-Build:** Built once per GEMV in `gemv_int32()` and shared read-only across all worker threads.
- **2-Tile (64-Row) Register Tiling (`gemv_lut20_avx2`):** Processes two 32-row tiles simultaneously, reusing each `vbroadcasti128` LUT load across 64 rows with zero cross-lane shuffles and `_mm_prefetch` ahead of the stream.

## 3. Row-Tiled Column-Major `ReLU²` Skipping (`Mode 2`)
- Output rows are partitioned into thread-disjoint **64-row tiles** (16 bytes per column per tile, 64-byte aligned).
- Before dispatching to worker threads, `gemv_int32()` pre-compacts non-zero activations into `(nz_idx[], nz_val[])`.
- Worker threads iterate *only* over `0..nnz-1`, achieving **zero branch mispredictions**, **zero locks**, **zero inter-thread reductions**, and **100% DRAM skip** on zero activations.

## 4. Determinism & Memory Safety
- **Zero `PDEP`/`PEXT`/`VPEXPAND`:** Runs at full speed on AMD Zen 1/2, budget Intel laptops, and ARMv8.2 NEON phones.
- **Bit-Exact INT32 Hot Loop:** `int16_t` accumulators flush into `int32_t` every 64 groups (LUT20) or 255 non-zeros (Mode 2) — overflow-free and 0-bit identical across Scalar, AVX2, AVX-512, and ARM NEON.
- **Strict IEEE-754 Non-Linearities:** `src/math_ops.cpp` (`RMSNorm`, `RoPE`, `Softmax`, `ReLU²`, `FWHT`) is compiled with `-fno-fast-math -ffp-contract=off`.
- **Verified Clean:** Passes AddressSanitizer + UndefinedBehaviorSanitizer (`-fsanitize=address,undefined`) and `-O3 -Wall -Wextra -Werror`.
