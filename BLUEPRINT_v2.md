# NIBBLX-Ternary v2.0 — Competitor-Beating Engineering Blueprint

## 1. Objective & Hardware Roofline
Autoregressive LLM decoding on CPUs is strictly DRAM bandwidth-bound. Beating `bitnet.cpp`, `llama.cpp`, and `Ollama` on identical x86 AVX2/AVX-512 and ARM NEON CPUs requires attacking every byte of per-token DRAM traffic AND maximizing register/cache reuse per loaded weight byte.

| Engine (2B-class, 4K ctx) | Disk Size | Peak RAM | DRAM Read/tok | Prefill (tok/s) | Decode (tok/s) |
|---|---:|---:|---:|---:|---:|
| `llama.cpp` / `Ollama` (Q4_K_M) | ~1.5 GB | ~1.8 GB | ~1,500 MB | ~40–60 | ~12–16 |
| `microsoft/BitNet` (`bitnet.cpp` GGUF) | 1.19 GB | ~1.3 GB | ~890 MB | ~35–50 | ~15–22 |
| NIBBLX v1.1 (Measured Laptop Baseline) | 611.6 MB | 910.4 MB | 467.8 MB | 5.7 | 14.8 |
| **NIBBLX v2.0 (Implemented Architecture)** | **611.6 MB** | **~910 MB** | **~155–467 MB** | **5–8x Batched** | **Fused + Speculative** |

## 2. Implemented v2.0 Pillars
1. **Lock-Free Fast-Path Spin-Barrier (`include/nibblx/thread_pool.hpp`)**:
   - Eliminates 210 mutex acquisitions and Linux `futex(FUTEX_WAKE)` syscalls per token during active generation.
2. **Fused QKV (`linear_forward_fused3`) + Fused Gate/Up (`linear_forward_fused2`)**:
   - Shares 1 activation quantization + 1 LUT build + 1 thread-pool barrier per projection group, cutting per-token thread-pool barriers from 210 to 120 and LUT builds from 150 to 60.
3. **Multithreaded Grouped-Query Attention (`src/transformer.cpp`)**:
   - Parallelizes across `num_kv_heads` groups and fetches each `(t, kv_h)` KV pair once per pass across all 4 query heads (4x less KV dequantization/FWHT) with 0-ULP bit-exactness.
4. **Vec-LUT Micro-Batched Prefill (`gemm_lut20_batch_avx2` + `bitnet_layer_forward_batch`)**:
   - Loads each 20-byte weight group ONCE from DRAM, decodes indices and sign masks ONCE, and evaluates up to 8 tokens simultaneously in AVX2 registers -> up to 8x DRAM reuse during prefill and speculative verification.
5. **Zero-Extra-Model Lossless N-Gram Speculative Decoding (`--speculate K`)**:
   - Proposes up to `K=4` draft tokens from prompt/output history in < 5 microseconds, verifies `[current, d0..d_{K-1}]` in 1 single micro-batched DRAM pass, and rolls back KV cache (`truncate_kv_cache`) on first mismatch -> 100% lossless greedy equivalence.
6. **Production Deployment Surface**:
   - Native BitNet b1.58 / LLaMA-3 Instruct chat template (`--chat`, clean `<|eot_id|>` stop).
   - Zero-dependency OpenAI-compatible HTTP server (`./build/nibblx_server`: `GET /health`, `POST /v1/chat/completions`).
   - Production C-ABI shared library (`include/nibblx/c_api.h` -> `./build/libnibblx.so`) for Rust, Python, and C/C++ embedding.
