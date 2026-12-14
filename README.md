# NIBBLX-Ternary v3.0

[![CI & Multi-OS Release](https://github.com/NIBBLX/nibblx-ternary/actions/workflows/ci-release.yml/badge.svg)](https://github.com/NIBBLX/nibblx-ternary/actions/workflows/ci-release.yml)
[![Latest Release](https://img.shields.io/github/v/release/NIBBLX/nibblx-ternary)](https://github.com/NIBBLX/nibblx-ternary/releases)
![C++20](https://img.shields.io/badge/C%2B%2B-20-blue)
![Dependencies](https://img.shields.io/badge/dependencies-0-brightgreen)

**Zero-dependency Pure C++20 ternary (1.58-bit / 1.25-bit) CPU LLM inference engine for `microsoft/bitnet-b1.58-2B-4T`.**

Runs a 2.4B-parameter 1.58-bit LLM on everyday laptop CPUs (Intel, AMD, Apple Silicon / ARM64) in **612 MB on disk** and **850 MB Peak RSS** — nearly half the disk footprint of the official `1.19 GB` GGUF — with zero external libraries, zero Python/Conda/Clang build maze, an OpenAI-compatible HTTP server, and a C-ABI shared library (`libnibblx.so` / `nibblx.dll` / `libnibblx.dylib`).

---

## Verified Real-Hardware Benchmarks

Measured end-to-end on a 15W budget laptop CPU (**AMD Ryzen 3 7320U, 4C/8T AVX2, WSL2**) running real `microsoft/bitnet-b1.58-2B-4T` (`30 layers, 2560 hidden, 128,256 vocab, 4096 ctx`):

| Metric | NIBBLX-Ternary v3.0 (Measured) | Official `microsoft/BitNet` GGUF |
| :--- | :--- | :--- |
| **Model File Size on Disk** | **612 MB** (`bitnet_2b4t.nblx`) | 1.19 GB (`ggml-model-i2_s.gguf`) |
| **Peak RAM (RSS) at 4K Ctx** | **850.2 MB** | ~1.2 GB+ |
| **Live Decode (6T, `spec=0`)** | **24.7 – 26.8 tok/s** | ~6 – 20 tok/s (CPU-dependent) |
| **Live Decode (4T Sustained)** | **19.3 – 23.2 tok/s** | — |
| **Live Prefill (Batched)** | **34.4 – 45.4 tok/s** | — |
| **Shortlist LM Head Accuracy** | **32/32 (100.00%) Top-1 Match** | Exact Q4_0 |
| **Shortlist vs Exact Logit Drift** | **Avg `0.000000` / Max `0.000000`** | Baseline |
| **External Dependencies** | **0 (Pure C++20 STL + Intrinsics)** | `llama.cpp`, CMake, Clang, Conda/Python |
| **SIMD Verification** | **0-bit / 0-ULP delta (Scalar vs SIMD)** | — |

### Cold-Cache 30-Layer 4K-Context Architectural Benchmark (`nibblx_bench 4`)

Measured on the same Ryzen 3 7320U with >64 MB matrix sets exceeding L3 cache:

| Configuration (30 Layers, 4K Context) | Body (ms) | KV (ms) | LM Head (ms) | Total (ms) | Decode Speed | DRAM Read / Tok | Speedup |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `bitnet.cpp`-style (TL2 + Exact Q4 + FP16 KV) | 33.55 | 13.12 | 28.86 | 75.53 | 13.24 tok/s | 890.6 MB | 1.00x |
| **NIBBLX v3.0 Lossless (TL2 + 3-bit KV + Shortlist)** | **29.26** | **3.23** | **6.64** | **39.13** | **25.56 tok/s** | **467.8 MB** | **1.93x** |
| **NIBBLX v3.0 + SHERRY_125 (1.25-bit)** | **27.37** | **3.23** | **6.64** | **37.24** | **26.86 tok/s** | **390.3 MB** | **2.03x** |

*Cool-chassis runs on the same laptop hit **30.38 tok/s (2.00x)** lossless and **36.30 tok/s (2.39x)** with SHERRY_125.*

---

## Why NIBBLX-Ternary?

1. **Solves the 128K Vocab LM Head Bottleneck**: On `bitnet-b1.58-2B-4T`, the 128,256-token output head takes ~176 MB of DRAM reads per token in Q4_0. NIBBLX uses a **2-Stage Coarse-to-Fine Shortlist LM Head** (1-bit XNOR-POPCNT coarse screen -> exact Q4_0 rescore on top-4096 candidates + forced EOS/EOT inclusion), cutting LM head DRAM traffic by **~4x (176 MB -> 45 MB)** with **0.000000 Top-1 logit drift** verified via `--verify-accuracy`.
2. **Hadamard 3-Bit Dynamic Paged KV Cache**: Keeps attention sinks and recent tokens at exact precision while rotating middle KV pages via zero-malloc stack Fast Walsh-Hadamard Transform (FWHT) to 3-bit, slashing KV DRAM reads by **4x** at 4K context.
3. **True Zero-Dependency Portability**: Compiles cleanly in seconds with a single `g++` / `clang++` / `MSVC` pass under `-O3 -Wall -Wextra -Werror`. Supports **Intel & AMD (AVX-512 / AVX2)**, **Apple Silicon & ARM64 (NEON)**, and **portable Scalar** via runtime CPUID dispatch.
4. **Embeddable & Production-Ready**: Ships as a single CLI (`nibblx_cli`), an OpenAI-compatible HTTP server (`nibblx_server`), and a clean C-ABI shared library (`libnibblx.so` / `nibblx.dll` / `libnibblx.dylib` + `include/nibblx/c_api.h`) for Rust, Python, Go, or C# apps.

---

## Quick Start

### 1. Build & Verify (Linux / WSL / macOS)

```bash
bash verify_all.sh
```

This runs all **6 verification gates**:
1. Release build (`-O3 -Wall -Wextra -Werror`)
2. 8/8 Bit-Exact Unit Test Suite (Scalar vs SIMD 0-bit/0-ULP delta)
3. ASan + UBSan build & 8/8 Unit Tests (zero memory/UB errors)
4. Synthetic `.nblx` + `.ntok` generation
5. End-to-end CLI smoke test
6. Shared library C-ABI symbol & server binary check

Or build with CMake (Linux / Windows MSVC / macOS):

```bash
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --config Release --parallel
ctest --test-dir build -C Release --output-on-failure
```

### 2. Convert `microsoft/bitnet-b1.58-2B-4T` to `.nblx` + `.ntok`

Download the Hugging Face weights (`microsoft/bitnet-b1.58-2B-4T`) and convert once:

```bash
python3 tools/convert_to_nblx.py \
  --model-dir /path/to/bitnet-b1.58-2B-4T \
  --out-model bitnet_2b4t.nblx \
  --out-tok bitnet_2b4t.ntok
```

Output: `bitnet_2b4t.nblx` (`611.63 MB`, 332 tensors) + `bitnet_2b4t.ntok` (`128,256` vocab).

### 3. Run Interactive Chat or Single-Shot Prompt

```bash
./build/nibblx_cli \
  --model bitnet_2b4t.nblx \
  --tokenizer bitnet_2b4t.ntok \
  --interactive \
  --chat
```

Single-shot with optional temperature/top-p sampling:

```bash
./build/nibblx_cli \
  --model bitnet_2b4t.nblx \
  --tokenizer bitnet_2b4t.ntok \
  --prompt "Explain ternary 1.58-bit LLMs in 3 concise bullet points." \
  --max-tokens 128 \
  --chat \
  --temp 0.6 \
  --top-p 0.9
```

### 4. Audit Shortlist Accuracy on Your Own Hardware

Verify exact Top-1 agreement between the 2-Stage Shortlist LM Head and Exact Q4_0 on the real model:

```bash
./build/nibblx_cli \
  --model bitnet_2b4t.nblx \
  --tokenizer bitnet_2b4t.ntok \
  --verify-accuracy
```

### 5. Run the OpenAI-Compatible Local HTTP Server

```bash
./build/nibblx_server \
  --model bitnet_2b4t.nblx \
  --tokenizer bitnet_2b4t.ntok \
  --port 8080
```

Query from any OpenAI SDK or `curl`:

```bash
curl -s http://127.0.0.1:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"messages":[{"role":"user","content":"What is the capital of India?"}],"max_tokens":64}'
```

### 6. Run the Competitor Proof Harness

```bash
bash scripts/beat_competitors.sh bitnet_2b4t.nblx bitnet_2b4t.ntok
```

---

## Architecture Highlights

- **Ternary Packing Modes**: `Mode 0 TL2` (1.67 bpw, 3-trit LUT20), `Mode 1 SHERRY_125` (1.25 bpw, 4-trit compressed), and `Mode 2 COL_MAJOR` (ReLU² activation sparsity skip on `down_proj`).
- **Fused Projections & Lock-Free ThreadPool**: Fused QKV (`linear_forward_fused3`) and Gate/Up (`linear_forward_fused2`) cut per-token thread barriers from 210 to 120; spin-barrier pool eliminates mutex/futex overhead; auto-selects physical cores (`clamp(logical/2, 4, 12)` on SMT CPUs).
- **100% Micro-Batched Prefill**: Evaluates up to 8 tokens per single DRAM weight pass across all 7 transformer projections.
- **Multi-ISA Runtime Dispatch**: Native AVX-512, AVX2, ARM NEON, and Scalar kernels across linear layers and LM Head.

---

## FAQ

**Does it work on Intel CPUs and Apple Silicon Macs, or only AMD Ryzen?**
It is 100% vendor-neutral. Runtime CPUID detects AVX-512, AVX2, ARM64 NEON, or Scalar automatically on Intel, AMD, Apple Silicon (M1–M4), and ARM Linux servers.

**Why is `--speculate 0` the default instead of speculative decoding?**
Empirical testing on real `bitnet-b1.58-2B-4T` showed `--speculate 0` gives the fastest universal latency on free-form chat. High-confidence N-gram speculation (`--speculate 4 --speculate-mode ngram`, matching 3–4 token spans) is available for repetitive code, JSON, or document editing where it delivers up to 50% acceptance.

**Can I run arbitrary GGUF models (Llama-3, Qwen, Mistral)?**
No — NIBBLX-Ternary is purpose-built for native 1.58-bit ternary architectures (`microsoft/bitnet-b1.58-2B-4T` and future BitNet b1.58 checkpoints). That specialization is what enables the 612 MB footprint, zero-dependency codebase, and 2x cold-cache DRAM reduction.

---

See `ARCHITECTURE.md`, `BENCHMARKS.md`, and `BLUEPRINT_v2.md` for deep-dive implementation details.

## License

Licensed under the **Apache License 2.0** — see [LICENSE](LICENSE) and [NOTICE](NOTICE). Free for personal, research, mobile, and commercial use with attribution to **NIBBLX**.
