# NIBBLX-Ternary v1.0 Empirical Benchmarks

All numbers below are **real measured outputs** from `./build/nibblx_tests` and `./build/nibblx_bench` compiled with `g++ 12.2.0` (`-std=c++20 -O3 -Wall -Wextra -Werror -march=native`).

## Test Environment
- **Architecture:** `x86_64` AVX2 (8 vCPUs, 4 benchmark worker threads)
- **Measured Cold DRAM Streaming Ceiling (256 MB buffer):** `7.49 GB/s` (1T), `14.23 GB/s` (2T), `24.17 GB/s` (4T), `29.90 GB/s` (8T)

## 1. Unit Test & Sanitizer Verification
- **ASan + UBSan (`-fsanitize=address,undefined`):** 6/6 test suites **PASSED** (0 errors, 0 leaks, 0 UB).
- **Release (`-O3 -Wall -Wextra -Werror`):**
  - 28 mode $\times$ shape combinations: **0-bit delta** (Scalar vs AVX2 1T & 4T).
  - `.nblx` v1 save/load round-trip: **PASSED**.
  - Hadamard 3-Bit KV Cache: FWHT self-inverse max error `2.38e-07`, Sink/Recent error `0.0`, 3-bit middle avg cosine similarity **`0.9812`**.
  - 2-Stage Shortlist LM Head: Top-1 token (`1777`) matches Exact `Q4_0` (`logit = 20.7184`).
  - End-to-End BitNet b1.58 Transformer Layer (30 decode steps): **0-bit / 0-ULP delta** (AVX2 4T vs Scalar 1T).

## 2. [BENCH A] Cold-Cache Streaming GEMV (`24` distinct `[6912 × 2560]` matrices, 63–101 MB > L3)
| Kernel | Eff. bpw | Working Set (MB) | `ms/op` | Cold DRAM `GB/s` | vs `I2_S` | vs `TL2` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `I2_S` (Baseline) | 2.00 | 101.2 | 0.861 | 5.14 | 1.00× | 0.36× |
| **`Mode 0 TL2` (Register-Tiled)** | **1.67** | **84.5** | **0.311** | **11.87** | **2.77×** | **1.00×** |
| **`Mode 1 SHERRY_125` (1.25-bit)** | **1.25** | **63.3** | **0.254** | **10.88** | **3.39×** | **1.22×** |

## 3. [BENCH B] Cold-Cache `Mode 2` (`COL_MAJOR_RELU2_SKIP`) on `down_proj` (`24× [2560 × 6912]`)
| ReLU² `Act.Zero%` | `I2_S` (ms) | `Mode 0 TL2` (ms) | **`Mode 2 Skip` (ms)** | vs `I2_S` | vs `TL2` |
| :---: | :---: | :---: | :---: | :---: | :---: |
| 0% | 0.854 | 0.323 | 1.590 | 0.54× | 0.20× |
| 50% | 0.832 | 1.472 | **0.367** | **2.27×** | **4.01×** |
| 70% *(BitNet 2B4T)* | 1.907 | 0.358 | **0.334** | **5.71×** | **1.07×** |
| 80% | 1.903 | 0.326 | **0.252** | **7.54×** | **1.29×** |

## 4. [BENCH C] 128K Vocab LM Head (`128,256 × 2,560`)
| LM Head Mode | `ms/tok` | DRAM Read / tok | Speedup |
| :--- | :---: | :---: | :---: |
| Exact `Q4_0` Baseline | 13.50 ms | 176.13 MB | 1.00× |
| **NIBBLX 2-Stage Shortlist (`K=4096`)** | **5.17 ms** | **45.25 MB** | **2.61×** |

## 5. [BENCH D] TRUE Cold-Cache 30-Layer Streaming End-to-End Decode (`BitNet b1.58 2B4T`, 4K ctx)
| Engine Configuration (4K Context) | Body (ms) | KV (ms) | LM (ms) | **Total (ms)** | **`tok/s`** | Read (MB) | RAM (MB) | **Speedup** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `bitnet.cpp`-style (`TL2`+`Q4_0`+FP16KV) | 116.03 | 12.17 | 13.50 | 141.70 | 7.06 | 890.6 | 890.6 | 1.00× |
| **`NIBBLX v1.0` (Lossless)** | 116.91 | **2.20** | **5.17** | **124.28** | **8.05** | **467.8** | **728.8** | **1.14×** |
| **`NIBBLX v1.0 + SHERRY_125` (1.25b)** | **64.07** | **2.20** | **5.17** | **71.44** | **14.00** | **390.3** | **651.2** | **1.98×** |
