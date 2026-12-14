#pragma once

#include "nibblx/nblx_format.hpp"
#include "nibblx/thread_pool.hpp"
#include <cstdint>

namespace nibblx {

void build_tl2_lut(const int8_t* x, int32_t num_groups, uint8_t* lut_lo, uint8_t* lut_hi);
void build_sherry125_lut(const int8_t* x, int32_t num_groups, uint8_t* lut_lo, uint8_t* lut_hi);

// Scalar reference kernels (100% bit-exact ground truth)
void gemv_i2_s_scalar(const PackedMatrix& W, const int8_t* x, int32_t* y, int32_t row_begin, int32_t row_end);
void gemv_lut20_scalar(const PackedMatrix& W, const uint8_t* lut_lo, const uint8_t* lut_hi, int32_t num_groups,
                       int32_t* y, int32_t tile_begin, int32_t tile_end);
void gemv_col_major_relu2_scalar(const PackedMatrix& W, const int32_t* nz_idx, const int8_t* nz_val, int32_t nnz,
                                 int32_t* y, int32_t tile_begin, int32_t tile_end);

// AVX2 kernels
#if defined(__AVX2__)
void gemv_i2_s_avx2(const PackedMatrix& W, const int8_t* x, int32_t* y, int32_t row_begin, int32_t row_end);
void gemv_lut20_avx2(const PackedMatrix& W, const uint8_t* lut_lo, const uint8_t* lut_hi, int32_t num_groups,
                     int32_t* y, int32_t tile_begin, int32_t tile_end);
// v2.0 Vec-LUT Micro-Batched Kernel: loads each 20B weight group ONCE for B tokens (B <= 8)!
void gemm_lut20_batch_avx2(const PackedMatrix& W,
                           const uint8_t* const* lut_lo_ptrs,
                           const uint8_t* const* lut_hi_ptrs,
                           int32_t num_groups, int32_t batch_size,
                           int32_t* const* y_ptrs,
                           int32_t tile_begin, int32_t tile_end);
void gemv_col_major_relu2_avx2(const PackedMatrix& W, const int32_t* nz_idx, const int8_t* nz_val, int32_t nnz,
                               int32_t* y, int32_t tile_begin, int32_t tile_end);
void gemm_col_major_batch_avx2(const PackedMatrix& W, const int32_t* nz_idx, const int8_t* nz_vals_flat,
                               int32_t nnz, int32_t batch_size, int32_t* const* y_ptrs,
                               int32_t tile_begin, int32_t tile_end);
#endif

// AVX-512 kernels
#if defined(__AVX512F__) && defined(__AVX512BW__)
void gemv_i2_s_avx512(const PackedMatrix& W, const int8_t* x, int32_t* y, int32_t row_begin, int32_t row_end);
void gemv_lut20_avx512(const PackedMatrix& W, const uint8_t* lut_lo, const uint8_t* lut_hi, int32_t num_groups,
                       int32_t* y, int32_t tile_begin, int32_t tile_end);
void gemv_col_major_relu2_avx512(const PackedMatrix& W, const int32_t* nz_idx, const int8_t* nz_val, int32_t nnz,
                                 int32_t* y, int32_t tile_begin, int32_t tile_end);
#endif

// ARM NEON kernels
#if defined(__ARM_NEON) || defined(__aarch64__)
void gemv_i2_s_neon(const PackedMatrix& W, const int8_t* x, int32_t* y, int32_t row_begin, int32_t row_end);
void gemv_lut20_neon(const PackedMatrix& W, const uint8_t* lut_lo, const uint8_t* lut_hi, int32_t num_groups,
                     int32_t* y, int32_t tile_begin, int32_t tile_end);
void gemv_col_major_relu2_neon(const PackedMatrix& W, const int32_t* nz_idx, const int8_t* nz_val, int32_t nnz,
                               int32_t* y, int32_t tile_begin, int32_t tile_end);
#endif

void gemv_int32(const PackedMatrix& W, const int8_t* x_padded, int32_t* y,
                ISA isa, ThreadPool* pool = nullptr);

void linear_forward(const PackedMatrix& W, const float* x, float* y_out,
                    ISA isa, ThreadPool* pool = nullptr);

// v2.0 Fused Multi-Output Linear Projections (shares 1 quantization + 1 LUT build + 1 ThreadPool barrier!)
void linear_forward_fused2(const PackedMatrix& W0, float* y0,
                           const PackedMatrix& W1, float* y1,
                           const float* x, ISA isa, ThreadPool* pool = nullptr);

void linear_forward_fused3(const PackedMatrix& W0, float* y0,
                           const PackedMatrix& W1, float* y1,
                           const PackedMatrix& W2, float* y2,
                           const float* x, ISA isa, ThreadPool* pool = nullptr);

// v2.0 Micro-Batched Linear Forward (B <= 8 tokens, weight-reuse across batch for fast prefill & speculative verify)
void linear_forward_batch(const PackedMatrix& W,
                          const float* const* x_ptrs,
                          float* const* y_ptrs,
                          int32_t batch_size,
                          ISA isa, ThreadPool* pool = nullptr);

} // namespace nibblx
