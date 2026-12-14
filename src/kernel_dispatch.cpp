#include "nibblx/kernels.hpp"
#include "nibblx/quant.hpp"
#include <algorithm>
#include <array>

namespace nibblx {

namespace {

void run_i2s_range(const PackedMatrix& W, const int8_t* x, int32_t* y, int32_t r0, int32_t r1, ISA isa) {
    if (r0 >= r1) return;
#if defined(__AVX512F__) && defined(__AVX512BW__)
    if (isa == ISA::AVX512) { gemv_i2_s_avx512(W, x, y, r0, r1); return; }
#endif
#if defined(__AVX2__)
    if (isa == ISA::AVX2 || isa == ISA::AVX512) { gemv_i2_s_avx2(W, x, y, r0, r1); return; }
#endif
#if defined(__ARM_NEON) || defined(__aarch64__)
    if (isa == ISA::NEON) { gemv_i2_s_neon(W, x, y, r0, r1); return; }
#endif
    gemv_i2_s_scalar(W, x, y, r0, r1);
}

void run_lut20_range(const PackedMatrix& W, const uint8_t* lut_lo, const uint8_t* lut_hi, int32_t num_groups,
                     int32_t* y, int32_t t0, int32_t t1, ISA isa) {
    if (t0 >= t1) return;
#if defined(__AVX512F__) && defined(__AVX512BW__)
    if (isa == ISA::AVX512) { gemv_lut20_avx512(W, lut_lo, lut_hi, num_groups, y, t0, t1); return; }
#endif
#if defined(__AVX2__)
    if (isa == ISA::AVX2 || isa == ISA::AVX512) { gemv_lut20_avx2(W, lut_lo, lut_hi, num_groups, y, t0, t1); return; }
#endif
#if defined(__ARM_NEON) || defined(__aarch64__)
    if (isa == ISA::NEON) { gemv_lut20_neon(W, lut_lo, lut_hi, num_groups, y, t0, t1); return; }
#endif
    gemv_lut20_scalar(W, lut_lo, lut_hi, num_groups, y, t0, t1);
}

void run_lut20_batch_range(const PackedMatrix& W,
                           const uint8_t* const* lut_lo_ptrs,
                           const uint8_t* const* lut_hi_ptrs,
                           int32_t num_groups, int32_t batch_size,
                           int32_t* const* y_ptrs,
                           int32_t t0, int32_t t1, ISA isa) {
    if (t0 >= t1) return;
#if defined(__AVX2__)
    if (isa == ISA::AVX2 || isa == ISA::AVX512) {
        gemm_lut20_batch_avx2(W, lut_lo_ptrs, lut_hi_ptrs, num_groups, batch_size, y_ptrs, t0, t1);
        return;
    }
#endif
    for (int32_t b = 0; b < batch_size; ++b) {
        run_lut20_range(W, lut_lo_ptrs[b], lut_hi_ptrs[b], num_groups, y_ptrs[b], t0, t1, isa);
    }
}

void run_col_major_range(const PackedMatrix& W, const int32_t* nz_idx, const int8_t* nz_val,
                         int32_t nnz, int32_t* y, int32_t t0, int32_t t1, ISA isa) {
    if (t0 >= t1) return;
#if defined(__AVX512F__) && defined(__AVX512BW__)
    if (isa == ISA::AVX512) { gemv_col_major_relu2_avx512(W, nz_idx, nz_val, nnz, y, t0, t1); return; }
#endif
#if defined(__AVX2__)
    if (isa == ISA::AVX2 || isa == ISA::AVX512) { gemv_col_major_relu2_avx2(W, nz_idx, nz_val, nnz, y, t0, t1); return; }
#endif
#if defined(__ARM_NEON) || defined(__aarch64__)
    if (isa == ISA::NEON) { gemv_col_major_relu2_neon(W, nz_idx, nz_val, nnz, y, t0, t1); return; }
#endif
    gemv_col_major_relu2_scalar(W, nz_idx, nz_val, nnz, y, t0, t1);
}

void run_col_major_batch_range(const PackedMatrix& W,
                               const int32_t* nz_idx,
                               const int8_t* nz_vals_flat,
                               int32_t nnz, int32_t batch_size,
                               int32_t* const* y_ptrs,
                               int32_t t0, int32_t t1, ISA isa) {
    if (t0 >= t1) return;
#if defined(__AVX2__)
    if (isa == ISA::AVX2 || isa == ISA::AVX512) {
        gemm_col_major_batch_avx2(W, nz_idx, nz_vals_flat, nnz, batch_size, y_ptrs, t0, t1);
        return;
    }
#endif
    thread_local AlignedBuffer<int32_t> b_idx;
    thread_local AlignedBuffer<int8_t>  b_val;
    if (b_idx.size() < static_cast<size_t>(nnz)) {
        b_idx.resize(static_cast<size_t>(nnz));
        b_val.resize(static_cast<size_t>(nnz));
    }
    for (int32_t b = 0; b < batch_size; ++b) {
        int32_t b_nnz = 0;
        for (int32_t i = 0; i < nnz; ++i) {
            int8_t v = nz_vals_flat[static_cast<size_t>(i) * 8u + static_cast<size_t>(b)];
            if (v != 0) {
                b_idx[b_nnz] = nz_idx[i];
                b_val[b_nnz] = v;
                ++b_nnz;
            }
        }
        run_col_major_range(W, b_idx.data(), b_val.data(), b_nnz, y_ptrs[b], t0, t1, isa);
    }
}

} // namespace

void gemv_int32(const PackedMatrix& W, const int8_t* x_padded, int32_t* y,
                ISA isa, ThreadPool* pool) {
    if (W.mode == PackMode::COL_MAJOR_RELU2_SKIP) {
        thread_local AlignedBuffer<int32_t> nz_idx;
        thread_local AlignedBuffer<int8_t>  nz_val;
        if (nz_idx.size() < static_cast<size_t>(W.cols)) {
            nz_idx.resize(static_cast<size_t>(W.cols));
            nz_val.resize(static_cast<size_t>(W.cols));
        }
        int32_t nnz = 0;
        for (int32_t k = 0; k < W.cols; ++k) {
            int8_t v = x_padded[k];
            if (v != 0) {
                nz_idx[nnz] = k;
                nz_val[nnz] = v;
                ++nnz;
            }
        }
        const int32_t* nz_idx_ptr = nz_idx.data();
        const int8_t*  nz_val_ptr = nz_val.data();
        const int32_t  num_tiles  = W.padded_rows / PackedMatrix::MODE2_TILE_ROWS;

        if (!pool || pool->size() <= 1) {
            run_col_major_range(W, nz_idx_ptr, nz_val_ptr, nnz, y, 0, num_tiles, isa);
            return;
        }
        pool->parallel_for_threads([&, nz_idx_ptr, nz_val_ptr, nnz, num_tiles](int tid, int nt) {
            int32_t t0 = (num_tiles * tid) / nt;
            int32_t t1 = (num_tiles * (tid + 1)) / nt;
            run_col_major_range(W, nz_idx_ptr, nz_val_ptr, nnz, y, t0, t1, isa);
        });
        return;
    }

    if (W.mode == PackMode::TL2_ALIGNED || W.mode == PackMode::SHERRY_125) {
        const int32_t num_groups = (W.mode == PackMode::TL2_ALIGNED) ? (W.padded_cols / 3) : (W.padded_cols / 4);
        const int32_t num_tiles  = W.padded_rows / 32;

        thread_local AlignedBuffer<uint8_t> lut_lo;
        thread_local AlignedBuffer<uint8_t> lut_hi;
        const size_t need = static_cast<size_t>(num_groups) * 16u;
        if (lut_lo.size() < need) {
            lut_lo.resize(need);
            lut_hi.resize(need);
        }
        if (W.mode == PackMode::TL2_ALIGNED) {
            build_tl2_lut(x_padded, num_groups, lut_lo.data(), lut_hi.data());
        } else {
            build_sherry125_lut(x_padded, num_groups, lut_lo.data(), lut_hi.data());
        }
        const uint8_t* lo_ptr = lut_lo.data();
        const uint8_t* hi_ptr = lut_hi.data();

        if (!pool || pool->size() <= 1) {
            run_lut20_range(W, lo_ptr, hi_ptr, num_groups, y, 0, num_tiles, isa);
            return;
        }
        pool->parallel_for_threads([&, lo_ptr, hi_ptr, num_groups, num_tiles](int tid, int nt) {
            int32_t t0 = (num_tiles * tid) / nt;
            int32_t t1 = (num_tiles * (tid + 1)) / nt;
            run_lut20_range(W, lo_ptr, hi_ptr, num_groups, y, t0, t1, isa);
        });
        return;
    }

    if (!pool || pool->size() <= 1) {
        run_i2s_range(W, x_padded, y, 0, W.rows, isa);
        return;
    }
    const int32_t row_blocks = (W.rows + 15) / 16;
    pool->parallel_for_threads([&, row_blocks](int tid, int nt) {
        int32_t b0 = (row_blocks * tid) / nt;
        int32_t b1 = (row_blocks * (tid + 1)) / nt;
        int32_t r0 = std::min(b0 * 16, W.rows);
        int32_t r1 = std::min(b1 * 16, W.rows);
        run_i2s_range(W, x_padded, y, r0, r1, isa);
    });
}

void linear_forward(const PackedMatrix& W, const float* x, float* y_out,
                    ISA isa, ThreadPool* pool) {
    thread_local AlignedBuffer<int8_t>  x_q;
    thread_local AlignedBuffer<int32_t> y_i32;

    if (x_q.size() < static_cast<size_t>(W.padded_cols)) {
        x_q.resize(static_cast<size_t>(W.padded_cols));
    }
    if (y_i32.size() < static_cast<size_t>(W.rows)) {
        y_i32.resize(static_cast<size_t>(W.rows));
    }

    const float act_scale = quantize_activations_int8(x, x_q.data(), W.cols);
    for (int32_t c = W.cols; c < W.padded_cols; ++c) x_q[c] = 0;

    if (act_scale == 0.0f) {
        for (int32_t r = 0; r < W.rows; ++r) y_out[r] = 0.0f;
        return;
    }

    gemv_int32(W, x_q.data(), y_i32.data(), isa, pool);

    const float total_scale = act_scale * W.weight_scale;
    for (int32_t r = 0; r < W.rows; ++r) {
        y_out[r] = static_cast<float>(y_i32[r]) * total_scale;
    }
}

namespace {

// Helper: Fused multi-projection sharing 1 activation quantization + 1 LUT per mode + 1 ThreadPool barrier!
void linear_forward_fused_impl(const PackedMatrix* const* Ws, float* const* Ys, int32_t N,
                               const float* x, ISA isa, ThreadPool* pool) {
    int32_t max_pcols = 0;
    int32_t total_rows = 0;
    bool all_lut20 = true;
    for (int32_t i = 0; i < N; ++i) {
        if (Ws[i]->padded_cols > max_pcols) max_pcols = Ws[i]->padded_cols;
        total_rows += Ws[i]->rows;
        if (Ws[i]->mode != PackMode::TL2_ALIGNED && Ws[i]->mode != PackMode::SHERRY_125) {
            all_lut20 = false;
        }
    }
    if (!all_lut20) {
        for (int32_t i = 0; i < N; ++i) linear_forward(*Ws[i], x, Ys[i], isa, pool);
        return;
    }

    thread_local AlignedBuffer<int8_t>  x_q;
    thread_local AlignedBuffer<int32_t> y_all;
    thread_local AlignedBuffer<uint8_t> tl2_lo, tl2_hi;
    thread_local AlignedBuffer<uint8_t> sh_lo,  sh_hi;

    if (x_q.size() < static_cast<size_t>(max_pcols)) x_q.resize(static_cast<size_t>(max_pcols));
    if (y_all.size() < static_cast<size_t>(total_rows)) y_all.resize(static_cast<size_t>(total_rows));

    const int32_t cols = Ws[0]->cols;
    const float act_scale = quantize_activations_int8(x, x_q.data(), cols);
    for (int32_t c = cols; c < max_pcols; ++c) x_q[c] = 0;

    if (act_scale == 0.0f) {
        for (int32_t i = 0; i < N; ++i) {
            for (int32_t r = 0; r < Ws[i]->rows; ++r) Ys[i][r] = 0.0f;
        }
        return;
    }

    int32_t tl2_groups = 0, sh_groups = 0;
    for (int32_t i = 0; i < N; ++i) {
        if (Ws[i]->mode == PackMode::TL2_ALIGNED) tl2_groups = Ws[i]->padded_cols / 3;
        else if (Ws[i]->mode == PackMode::SHERRY_125) sh_groups = Ws[i]->padded_cols / 4;
    }
    if (tl2_groups > 0) {
        size_t need = static_cast<size_t>(tl2_groups) * 16u;
        if (tl2_lo.size() < need) { tl2_lo.resize(need); tl2_hi.resize(need); }
        build_tl2_lut(x_q.data(), tl2_groups, tl2_lo.data(), tl2_hi.data());
    }
    if (sh_groups > 0) {
        size_t need = static_cast<size_t>(sh_groups) * 16u;
        if (sh_lo.size() < need) { sh_lo.resize(need); sh_hi.resize(need); }
        build_sherry125_lut(x_q.data(), sh_groups, sh_lo.data(), sh_hi.data());
    }

    const uint8_t* tl2_lo_p = tl2_lo.data();
    const uint8_t* tl2_hi_p = tl2_hi.data();
    const uint8_t* sh_lo_p  = sh_lo.data();
    const uint8_t* sh_hi_p  = sh_hi.data();

    int32_t row_off[3] = {0, 0, 0};
    int32_t tile_off[4] = {0, 0, 0, 0};
    for (int32_t i = 0; i < N; ++i) {
        row_off[i] = (i == 0) ? 0 : (row_off[i - 1] + Ws[i - 1]->rows);
        tile_off[i + 1] = tile_off[i] + (Ws[i]->padded_rows / 32);
    }
    const int32_t total_tiles = tile_off[N];
    int32_t* y_all_p = y_all.data();

    auto worker = [&](int tid, int nt) {
        int32_t gt0 = (total_tiles * tid) / nt;
        int32_t gt1 = (total_tiles * (tid + 1)) / nt;
        for (int32_t i = 0; i < N; ++i) {
            int32_t lo = std::max(gt0, tile_off[i]);
            int32_t hi = std::min(gt1, tile_off[i + 1]);
            if (lo < hi) {
                int32_t lt0 = lo - tile_off[i];
                int32_t lt1 = hi - tile_off[i];
                int32_t* yi = y_all_p + row_off[i];
                if (Ws[i]->mode == PackMode::TL2_ALIGNED) {
                    run_lut20_range(*Ws[i], tl2_lo_p, tl2_hi_p, tl2_groups, yi, lt0, lt1, isa);
                } else {
                    run_lut20_range(*Ws[i], sh_lo_p, sh_hi_p, sh_groups, yi, lt0, lt1, isa);
                }
                const float total_scale = act_scale * Ws[i]->weight_scale;
                int32_t r0 = lt0 * 32;
                int32_t r1 = std::min(lt1 * 32, Ws[i]->rows);
                for (int32_t r = r0; r < r1; ++r) {
                    Ys[i][r] = static_cast<float>(yi[r]) * total_scale;
                }
            }
        }
    };

    if (!pool || pool->size() <= 1) worker(0, 1);
    else pool->parallel_for_threads(worker);
}

} // namespace

void linear_forward_fused2(const PackedMatrix& W0, float* y0,
                           const PackedMatrix& W1, float* y1,
                           const float* x, ISA isa, ThreadPool* pool) {
    const PackedMatrix* Ws[2] = {&W0, &W1};
    float* Ys[2] = {y0, y1};
    linear_forward_fused_impl(Ws, Ys, 2, x, isa, pool);
}

void linear_forward_fused3(const PackedMatrix& W0, float* y0,
                           const PackedMatrix& W1, float* y1,
                           const PackedMatrix& W2, float* y2,
                           const float* x, ISA isa, ThreadPool* pool) {
    const PackedMatrix* Ws[3] = {&W0, &W1, &W2};
    float* Ys[3] = {y0, y1, y2};
    linear_forward_fused_impl(Ws, Ys, 3, x, isa, pool);
}

void linear_forward_batch(const PackedMatrix& W,
                          const float* const* x_ptrs,
                          float* const* y_ptrs,
                          int32_t batch_size,
                          ISA isa, ThreadPool* pool) {
    if (batch_size <= 0) return;
    if (batch_size == 1) {
        linear_forward(W, x_ptrs[0], y_ptrs[0], isa, pool);
        return;
    }

    // v2.1: Batched Mode 2 (COL_MAJOR_RELU2_SKIP) — streams each union-nonzero weight column ONCE from DRAM across B <= 8 tokens!
    if (W.mode == PackMode::COL_MAJOR_RELU2_SKIP) {
        const int32_t num_tiles = W.padded_rows / PackedMatrix::MODE2_TILE_ROWS;

        thread_local std::array<AlignedBuffer<int8_t>, 8>  x_q_b;
        thread_local std::array<AlignedBuffer<int32_t>, 8> y_i32_b;
        thread_local AlignedBuffer<int32_t> nz_idx;
        thread_local AlignedBuffer<int8_t>  nz_vals_flat;

        if (nz_idx.size() < static_cast<size_t>(W.cols)) {
            nz_idx.resize(static_cast<size_t>(W.cols));
            nz_vals_flat.resize(static_cast<size_t>(W.cols) * 8u);
        }

        for (int32_t base = 0; base < batch_size; base += 8) {
            const int32_t B = std::min(8, batch_size - base);
            float act_scales[8] = {};
            int32_t* yi_ptrs[8] = {};

            for (int32_t b = 0; b < B; ++b) {
                if (x_q_b[b].size() < static_cast<size_t>(W.cols)) x_q_b[b].resize(static_cast<size_t>(W.cols));
                if (y_i32_b[b].size() < static_cast<size_t>(W.rows)) y_i32_b[b].resize(static_cast<size_t>(W.rows));
                act_scales[b] = quantize_activations_int8(x_ptrs[base + b], x_q_b[b].data(), W.cols);
                yi_ptrs[b] = y_i32_b[b].data();
            }

            int32_t nnz = 0;
            for (int32_t k = 0; k < W.cols; ++k) {
                bool any_nz = false;
                for (int32_t b = 0; b < B; ++b) {
                    if (act_scales[b] != 0.0f && x_q_b[b][k] != 0) {
                        any_nz = true;
                        break;
                    }
                }
                if (any_nz) {
                    nz_idx[nnz] = k;
                    int8_t* dst = nz_vals_flat.data() + static_cast<size_t>(nnz) * 8u;
                    for (int32_t b = 0; b < B; ++b) dst[b] = (act_scales[b] != 0.0f) ? x_q_b[b][k] : 0;
                    for (int32_t b = B; b < 8; ++b) dst[b] = 0;
                    ++nnz;
                }
            }

            const int32_t* nz_idx_ptr  = nz_idx.data();
            const int8_t*  nz_vals_ptr = nz_vals_flat.data();

            auto worker = [&](int tid, int nt) {
                int32_t t0 = (num_tiles * tid) / nt;
                int32_t t1 = (num_tiles * (tid + 1)) / nt;
                run_col_major_batch_range(W, nz_idx_ptr, nz_vals_ptr, nnz, B, yi_ptrs, t0, t1, isa);
                int32_t r0 = t0 * PackedMatrix::MODE2_TILE_ROWS;
                int32_t r1 = std::min(t1 * PackedMatrix::MODE2_TILE_ROWS, W.rows);
                for (int32_t b = 0; b < B; ++b) {
                    const float total_scale = act_scales[b] * W.weight_scale;
                    float* dst = y_ptrs[base + b];
                    const int32_t* src = yi_ptrs[b];
                    if (total_scale == 0.0f) {
                        for (int32_t r = r0; r < r1; ++r) dst[r] = 0.0f;
                    } else {
                        for (int32_t r = r0; r < r1; ++r) dst[r] = static_cast<float>(src[r]) * total_scale;
                    }
                }
            };

            if (!pool || pool->size() <= 1) worker(0, 1);
            else pool->parallel_for_threads(worker);
        }
        return;
    }

    if (W.mode != PackMode::TL2_ALIGNED && W.mode != PackMode::SHERRY_125) {
        for (int32_t b = 0; b < batch_size; ++b) {
            linear_forward(W, x_ptrs[b], y_ptrs[b], isa, pool);
        }
        return;
    }

    const int32_t num_groups = (W.mode == PackMode::TL2_ALIGNED) ? (W.padded_cols / 3) : (W.padded_cols / 4);
    const int32_t num_tiles  = W.padded_rows / 32;
    const size_t  lut_bytes  = static_cast<size_t>(num_groups) * 16u;

    thread_local AlignedBuffer<int8_t>  x_q;
    thread_local std::array<AlignedBuffer<uint8_t>, 8> lut_lo_b;
    thread_local std::array<AlignedBuffer<uint8_t>, 8> lut_hi_b;
    thread_local std::array<AlignedBuffer<int32_t>, 8> y_i32_b;

    if (x_q.size() < static_cast<size_t>(W.padded_cols)) x_q.resize(static_cast<size_t>(W.padded_cols));

    // Process in chunks of up to 8 tokens
    for (int32_t base = 0; base < batch_size; base += 8) {
        const int32_t B = std::min(8, batch_size - base);
        float act_scales[8] = {};
        const uint8_t* lo_ptrs[8] = {};
        const uint8_t* hi_ptrs[8] = {};
        int32_t* yi_ptrs[8] = {};

        for (int32_t b = 0; b < B; ++b) {
            if (lut_lo_b[b].size() < lut_bytes) {
                lut_lo_b[b].resize(lut_bytes);
                lut_hi_b[b].resize(lut_bytes);
            }
            if (y_i32_b[b].size() < static_cast<size_t>(W.rows)) {
                y_i32_b[b].resize(static_cast<size_t>(W.rows));
            }
            act_scales[b] = quantize_activations_int8(x_ptrs[base + b], x_q.data(), W.cols);
            for (int32_t c = W.cols; c < W.padded_cols; ++c) x_q[c] = 0;
            if (W.mode == PackMode::TL2_ALIGNED) {
                build_tl2_lut(x_q.data(), num_groups, lut_lo_b[b].data(), lut_hi_b[b].data());
            } else {
                build_sherry125_lut(x_q.data(), num_groups, lut_lo_b[b].data(), lut_hi_b[b].data());
            }
            lo_ptrs[b] = lut_lo_b[b].data();
            hi_ptrs[b] = lut_hi_b[b].data();
            yi_ptrs[b] = y_i32_b[b].data();
        }

        auto worker = [&](int tid, int nt) {
            int32_t t0 = (num_tiles * tid) / nt;
            int32_t t1 = (num_tiles * (tid + 1)) / nt;
            run_lut20_batch_range(W, lo_ptrs, hi_ptrs, num_groups, B, yi_ptrs, t0, t1, isa);
            int32_t r0 = t0 * 32;
            int32_t r1 = std::min(t1 * 32, W.rows);
            for (int32_t b = 0; b < B; ++b) {
                const float total_scale = act_scales[b] * W.weight_scale;
                float* dst = y_ptrs[base + b];
                const int32_t* src = yi_ptrs[b];
                if (total_scale == 0.0f) {
                    for (int32_t r = r0; r < r1; ++r) dst[r] = 0.0f;
                } else {
                    for (int32_t r = r0; r < r1; ++r) dst[r] = static_cast<float>(src[r]) * total_scale;
                }
            }
        };

        if (!pool || pool->size() <= 1) worker(0, 1);
        else pool->parallel_for_threads(worker);
    }
}

} // namespace nibblx
