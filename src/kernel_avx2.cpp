#include "nibblx/kernels.hpp"
#include <cstring>

#if defined(__AVX2__)
#include <immintrin.h>

namespace nibblx {

namespace {

inline int32_t hsum_epi32_avx2(__m256i v) noexcept {
    __m128i lo = _mm256_castsi256_si128(v);
    __m128i hi = _mm256_extracti128_si256(v, 1);
    __m128i s  = _mm_add_epi32(lo, hi);
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(1, 0, 3, 2)));
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(2, 3, 0, 1)));
    return _mm_cvtsi128_si32(s);
}

inline void flush_acc16_to_acc32(__m256i& acc16, __m256i& acc32_lo, __m256i& acc32_hi) noexcept {
    __m128i lo = _mm256_castsi256_si128(acc16);
    __m128i hi = _mm256_extracti128_si256(acc16, 1);
    acc32_lo = _mm256_add_epi32(acc32_lo, _mm256_cvtepi16_epi32(lo));
    acc32_hi = _mm256_add_epi32(acc32_hi, _mm256_cvtepi16_epi32(hi));
    acc16 = _mm256_setzero_si256();
}

} // namespace

// Baseline I2_S AVX2: 4 ternary weights per byte -> 32 weights per iteration, 2-row unrolled
void gemv_i2_s_avx2(const PackedMatrix& W, const int8_t* x, int32_t* y, int32_t row_begin, int32_t row_end) {
    const size_t row_bytes = static_cast<size_t>(W.padded_cols) / 4u;
    const __m128i mask03   = _mm_set1_epi8(0x03);
    const __m256i lut2_256 = _mm256_setr_epi8(
        0, 1, -1, 0,  0, 0, 0, 0,  0, 0, 0, 0,  0, 0, 0, 0,
        0, 1, -1, 0,  0, 0, 0, 0,  0, 0, 0, 0,  0, 0, 0, 0
    );

    for (int32_t r = row_begin; r < row_end; ++r) {
        const uint8_t* src = W.data.data() + static_cast<size_t>(r) * row_bytes;
        __m256i acc32 = _mm256_setzero_si256();

        for (int32_t c = 0; c < W.padded_cols; c += 32) {
            __m128i raw = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(src + (c >> 2)));
            __m128i p0  = _mm_and_si128(raw, mask03);
            __m128i p1  = _mm_and_si128(_mm_srli_epi16(raw, 2), mask03);
            __m128i p2  = _mm_and_si128(_mm_srli_epi16(raw, 4), mask03);
            __m128i p3  = _mm_and_si128(_mm_srli_epi16(raw, 6), mask03);

            __m128i p01    = _mm_unpacklo_epi8(p0, p1);
            __m128i p23    = _mm_unpacklo_epi8(p2, p3);
            __m128i w_lo16 = _mm_unpacklo_epi16(p01, p23);
            __m128i w_hi16 = _mm_unpackhi_epi16(p01, p23);

            __m256i codes32 = _mm256_set_m128i(w_hi16, w_lo16);
            __m256i w32     = _mm256_shuffle_epi8(lut2_256, codes32);
            __m256i x32     = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x + c));

            __m256i w_a = _mm256_cvtepi8_epi16(_mm256_castsi256_si128(w32));
            __m256i x_a = _mm256_cvtepi8_epi16(_mm256_castsi256_si128(x32));
            __m256i w_b = _mm256_cvtepi8_epi16(_mm256_extracti128_si256(w32, 1));
            __m256i x_b = _mm256_cvtepi8_epi16(_mm256_extracti128_si256(x32, 1));

            acc32 = _mm256_add_epi32(acc32, _mm256_madd_epi16(w_a, x_a));
            acc32 = _mm256_add_epi32(acc32, _mm256_madd_epi16(w_b, x_b));
        }
        y[r] = hsum_epi32_avx2(acc32);
    }
}

// Unified 2-Tile (64-Row) Register-Tiled, Zero-Lane-Crossing 20B/Group LUT Kernel
// Powers BOTH Mode 0 (TL2_ALIGNED, 1.667 bpw) AND Mode 1 (SHERRY_125, 1.250 bpw)!
// - LUTs are pre-built ONCE in gemv_int32 and broadcast with vbroadcasti128.
// - Two 32-row tiles (64 rows total) share each LUT load -> 2x LUT reuse + 2 parallel DRAM streams!
void gemv_lut20_avx2(const PackedMatrix& W, const uint8_t* lut_lo, const uint8_t* lut_hi, int32_t num_groups,
                     int32_t* y, int32_t tile_begin, int32_t tile_end) {
    const size_t tile_bytes = ((static_cast<size_t>(num_groups) * 20u) + NBLX_ALIGN - 1) & ~(NBLX_ALIGN - 1);

    const __m128i mask0f = _mm_set1_epi8(0x0F);
    const __m256i shuf_a = _mm256_setr_epi8(
        0,-1, 0,-1, 0,-1, 0,-1,  0,-1, 0,-1, 0,-1, 0,-1,
        2,-1, 2,-1, 2,-1, 2,-1,  2,-1, 2,-1, 2,-1, 2,-1
    );
    const __m256i shuf_b = _mm256_setr_epi8(
        1,-1, 1,-1, 1,-1, 1,-1,  1,-1, 1,-1, 1,-1, 1,-1,
        3,-1, 3,-1, 3,-1, 3,-1,  3,-1, 3,-1, 3,-1, 3,-1
    );
    const __m256i bit_mask_8 = _mm256_setr_epi16(
        1, 2, 4, 8, 16, 32, 64, 128,
        1, 2, 4, 8, 16, 32, 64, 128
    );

    int32_t t = tile_begin;

    // Main 2-tile (64 rows) register-tiled loop
    for (; t + 1 < tile_end; t += 2) {
        const uint8_t* tp0 = W.data.data() + static_cast<size_t>(t + 0) * tile_bytes;
        const uint8_t* tp1 = W.data.data() + static_cast<size_t>(t + 1) * tile_bytes;

        __m256i a32_00 = _mm256_setzero_si256(), a32_01 = _mm256_setzero_si256();
        __m256i a32_02 = _mm256_setzero_si256(), a32_03 = _mm256_setzero_si256();
        __m256i a16_0a = _mm256_setzero_si256(), a16_0b = _mm256_setzero_si256();

        __m256i a32_10 = _mm256_setzero_si256(), a32_11 = _mm256_setzero_si256();
        __m256i a32_12 = _mm256_setzero_si256(), a32_13 = _mm256_setzero_si256();
        __m256i a16_1a = _mm256_setzero_si256(), a16_1b = _mm256_setzero_si256();

        int32_t inner_cnt = 0;

        for (int32_t g = 0; g < num_groups; ++g) {
            const uint8_t* g0 = tp0 + static_cast<size_t>(g) * 20u;
            const uint8_t* g1 = tp1 + static_cast<size_t>(g) * 20u;

            if ((g & 3) == 0) {
                _mm_prefetch(reinterpret_cast<const char*>(g0 + 320), _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char*>(g1 + 320), _MM_HINT_T0);
            }

            // Load LUT ONCE for 64 rows!
            const __m256i l_lo = _mm256_broadcastsi128_si256(*reinterpret_cast<const __m128i*>(lut_lo + static_cast<size_t>(g) * 16u));
            const __m256i l_hi = _mm256_broadcastsi128_si256(*reinterpret_cast<const __m128i*>(lut_hi + static_cast<size_t>(g) * 16u));

            // --- Tile 0 (rows 0..31) ---
            {
                const __m128i p = _mm_loadu_si128(reinterpret_cast<const __m128i*>(g0));
                const __m256i idx32 = _mm256_set_m128i(_mm_and_si128(_mm_srli_epi16(p, 4), mask0f), _mm_and_si128(p, mask0f));
                const __m256i b0 = _mm256_shuffle_epi8(l_lo, idx32);
                const __m256i b1 = _mm256_shuffle_epi8(l_hi, idx32);
                const __m256i va = _mm256_unpacklo_epi8(b0, b1);
                const __m256i vb = _mm256_unpackhi_epi8(b0, b1);

                int32_t sm = 0;
                std::memcpy(&sm, g0 + 16, sizeof(int32_t));
                const __m256i vsm = _mm256_set1_epi32(sm);
                const __m256i ma  = _mm256_cmpeq_epi16(_mm256_and_si256(_mm256_shuffle_epi8(vsm, shuf_a), bit_mask_8), bit_mask_8);
                const __m256i mb  = _mm256_cmpeq_epi16(_mm256_and_si256(_mm256_shuffle_epi8(vsm, shuf_b), bit_mask_8), bit_mask_8);

                a16_0a = _mm256_add_epi16(a16_0a, _mm256_sub_epi16(_mm256_xor_si256(va, ma), ma));
                a16_0b = _mm256_add_epi16(a16_0b, _mm256_sub_epi16(_mm256_xor_si256(vb, mb), mb));
            }

            // --- Tile 1 (rows 32..63) ---
            {
                const __m128i p = _mm_loadu_si128(reinterpret_cast<const __m128i*>(g1));
                const __m256i idx32 = _mm256_set_m128i(_mm_and_si128(_mm_srli_epi16(p, 4), mask0f), _mm_and_si128(p, mask0f));
                const __m256i b0 = _mm256_shuffle_epi8(l_lo, idx32);
                const __m256i b1 = _mm256_shuffle_epi8(l_hi, idx32);
                const __m256i va = _mm256_unpacklo_epi8(b0, b1);
                const __m256i vb = _mm256_unpackhi_epi8(b0, b1);

                int32_t sm = 0;
                std::memcpy(&sm, g1 + 16, sizeof(int32_t));
                const __m256i vsm = _mm256_set1_epi32(sm);
                const __m256i ma  = _mm256_cmpeq_epi16(_mm256_and_si256(_mm256_shuffle_epi8(vsm, shuf_a), bit_mask_8), bit_mask_8);
                const __m256i mb  = _mm256_cmpeq_epi16(_mm256_and_si256(_mm256_shuffle_epi8(vsm, shuf_b), bit_mask_8), bit_mask_8);

                a16_1a = _mm256_add_epi16(a16_1a, _mm256_sub_epi16(_mm256_xor_si256(va, ma), ma));
                a16_1b = _mm256_add_epi16(a16_1b, _mm256_sub_epi16(_mm256_xor_si256(vb, mb), mb));
            }

            if (++inner_cnt == 64) {
                flush_acc16_to_acc32(a16_0a, a32_00, a32_02);
                flush_acc16_to_acc32(a16_0b, a32_01, a32_03);
                flush_acc16_to_acc32(a16_1a, a32_10, a32_12);
                flush_acc16_to_acc32(a16_1b, a32_11, a32_13);
                inner_cnt = 0;
            }
        }

        if (inner_cnt > 0) {
            flush_acc16_to_acc32(a16_0a, a32_00, a32_02);
            flush_acc16_to_acc32(a16_0b, a32_01, a32_03);
            flush_acc16_to_acc32(a16_1a, a32_10, a32_12);
            flush_acc16_to_acc32(a16_1b, a32_11, a32_13);
        }

        alignas(64) int32_t out64[64];
        _mm256_store_si256(reinterpret_cast<__m256i*>(out64 +  0), a32_00);
        _mm256_store_si256(reinterpret_cast<__m256i*>(out64 +  8), a32_01);
        _mm256_store_si256(reinterpret_cast<__m256i*>(out64 + 16), a32_02);
        _mm256_store_si256(reinterpret_cast<__m256i*>(out64 + 24), a32_03);
        _mm256_store_si256(reinterpret_cast<__m256i*>(out64 + 32), a32_10);
        _mm256_store_si256(reinterpret_cast<__m256i*>(out64 + 40), a32_11);
        _mm256_store_si256(reinterpret_cast<__m256i*>(out64 + 48), a32_12);
        _mm256_store_si256(reinterpret_cast<__m256i*>(out64 + 56), a32_13);

        const int32_t r_base = t * 32;
        const int32_t r_lim  = (r_base + 64 < W.rows) ? 64 : (W.rows - r_base);
        std::memcpy(y + r_base, out64, static_cast<size_t>(r_lim) * sizeof(int32_t));
    }

    // Remainder single tile (if odd tile count)
    for (; t < tile_end; ++t) {
        const uint8_t* tp0 = W.data.data() + static_cast<size_t>(t) * tile_bytes;
        __m256i a32_00 = _mm256_setzero_si256(), a32_01 = _mm256_setzero_si256();
        __m256i a32_02 = _mm256_setzero_si256(), a32_03 = _mm256_setzero_si256();
        __m256i a16_0a = _mm256_setzero_si256(), a16_0b = _mm256_setzero_si256();
        int32_t inner_cnt = 0;

        for (int32_t g = 0; g < num_groups; ++g) {
            const uint8_t* g0 = tp0 + static_cast<size_t>(g) * 20u;
            const __m256i l_lo = _mm256_broadcastsi128_si256(*reinterpret_cast<const __m128i*>(lut_lo + static_cast<size_t>(g) * 16u));
            const __m256i l_hi = _mm256_broadcastsi128_si256(*reinterpret_cast<const __m128i*>(lut_hi + static_cast<size_t>(g) * 16u));

            const __m128i p = _mm_loadu_si128(reinterpret_cast<const __m128i*>(g0));
            const __m256i idx32 = _mm256_set_m128i(_mm_and_si128(_mm_srli_epi16(p, 4), mask0f), _mm_and_si128(p, mask0f));
            const __m256i b0 = _mm256_shuffle_epi8(l_lo, idx32);
            const __m256i b1 = _mm256_shuffle_epi8(l_hi, idx32);
            const __m256i va = _mm256_unpacklo_epi8(b0, b1);
            const __m256i vb = _mm256_unpackhi_epi8(b0, b1);

            int32_t sm = 0;
            std::memcpy(&sm, g0 + 16, sizeof(int32_t));
            const __m256i vsm = _mm256_set1_epi32(sm);
            const __m256i ma  = _mm256_cmpeq_epi16(_mm256_and_si256(_mm256_shuffle_epi8(vsm, shuf_a), bit_mask_8), bit_mask_8);
            const __m256i mb  = _mm256_cmpeq_epi16(_mm256_and_si256(_mm256_shuffle_epi8(vsm, shuf_b), bit_mask_8), bit_mask_8);

            a16_0a = _mm256_add_epi16(a16_0a, _mm256_sub_epi16(_mm256_xor_si256(va, ma), ma));
            a16_0b = _mm256_add_epi16(a16_0b, _mm256_sub_epi16(_mm256_xor_si256(vb, mb), mb));

            if (++inner_cnt == 64) {
                flush_acc16_to_acc32(a16_0a, a32_00, a32_02);
                flush_acc16_to_acc32(a16_0b, a32_01, a32_03);
                inner_cnt = 0;
            }
        }
        if (inner_cnt > 0) {
            flush_acc16_to_acc32(a16_0a, a32_00, a32_02);
            flush_acc16_to_acc32(a16_0b, a32_01, a32_03);
        }
        alignas(64) int32_t out32[32];
        _mm256_store_si256(reinterpret_cast<__m256i*>(out32 +  0), a32_00);
        _mm256_store_si256(reinterpret_cast<__m256i*>(out32 +  8), a32_01);
        _mm256_store_si256(reinterpret_cast<__m256i*>(out32 + 16), a32_02);
        _mm256_store_si256(reinterpret_cast<__m256i*>(out32 + 24), a32_03);
        const int32_t r_base = t * 32;
        const int32_t r_lim  = (r_base + 32 < W.rows) ? 32 : (W.rows - r_base);
        std::memcpy(y + r_base, out32, static_cast<size_t>(r_lim) * sizeof(int32_t));
    }
}

// Mode 2: Row-Tiled Column-Major COL_MAJOR_RELU2_SKIP AVX2 (Pre-Compacted nz_idx/nz_val, 0 branch mispredicts)
void gemv_col_major_relu2_avx2(const PackedMatrix& W, const int32_t* nz_idx, const int8_t* nz_val,
                               int32_t nnz, int32_t* y, int32_t tile_begin, int32_t tile_end) {
    const size_t tile_bytes = ((static_cast<size_t>(W.cols) * 16u) + NBLX_ALIGN - 1) & ~(NBLX_ALIGN - 1);
    const __m128i mask03    = _mm_set1_epi8(0x03);
    const __m128i lut2      = _mm_setr_epi8(0, 1, -1, 0,  0, 0, 0, 0,  0, 0, 0, 0,  0, 0, 0, 0);

    for (int32_t t = tile_begin; t < tile_end; ++t) {
        const uint8_t* tile_ptr = W.data.data() + static_cast<size_t>(t) * tile_bytes;

        __m256i acc32_0 = _mm256_setzero_si256(), acc32_1 = _mm256_setzero_si256();
        __m256i acc32_2 = _mm256_setzero_si256(), acc32_3 = _mm256_setzero_si256();
        __m256i acc32_4 = _mm256_setzero_si256(), acc32_5 = _mm256_setzero_si256();
        __m256i acc32_6 = _mm256_setzero_si256(), acc32_7 = _mm256_setzero_si256();

        __m256i acc16_0 = _mm256_setzero_si256(), acc16_1 = _mm256_setzero_si256();
        __m256i acc16_2 = _mm256_setzero_si256(), acc16_3 = _mm256_setzero_si256();
        int32_t nz_cnt  = 0;

        for (int32_t i = 0; i < nnz; ++i) {
            const int32_t k  = nz_idx[i];
            const int8_t  xk = nz_val[i];
            if (i + 8 < nnz) {
                _mm_prefetch(reinterpret_cast<const char*>(tile_ptr + static_cast<size_t>(nz_idx[i + 8]) * 16u), _MM_HINT_T0);
            }

            const __m256i vx16 = _mm256_set1_epi16(static_cast<int16_t>(xk));
            const __m128i raw  = _mm_load_si128(reinterpret_cast<const __m128i*>(tile_ptr + static_cast<size_t>(k) * 16u));

            const __m128i w0 = _mm_shuffle_epi8(lut2, _mm_and_si128(raw, mask03));
            const __m128i w1 = _mm_shuffle_epi8(lut2, _mm_and_si128(_mm_srli_epi16(raw, 2), mask03));
            const __m128i w2 = _mm_shuffle_epi8(lut2, _mm_and_si128(_mm_srli_epi16(raw, 4), mask03));
            const __m128i w3 = _mm_shuffle_epi8(lut2, _mm_and_si128(_mm_srli_epi16(raw, 6), mask03));

            acc16_0 = _mm256_add_epi16(acc16_0, _mm256_sign_epi16(vx16, _mm256_cvtepi8_epi16(w0)));
            acc16_1 = _mm256_add_epi16(acc16_1, _mm256_sign_epi16(vx16, _mm256_cvtepi8_epi16(w1)));
            acc16_2 = _mm256_add_epi16(acc16_2, _mm256_sign_epi16(vx16, _mm256_cvtepi8_epi16(w2)));
            acc16_3 = _mm256_add_epi16(acc16_3, _mm256_sign_epi16(vx16, _mm256_cvtepi8_epi16(w3)));

            if (++nz_cnt == 255) {
                flush_acc16_to_acc32(acc16_0, acc32_0, acc32_1);
                flush_acc16_to_acc32(acc16_1, acc32_2, acc32_3);
                flush_acc16_to_acc32(acc16_2, acc32_4, acc32_5);
                flush_acc16_to_acc32(acc16_3, acc32_6, acc32_7);
                nz_cnt = 0;
            }
        }

        if (nz_cnt > 0) {
            flush_acc16_to_acc32(acc16_0, acc32_0, acc32_1);
            flush_acc16_to_acc32(acc16_1, acc32_2, acc32_3);
            flush_acc16_to_acc32(acc16_2, acc32_4, acc32_5);
            flush_acc16_to_acc32(acc16_3, acc32_6, acc32_7);
        }

        alignas(64) int32_t out_tile[64];
        _mm256_store_si256(reinterpret_cast<__m256i*>(out_tile +  0), acc32_0);
        _mm256_store_si256(reinterpret_cast<__m256i*>(out_tile +  8), acc32_1);
        _mm256_store_si256(reinterpret_cast<__m256i*>(out_tile + 16), acc32_2);
        _mm256_store_si256(reinterpret_cast<__m256i*>(out_tile + 24), acc32_3);
        _mm256_store_si256(reinterpret_cast<__m256i*>(out_tile + 32), acc32_4);
        _mm256_store_si256(reinterpret_cast<__m256i*>(out_tile + 40), acc32_5);
        _mm256_store_si256(reinterpret_cast<__m256i*>(out_tile + 48), acc32_6);
        _mm256_store_si256(reinterpret_cast<__m256i*>(out_tile + 56), acc32_7);

        const int32_t r_base = t * 64;
        const int32_t r_lim  = (r_base + 64 < W.rows) ? 64 : (W.rows - r_base);
        std::memcpy(y + r_base, out_tile, static_cast<size_t>(r_lim) * sizeof(int32_t));
    }
}


// v2.0 Vec-LUT Micro-Batched AVX2 Kernel (B <= 8 tokens):
// Loads each 20-byte weight group ONCE from DRAM, decodes idx32 & sign masks ONCE,
// and applies vpshufb across all B token LUTs simultaneously -> up to 8x DRAM bandwidth reuse!
void gemm_lut20_batch_avx2(const PackedMatrix& W,
                           const uint8_t* const* lut_lo_ptrs,
                           const uint8_t* const* lut_hi_ptrs,
                           int32_t num_groups, int32_t batch_size,
                           int32_t* const* y_ptrs,
                           int32_t tile_begin, int32_t tile_end) {
    if (batch_size <= 0) return;
    if (batch_size == 1) {
        gemv_lut20_avx2(W, lut_lo_ptrs[0], lut_hi_ptrs[0], num_groups, y_ptrs[0], tile_begin, tile_end);
        return;
    }
    const size_t tile_bytes = ((static_cast<size_t>(num_groups) * 20u) + NBLX_ALIGN - 1) & ~(NBLX_ALIGN - 1);

    const __m128i mask0f = _mm_set1_epi8(0x0F);
    const __m256i shuf_a = _mm256_setr_epi8(
        0,-1, 0,-1, 0,-1, 0,-1,  0,-1, 0,-1, 0,-1, 0,-1,
        2,-1, 2,-1, 2,-1, 2,-1,  2,-1, 2,-1, 2,-1, 2,-1
    );
    const __m256i shuf_b = _mm256_setr_epi8(
        1,-1, 1,-1, 1,-1, 1,-1,  1,-1, 1,-1, 1,-1, 1,-1,
        3,-1, 3,-1, 3,-1, 3,-1,  3,-1, 3,-1, 3,-1, 3,-1
    );
    const __m256i bit_mask_8 = _mm256_setr_epi16(
        1, 2, 4, 8, 16, 32, 64, 128,
        1, 2, 4, 8, 16, 32, 64, 128
    );

    const int32_t B = (batch_size > 8) ? 8 : batch_size;

    for (int32_t t = tile_begin; t < tile_end; ++t) {
        const uint8_t* tp = W.data.data() + static_cast<size_t>(t) * tile_bytes;

        __m256i a32_0[8], a32_1[8], a32_2[8], a32_3[8];
        __m256i a16_a[8], a16_b[8];
        for (int32_t b = 0; b < B; ++b) {
            a32_0[b] = a32_1[b] = a32_2[b] = a32_3[b] = _mm256_setzero_si256();
            a16_a[b] = a16_b[b] = _mm256_setzero_si256();
        }

        int32_t inner_cnt = 0;
        for (int32_t g = 0; g < num_groups; ++g) {
            const uint8_t* gp = tp + static_cast<size_t>(g) * 20u;
            if ((g & 3) == 0) {
                _mm_prefetch(reinterpret_cast<const char*>(gp + 320), _MM_HINT_T0);
            }

            // Decode weight indices & sign masks ONCE for all B tokens!
            const __m128i p = _mm_loadu_si128(reinterpret_cast<const __m128i*>(gp));
            const __m256i idx32 = _mm256_set_m128i(
                _mm_and_si128(_mm_srli_epi16(p, 4), mask0f),
                _mm_and_si128(p, mask0f));

            int32_t sm = 0;
            std::memcpy(&sm, gp + 16, sizeof(int32_t));
            const __m256i vsm = _mm256_set1_epi32(sm);
            const __m256i ma  = _mm256_cmpeq_epi16(_mm256_and_si256(_mm256_shuffle_epi8(vsm, shuf_a), bit_mask_8), bit_mask_8);
            const __m256i mb  = _mm256_cmpeq_epi16(_mm256_and_si256(_mm256_shuffle_epi8(vsm, shuf_b), bit_mask_8), bit_mask_8);

            const size_t goff = static_cast<size_t>(g) * 16u;
            for (int32_t b = 0; b < B; ++b) {
                const __m256i l_lo = _mm256_broadcastsi128_si256(*reinterpret_cast<const __m128i*>(lut_lo_ptrs[b] + goff));
                const __m256i l_hi = _mm256_broadcastsi128_si256(*reinterpret_cast<const __m128i*>(lut_hi_ptrs[b] + goff));
                const __m256i b0 = _mm256_shuffle_epi8(l_lo, idx32);
                const __m256i b1 = _mm256_shuffle_epi8(l_hi, idx32);
                const __m256i va = _mm256_unpacklo_epi8(b0, b1);
                const __m256i vb = _mm256_unpackhi_epi8(b0, b1);
                a16_a[b] = _mm256_add_epi16(a16_a[b], _mm256_sub_epi16(_mm256_xor_si256(va, ma), ma));
                a16_b[b] = _mm256_add_epi16(a16_b[b], _mm256_sub_epi16(_mm256_xor_si256(vb, mb), mb));
            }

            if (++inner_cnt == 60) {
                for (int32_t b = 0; b < B; ++b) {
                    flush_acc16_to_acc32(a16_a[b], a32_0[b], a32_2[b]);
                    flush_acc16_to_acc32(a16_b[b], a32_1[b], a32_3[b]);
                }
                inner_cnt = 0;
            }
        }

        if (inner_cnt > 0) {
            for (int32_t b = 0; b < B; ++b) {
                flush_acc16_to_acc32(a16_a[b], a32_0[b], a32_2[b]);
                flush_acc16_to_acc32(a16_b[b], a32_1[b], a32_3[b]);
            }
        }

        const int32_t r_base = t * 32;
        const int32_t r_lim  = (r_base + 32 < W.rows) ? 32 : (W.rows - r_base);
        alignas(32) int32_t out_tile[32];
        for (int32_t b = 0; b < B; ++b) {
            _mm256_store_si256(reinterpret_cast<__m256i*>(out_tile +  0), a32_0[b]);
            _mm256_store_si256(reinterpret_cast<__m256i*>(out_tile +  8), a32_1[b]);
            _mm256_store_si256(reinterpret_cast<__m256i*>(out_tile + 16), a32_2[b]);
            _mm256_store_si256(reinterpret_cast<__m256i*>(out_tile + 24), a32_3[b]);
            std::memcpy(y_ptrs[b] + r_base, out_tile, static_cast<size_t>(r_lim) * sizeof(int32_t));
        }
    }
}


// v2.1 Batched Mode 2 (COL_MAJOR_RELU2_SKIP) AVX2 Kernel (B <= 8 tokens):
// Streams each union-nonzero 16-byte weight column ONCE from DRAM, decodes 64 ternary weights ONCE,
// and accumulates across all active tokens b in 0..B-1 -> up to 8x DRAM reuse on down_proj!
void gemm_col_major_batch_avx2(const PackedMatrix& W, const int32_t* nz_idx, const int8_t* nz_vals_flat,
                               int32_t nnz, int32_t batch_size, int32_t* const* y_ptrs,
                               int32_t tile_begin, int32_t tile_end) {
    if (batch_size <= 0) return;
    const int32_t B = (batch_size > 8) ? 8 : batch_size;
    const size_t tile_bytes = ((static_cast<size_t>(W.cols) * 16u) + NBLX_ALIGN - 1) & ~(NBLX_ALIGN - 1);
    const __m128i mask03 = _mm_set1_epi8(0x03);
    const __m128i lut128 = _mm_setr_epi8(0, 1, -1, 0,  0, 0, 0, 0,  0, 0, 0, 0,  0, 0, 0, 0);

    for (int32_t t = tile_begin; t < tile_end; ++t) {
        const uint8_t* tp = W.data.data() + static_cast<size_t>(t) * tile_bytes;

        __m256i a32_0[8], a32_1[8], a32_2[8], a32_3[8], a32_4[8], a32_5[8], a32_6[8], a32_7[8];
        __m256i a16_0[8], a16_1[8], a16_2[8], a16_3[8];
        int32_t cnt[8];
        for (int32_t b = 0; b < B; ++b) {
            a32_0[b] = a32_1[b] = a32_2[b] = a32_3[b] = _mm256_setzero_si256();
            a32_4[b] = a32_5[b] = a32_6[b] = a32_7[b] = _mm256_setzero_si256();
            a16_0[b] = a16_1[b] = a16_2[b] = a16_3[b] = _mm256_setzero_si256();
            cnt[b] = 0;
        }

        for (int32_t idx = 0; idx < nnz; ++idx) {
            const int32_t k = nz_idx[idx];
            const uint8_t* col_ptr = tp + static_cast<size_t>(k) * 16u;
            if (idx + 4 < nnz) {
                _mm_prefetch(reinterpret_cast<const char*>(tp + static_cast<size_t>(nz_idx[idx + 4]) * 16u), _MM_HINT_T0);
            }

            // Decode 64 ternary weights ONCE for all B tokens!
            const __m128i p = _mm_loadu_si128(reinterpret_cast<const __m128i*>(col_ptr));
            const __m256i w0 = _mm256_cvtepi8_epi16(_mm_shuffle_epi8(lut128, _mm_and_si128(p, mask03)));
            const __m256i w1 = _mm256_cvtepi8_epi16(_mm_shuffle_epi8(lut128, _mm_and_si128(_mm_srli_epi16(p, 2), mask03)));
            const __m256i w2 = _mm256_cvtepi8_epi16(_mm_shuffle_epi8(lut128, _mm_and_si128(_mm_srli_epi16(p, 4), mask03)));
            const __m256i w3 = _mm256_cvtepi8_epi16(_mm_shuffle_epi8(lut128, _mm_and_si128(_mm_srli_epi16(p, 6), mask03)));

            const int8_t* vrow = nz_vals_flat + static_cast<size_t>(idx) * 8u;
            for (int32_t b = 0; b < B; ++b) {
                const int8_t xv = vrow[b];
                if (xv == 0) continue;
                const __m256i vx = _mm256_set1_epi16(static_cast<int16_t>(xv));
                a16_0[b] = _mm256_add_epi16(a16_0[b], _mm256_mullo_epi16(w0, vx));
                a16_1[b] = _mm256_add_epi16(a16_1[b], _mm256_mullo_epi16(w1, vx));
                a16_2[b] = _mm256_add_epi16(a16_2[b], _mm256_mullo_epi16(w2, vx));
                a16_3[b] = _mm256_add_epi16(a16_3[b], _mm256_mullo_epi16(w3, vx));
                if (++cnt[b] == 255) {
                    flush_acc16_to_acc32(a16_0[b], a32_0[b], a32_1[b]);
                    flush_acc16_to_acc32(a16_1[b], a32_2[b], a32_3[b]);
                    flush_acc16_to_acc32(a16_2[b], a32_4[b], a32_5[b]);
                    flush_acc16_to_acc32(a16_3[b], a32_6[b], a32_7[b]);
                    cnt[b] = 0;
                }
            }
        }

        const int32_t r_base = t * 64;
        const int32_t r_lim  = (r_base + 64 < W.rows) ? 64 : (W.rows - r_base);
        alignas(64) int32_t out_tile[64];
        for (int32_t b = 0; b < B; ++b) {
            if (cnt[b] > 0) {
                flush_acc16_to_acc32(a16_0[b], a32_0[b], a32_1[b]);
                flush_acc16_to_acc32(a16_1[b], a32_2[b], a32_3[b]);
                flush_acc16_to_acc32(a16_2[b], a32_4[b], a32_5[b]);
                flush_acc16_to_acc32(a16_3[b], a32_6[b], a32_7[b]);
            }
            _mm256_store_si256(reinterpret_cast<__m256i*>(out_tile +  0), a32_0[b]);
            _mm256_store_si256(reinterpret_cast<__m256i*>(out_tile +  8), a32_1[b]);
            _mm256_store_si256(reinterpret_cast<__m256i*>(out_tile + 16), a32_2[b]);
            _mm256_store_si256(reinterpret_cast<__m256i*>(out_tile + 24), a32_3[b]);
            _mm256_store_si256(reinterpret_cast<__m256i*>(out_tile + 32), a32_4[b]);
            _mm256_store_si256(reinterpret_cast<__m256i*>(out_tile + 40), a32_5[b]);
            _mm256_store_si256(reinterpret_cast<__m256i*>(out_tile + 48), a32_6[b]);
            _mm256_store_si256(reinterpret_cast<__m256i*>(out_tile + 56), a32_7[b]);
            std::memcpy(y_ptrs[b] + r_base, out_tile, static_cast<size_t>(r_lim) * sizeof(int32_t));
        }
    }
}

} // namespace nibblx
#endif // __AVX2__
