#include "nibblx/kernels.hpp"
#include <cstring>

#if defined(__AVX512F__) && defined(__AVX512BW__)
#include <immintrin.h>

namespace nibblx {

namespace {
inline void flush_512_16_to_32(__m512i& acc16, __m512i& acc32_lo, __m512i& acc32_hi) noexcept {
    __m256i lo = _mm512_castsi512_si256(acc16);
    __m256i hi = _mm512_extracti64x4_epi64(acc16, 1);
    acc32_lo = _mm512_add_epi32(acc32_lo, _mm512_cvtepi16_epi32(lo));
    acc32_hi = _mm512_add_epi32(acc32_hi, _mm512_cvtepi16_epi32(hi));
    acc16 = _mm512_setzero_si512();
}
} // namespace

void gemv_i2_s_avx512(const PackedMatrix& W, const int8_t* x, int32_t* y, int32_t row_begin, int32_t row_end) {
    const size_t row_bytes = static_cast<size_t>(W.padded_cols) / 4u;
    const __m128i mask03   = _mm_set1_epi8(0x03);
    const __m256i lut2_256 = _mm256_setr_epi8(
        0, 1, -1, 0,  0, 0, 0, 0,  0, 0, 0, 0,  0, 0, 0, 0,
        0, 1, -1, 0,  0, 0, 0, 0,  0, 0, 0, 0,  0, 0, 0, 0
    );

    for (int32_t r = row_begin; r < row_end; ++r) {
        const uint8_t* src = W.data.data() + static_cast<size_t>(r) * row_bytes;
        __m512i acc32 = _mm512_setzero_si512();
        for (int32_t c = 0; c < W.padded_cols; c += 32) {
            __m128i raw = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(src + (c >> 2)));
            __m128i p0 = _mm_and_si128(raw, mask03);
            __m128i p1 = _mm_and_si128(_mm_srli_epi16(raw, 2), mask03);
            __m128i p2 = _mm_and_si128(_mm_srli_epi16(raw, 4), mask03);
            __m128i p3 = _mm_and_si128(_mm_srli_epi16(raw, 6), mask03);
            __m128i p01 = _mm_unpacklo_epi8(p0, p1);
            __m128i p23 = _mm_unpacklo_epi8(p2, p3);
            __m256i codes32 = _mm256_set_m128i(_mm_unpackhi_epi16(p01, p23), _mm_unpacklo_epi16(p01, p23));
            __m256i w32 = _mm256_shuffle_epi8(lut2_256, codes32);
            __m256i x32 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x + c));
            acc32 = _mm512_add_epi32(acc32, _mm512_madd_epi16(_mm512_cvtepi8_epi16(w32), _mm512_cvtepi8_epi16(x32)));
        }
        y[r] = _mm512_reduce_add_epi32(acc32);
    }
}

void gemv_lut20_avx512(const PackedMatrix& W, const uint8_t* lut_lo, const uint8_t* lut_hi, int32_t num_groups,
                       int32_t* y, int32_t tile_begin, int32_t tile_end) {
    const size_t tile_bytes = ((static_cast<size_t>(num_groups) * 20u) + NBLX_ALIGN - 1) & ~(NBLX_ALIGN - 1);
    const __m128i mask0f = _mm_set1_epi8(0x0F);

    for (int32_t t = tile_begin; t < tile_end; ++t) {
        const uint8_t* tp = W.data.data() + static_cast<size_t>(t) * tile_bytes;
        __m512i acc32_lo = _mm512_setzero_si512();
        __m512i acc32_hi = _mm512_setzero_si512();
        __m512i acc16    = _mm512_setzero_si512();
        int32_t inner_cnt = 0;

        for (int32_t g = 0; g < num_groups; ++g) {
            const uint8_t* gp = tp + static_cast<size_t>(g) * 20u;
            const __m128i l_lo = _mm_load_si128(reinterpret_cast<const __m128i*>(lut_lo + static_cast<size_t>(g) * 16u));
            const __m128i l_hi = _mm_load_si128(reinterpret_cast<const __m128i*>(lut_hi + static_cast<size_t>(g) * 16u));
            const __m128i p    = _mm_loadu_si128(reinterpret_cast<const __m128i*>(gp));
            const __m128i ilo  = _mm_and_si128(p, mask0f);
            const __m128i ihi  = _mm_and_si128(_mm_srli_epi16(p, 4), mask0f);

            const __m128i r0_b0 = _mm_shuffle_epi8(l_lo, ilo), r0_b1 = _mm_shuffle_epi8(l_hi, ilo);
            const __m128i r1_b0 = _mm_shuffle_epi8(l_lo, ihi), r1_b1 = _mm_shuffle_epi8(l_hi, ihi);
            const __m256i vlo   = _mm256_set_m128i(_mm_unpackhi_epi8(r0_b0, r0_b1), _mm_unpacklo_epi8(r0_b0, r0_b1));
            const __m256i vhi   = _mm256_set_m128i(_mm_unpackhi_epi8(r1_b0, r1_b1), _mm_unpacklo_epi8(r1_b0, r1_b1));

            __m512i val32 = _mm512_inserti64x4(_mm512_castsi256_si512(vlo), vhi, 1);
            uint32_t sm = 0;
            std::memcpy(&sm, gp + 16, sizeof(uint32_t));
            __m512i neg32 = _mm512_mask_sub_epi16(val32, static_cast<__mmask32>(sm), _mm512_setzero_si512(), val32);
            acc16 = _mm512_add_epi16(acc16, neg32);

            if (++inner_cnt == 64) {
                flush_512_16_to_32(acc16, acc32_lo, acc32_hi);
                inner_cnt = 0;
            }
        }
        if (inner_cnt > 0) flush_512_16_to_32(acc16, acc32_lo, acc32_hi);
        alignas(64) int32_t out32[32];
        _mm512_store_si512(out32 +  0, acc32_lo);
        _mm512_store_si512(out32 + 16, acc32_hi);
        const int32_t r_base = t * 32;
        const int32_t r_lim  = (r_base + 32 < W.rows) ? 32 : (W.rows - r_base);
        std::memcpy(y + r_base, out32, static_cast<size_t>(r_lim) * sizeof(int32_t));
    }
}

void gemv_col_major_relu2_avx512(const PackedMatrix& W, const int32_t* nz_idx, const int8_t* nz_val,
                                 int32_t nnz, int32_t* y, int32_t tile_begin, int32_t tile_end) {
    const size_t tile_bytes = ((static_cast<size_t>(W.cols) * 16u) + NBLX_ALIGN - 1) & ~(NBLX_ALIGN - 1);
    const __m128i mask03 = _mm_set1_epi8(0x03);
    const __m128i lut2   = _mm_setr_epi8(0, 1, -1, 0,  0, 0, 0, 0,  0, 0, 0, 0,  0, 0, 0, 0);

    for (int32_t t = tile_begin; t < tile_end; ++t) {
        const uint8_t* tile_ptr = W.data.data() + static_cast<size_t>(t) * tile_bytes;
        __m512i acc32_0 = _mm512_setzero_si512(), acc32_1 = _mm512_setzero_si512();
        __m512i acc32_2 = _mm512_setzero_si512(), acc32_3 = _mm512_setzero_si512();
        __m512i acc16_0 = _mm512_setzero_si512(), acc16_1 = _mm512_setzero_si512();
        int32_t nz_cnt = 0;

        for (int32_t i = 0; i < nnz; ++i) {
            const int32_t k  = nz_idx[i];
            const int8_t  xk = nz_val[i];
            const __m512i vx16 = _mm512_set1_epi16(static_cast<int16_t>(xk));
            const __m128i raw  = _mm_load_si128(reinterpret_cast<const __m128i*>(tile_ptr + static_cast<size_t>(k) * 16u));

            const __m128i w0 = _mm_shuffle_epi8(lut2, _mm_and_si128(raw, mask03));
            const __m128i w1 = _mm_shuffle_epi8(lut2, _mm_and_si128(_mm_srli_epi16(raw, 2), mask03));
            const __m128i w2 = _mm_shuffle_epi8(lut2, _mm_and_si128(_mm_srli_epi16(raw, 4), mask03));
            const __m128i w3 = _mm_shuffle_epi8(lut2, _mm_and_si128(_mm_srli_epi16(raw, 6), mask03));

            acc16_0 = _mm512_add_epi16(acc16_0, _mm512_mullo_epi16(vx16, _mm512_cvtepi8_epi16(_mm256_set_m128i(w1, w0))));
            acc16_1 = _mm512_add_epi16(acc16_1, _mm512_mullo_epi16(vx16, _mm512_cvtepi8_epi16(_mm256_set_m128i(w3, w2))));

            if (++nz_cnt == 255) {
                flush_512_16_to_32(acc16_0, acc32_0, acc32_1);
                flush_512_16_to_32(acc16_1, acc32_2, acc32_3);
                nz_cnt = 0;
            }
        }
        if (nz_cnt > 0) {
            flush_512_16_to_32(acc16_0, acc32_0, acc32_1);
            flush_512_16_to_32(acc16_1, acc32_2, acc32_3);
        }
        alignas(64) int32_t out_tile[64];
        _mm512_store_si512(out_tile +  0, acc32_0);
        _mm512_store_si512(out_tile + 16, acc32_1);
        _mm512_store_si512(out_tile + 32, acc32_2);
        _mm512_store_si512(out_tile + 48, acc32_3);
        const int32_t r_base = t * 64;
        const int32_t r_lim  = (r_base + 64 < W.rows) ? 64 : (W.rows - r_base);
        std::memcpy(y + r_base, out_tile, static_cast<size_t>(r_lim) * sizeof(int32_t));
    }
}

} // namespace nibblx
#endif // __AVX512F__ && __AVX512BW__
