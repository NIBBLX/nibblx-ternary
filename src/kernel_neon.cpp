#include "nibblx/kernels.hpp"
#include <cstring>

#if defined(__ARM_NEON) || defined(__aarch64__)
#include <arm_neon.h>

namespace nibblx {

namespace {

inline int32_t hsum_s32_neon(int32x4_t v) noexcept {
#if defined(__aarch64__)
    return vaddvq_s32(v);
#else
    int32x2_t s = vadd_s32(vget_low_s32(v), vget_high_s32(v));
    return vget_lane_s32(vpadd_s32(s, s), 0);
#endif
}

inline int8x16_t neon_tbl16(int8x16_t table, uint8x16_t idx) noexcept {
#if defined(__aarch64__)
    return vqtbl1q_s8(table, idx);
#else
    int8x8x2_t t2 = {{ vget_low_s8(table), vget_high_s8(table) }};
    return vcombine_s8(vtbl2_s8(t2, vreinterpret_s8_u8(vget_low_u8(idx))),
                       vtbl2_s8(t2, vreinterpret_s8_u8(vget_high_u8(idx))));
#endif
}

} // namespace

void gemv_i2_s_neon(const PackedMatrix& W, const int8_t* x, int32_t* y, int32_t row_begin, int32_t row_end) {
    static constexpr int8_t LUT_DATA[16] = {0, 1, -1, 0,  0, 0, 0, 0,  0, 0, 0, 0,  0, 0, 0, 0};
    const int8x16_t lut2   = vld1q_s8(LUT_DATA);
    const uint8x8_t mask03 = vdup_n_u8(0x03);
    const size_t row_bytes = static_cast<size_t>(W.padded_cols) / 4u;

    for (int32_t r = row_begin; r < row_end; ++r) {
        const uint8_t* src = W.data.data() + static_cast<size_t>(r) * row_bytes;
        int32x4_t acc32 = vdupq_n_s32(0);

        for (int32_t c = 0; c < W.padded_cols; c += 32) {
            uint8x8_t raw = vld1_u8(src + (c >> 2));
            uint8x8_t p0  = vand_u8(raw, mask03);
            uint8x8_t p1  = vand_u8(vshr_n_u8(raw, 2), mask03);
            uint8x8_t p2  = vand_u8(vshr_n_u8(raw, 4), mask03);
            uint8x8_t p3  = vand_u8(vshr_n_u8(raw, 6), mask03);

            uint8x8x2_t z01 = vzip_u8(p0, p1);
            uint8x8x2_t z23 = vzip_u8(p2, p3);
            uint16x4x2_t lo16 = vzip_u16(vreinterpret_u16_u8(z01.val[0]), vreinterpret_u16_u8(z23.val[0]));
            uint16x4x2_t hi16 = vzip_u16(vreinterpret_u16_u8(z01.val[1]), vreinterpret_u16_u8(z23.val[1]));

            uint8x16_t c_lo = vcombine_u8(vreinterpret_u8_u16(lo16.val[0]), vreinterpret_u8_u16(lo16.val[1]));
            uint8x16_t c_hi = vcombine_u8(vreinterpret_u8_u16(hi16.val[0]), vreinterpret_u8_u16(hi16.val[1]));

            int8x16_t w_lo = neon_tbl16(lut2, c_lo);
            int8x16_t w_hi = neon_tbl16(lut2, c_hi);
            int8x16_t x_lo = vld1q_s8(x + c);
            int8x16_t x_hi = vld1q_s8(x + c + 16);

            acc32 = vpadalq_s16(acc32, vmull_s8(vget_low_s8(w_lo), vget_low_s8(x_lo)));
            acc32 = vpadalq_s16(acc32, vmull_s8(vget_high_s8(w_lo), vget_high_s8(x_lo)));
            acc32 = vpadalq_s16(acc32, vmull_s8(vget_low_s8(w_hi), vget_low_s8(x_hi)));
            acc32 = vpadalq_s16(acc32, vmull_s8(vget_high_s8(w_hi), vget_high_s8(x_hi)));
        }
        y[r] = hsum_s32_neon(acc32);
    }
}

void gemv_lut20_neon(const PackedMatrix& W, const uint8_t* lut_lo, const uint8_t* lut_hi, int32_t num_groups,
                     int32_t* y, int32_t tile_begin, int32_t tile_end) {
    const size_t tile_bytes = ((static_cast<size_t>(num_groups) * 20u) + NBLX_ALIGN - 1) & ~(NBLX_ALIGN - 1);
    const uint8x16_t mask0f = vdupq_n_u8(0x0F);
    static constexpr uint16_t BIT_LO[8] = {1, 2, 4, 8, 16, 32, 64, 128};
    static constexpr uint16_t BIT_HI[8] = {256, 512, 1024, 2048, 4096, 8192, 16384, 32768};
    const uint16x8_t vbit_lo = vld1q_u16(BIT_LO);
    const uint16x8_t vbit_hi = vld1q_u16(BIT_HI);

    for (int32_t t = tile_begin; t < tile_end; ++t) {
        const uint8_t* tile_ptr = W.data.data() + static_cast<size_t>(t) * tile_bytes;
        int32x4_t acc32[8];
        for (int i = 0; i < 8; ++i) acc32[i] = vdupq_n_s32(0);
        int16x8_t acc16[4];
        for (int i = 0; i < 4; ++i) acc16[i] = vdupq_n_s16(0);
        int32_t inner_cnt = 0;

        for (int32_t g = 0; g < num_groups; ++g) {
            const uint8_t* g_ptr = tile_ptr + static_cast<size_t>(g) * 20u;
            const int8x16_t l_lo = vld1q_s8(reinterpret_cast<const int8_t*>(lut_lo + static_cast<size_t>(g) * 16u));
            const int8x16_t l_hi = vld1q_s8(reinterpret_cast<const int8_t*>(lut_hi + static_cast<size_t>(g) * 16u));

            const uint8x16_t packed = vld1q_u8(g_ptr);
            const uint8x16_t idx_lo = vandq_u8(packed, mask0f);
            const uint8x16_t idx_hi = vshrq_n_u8(packed, 4);

            int8x16x2_t z0 = vzipq_s8(neon_tbl16(l_lo, idx_lo), neon_tbl16(l_hi, idx_lo));
            int8x16x2_t z1 = vzipq_s8(neon_tbl16(l_lo, idx_hi), neon_tbl16(l_hi, idx_hi));
            int16x8_t v0 = vreinterpretq_s16_s8(z0.val[0]), v1 = vreinterpretq_s16_s8(z0.val[1]);
            int16x8_t v2 = vreinterpretq_s16_s8(z1.val[0]), v3 = vreinterpretq_s16_s8(z1.val[1]);

            uint16_t sm_lo = 0, sm_hi = 0;
            std::memcpy(&sm_lo, g_ptr + 16, sizeof(uint16_t));
            std::memcpy(&sm_hi, g_ptr + 18, sizeof(uint16_t));

            uint16x8_t m0 = vtstq_u16(vdupq_n_u16(sm_lo), vbit_lo);
            uint16x8_t m1 = vtstq_u16(vdupq_n_u16(sm_lo), vbit_hi);
            uint16x8_t m2 = vtstq_u16(vdupq_n_u16(sm_hi), vbit_lo);
            uint16x8_t m3 = vtstq_u16(vdupq_n_u16(sm_hi), vbit_hi);

            acc16[0] = vaddq_s16(acc16[0], vbslq_s16(m0, vnegq_s16(v0), v0));
            acc16[1] = vaddq_s16(acc16[1], vbslq_s16(m1, vnegq_s16(v1), v1));
            acc16[2] = vaddq_s16(acc16[2], vbslq_s16(m2, vnegq_s16(v2), v2));
            acc16[3] = vaddq_s16(acc16[3], vbslq_s16(m3, vnegq_s16(v3), v3));

            if (++inner_cnt == 64) {
                for (int i = 0; i < 4; ++i) {
                    acc32[2 * i + 0] = vaddw_s16(acc32[2 * i + 0], vget_low_s16(acc16[i]));
                    acc32[2 * i + 1] = vaddw_s16(acc32[2 * i + 1], vget_high_s16(acc16[i]));
                    acc16[i] = vdupq_n_s16(0);
                }
                inner_cnt = 0;
            }
        }
        if (inner_cnt > 0) {
            for (int i = 0; i < 4; ++i) {
                acc32[2 * i + 0] = vaddw_s16(acc32[2 * i + 0], vget_low_s16(acc16[i]));
                acc32[2 * i + 1] = vaddw_s16(acc32[2 * i + 1], vget_high_s16(acc16[i]));
            }
        }
        alignas(64) int32_t out_tile[32];
        for (int i = 0; i < 8; ++i) vst1q_s32(out_tile + i * 4, acc32[i]);
        const int32_t r_base = t * 32;
        const int32_t r_lim  = (r_base + 32 < W.rows) ? 32 : (W.rows - r_base);
        std::memcpy(y + r_base, out_tile, static_cast<size_t>(r_lim) * sizeof(int32_t));
    }
}

void gemv_col_major_relu2_neon(const PackedMatrix& W, const int32_t* nz_idx, const int8_t* nz_val,
                               int32_t nnz, int32_t* y, int32_t tile_begin, int32_t tile_end) {
    static constexpr int8_t LUT_DATA[16] = {0, 1, -1, 0,  0, 0, 0, 0,  0, 0, 0, 0,  0, 0, 0, 0};
    const int8x16_t lut2    = vld1q_s8(LUT_DATA);
    const uint8x16_t mask03 = vdupq_n_u8(0x03);
    const size_t tile_bytes = ((static_cast<size_t>(W.cols) * 16u) + NBLX_ALIGN - 1) & ~(NBLX_ALIGN - 1);

    for (int32_t t = tile_begin; t < tile_end; ++t) {
        const uint8_t* tile_ptr = W.data.data() + static_cast<size_t>(t) * tile_bytes;
        int32x4_t acc32[16];
        for (int i = 0; i < 16; ++i) acc32[i] = vdupq_n_s32(0);
        int16x8_t acc16[8];
        for (int i = 0; i < 8; ++i) acc16[i] = vdupq_n_s16(0);
        int32_t nz_cnt = 0;

        for (int32_t i = 0; i < nnz; ++i) {
            const int32_t k  = nz_idx[i];
            const int8_t  xk = nz_val[i];
            const int16x8_t vx16 = vdupq_n_s16(static_cast<int16_t>(xk));
            const uint8x16_t raw = vld1q_u8(tile_ptr + static_cast<size_t>(k) * 16u);

            int8x16_t w[4] = {
                neon_tbl16(lut2, vandq_u8(raw, mask03)),
                neon_tbl16(lut2, vandq_u8(vshrq_n_u8(raw, 2), mask03)),
                neon_tbl16(lut2, vandq_u8(vshrq_n_u8(raw, 4), mask03)),
                neon_tbl16(lut2, vandq_u8(vshrq_n_u8(raw, 6), mask03))
            };
            for (int s = 0; s < 4; ++s) {
                acc16[2 * s + 0] = vmlaq_s16(acc16[2 * s + 0], vmovl_s8(vget_low_s8(w[s])), vx16);
                acc16[2 * s + 1] = vmlaq_s16(acc16[2 * s + 1], vmovl_s8(vget_high_s8(w[s])), vx16);
            }
            if (++nz_cnt == 255) {
                for (int j = 0; j < 8; ++j) {
                    acc32[2 * j + 0] = vaddw_s16(acc32[2 * j + 0], vget_low_s16(acc16[j]));
                    acc32[2 * j + 1] = vaddw_s16(acc32[2 * j + 1], vget_high_s16(acc16[j]));
                    acc16[j] = vdupq_n_s16(0);
                }
                nz_cnt = 0;
            }
        }
        if (nz_cnt > 0) {
            for (int j = 0; j < 8; ++j) {
                acc32[2 * j + 0] = vaddw_s16(acc32[2 * j + 0], vget_low_s16(acc16[j]));
                acc32[2 * j + 1] = vaddw_s16(acc32[2 * j + 1], vget_high_s16(acc16[j]));
            }
        }
        alignas(64) int32_t out_tile[64];
        for (int i = 0; i < 16; ++i) vst1q_s32(out_tile + i * 4, acc32[i]);
        const int32_t r_base = t * 64;
        const int32_t r_lim  = (r_base + 64 < W.rows) ? 64 : (W.rows - r_base);
        std::memcpy(y + r_base, out_tile, static_cast<size_t>(r_lim) * sizeof(int32_t));
    }
}

} // namespace nibblx
#endif // __ARM_NEON || __aarch64__
