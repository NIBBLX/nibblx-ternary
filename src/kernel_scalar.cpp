#include "nibblx/kernels.hpp"
#include <cstring>

namespace nibblx {

void build_tl2_lut(const int8_t* x, int32_t num_groups, uint8_t* lut_lo, uint8_t* lut_hi) {
    for (int32_t g = 0; g < num_groups; ++g) {
        const int16_t x0 = static_cast<int16_t>(x[g * 3 + 0]);
        const int16_t x1 = static_cast<int16_t>(x[g * 3 + 1]);
        const int16_t x2 = static_cast<int16_t>(x[g * 3 + 2]);
        const int16_t lut[16] = {
            0, x2, static_cast<int16_t>(x1 - x2), x1, static_cast<int16_t>(x1 + x2),
            static_cast<int16_t>(x0 - x1 - x2), static_cast<int16_t>(x0 - x1), static_cast<int16_t>(x0 - x1 + x2),
            static_cast<int16_t>(x0 - x2), x0, static_cast<int16_t>(x0 + x2),
            static_cast<int16_t>(x0 + x1 - x2), static_cast<int16_t>(x0 + x1), static_cast<int16_t>(x0 + x1 + x2),
            0, 0
        };
        uint8_t* lo = lut_lo + static_cast<size_t>(g) * 16u;
        uint8_t* hi = lut_hi + static_cast<size_t>(g) * 16u;
        for (int i = 0; i < 16; ++i) {
            uint16_t u = static_cast<uint16_t>(lut[i]);
            lo[i] = static_cast<uint8_t>(u & 0xFFu);
            hi[i] = static_cast<uint8_t>((u >> 8) & 0xFFu);
        }
    }
}

void build_sherry125_lut(const int8_t* x, int32_t num_groups, uint8_t* lut_lo, uint8_t* lut_hi) {
    for (int32_t g = 0; g < num_groups; ++g) {
        const int16_t x0 = static_cast<int16_t>(x[g * 4 + 0]);
        const int16_t x1 = static_cast<int16_t>(x[g * 4 + 1]);
        const int16_t x2 = static_cast<int16_t>(x[g * 4 + 2]);
        const int16_t x3 = static_cast<int16_t>(x[g * 4 + 3]);
        const int16_t lut[16] = {
            0,
            x0, x1, x2, x3,
            static_cast<int16_t>(x0 + x1), static_cast<int16_t>(x0 + x2), static_cast<int16_t>(x0 + x3),
            static_cast<int16_t>(x1 + x2), static_cast<int16_t>(x1 + x3), static_cast<int16_t>(x2 + x3),
            static_cast<int16_t>(x0 - x1), static_cast<int16_t>(x0 - x2), static_cast<int16_t>(x0 - x3),
            static_cast<int16_t>(x1 - x2), static_cast<int16_t>(x2 - x3)
        };
        uint8_t* lo = lut_lo + static_cast<size_t>(g) * 16u;
        uint8_t* hi = lut_hi + static_cast<size_t>(g) * 16u;
        for (int i = 0; i < 16; ++i) {
            uint16_t u = static_cast<uint16_t>(lut[i]);
            lo[i] = static_cast<uint8_t>(u & 0xFFu);
            hi[i] = static_cast<uint8_t>((u >> 8) & 0xFFu);
        }
    }
}

void gemv_i2_s_scalar(const PackedMatrix& W, const int8_t* x, int32_t* y, int32_t row_begin, int32_t row_end) {
    static constexpr int8_t DEC[4] = {0, 1, -1, 0};
    const size_t row_bytes = static_cast<size_t>(W.padded_cols) / 4u;
    for (int32_t r = row_begin; r < row_end; ++r) {
        const uint8_t* src = W.data.data() + static_cast<size_t>(r) * row_bytes;
        int32_t acc = 0;
        for (int32_t c = 0; c < W.padded_cols; c += 4) {
            uint8_t b = src[c >> 2];
            acc += DEC[(b >> 0) & 3] * static_cast<int32_t>(x[c + 0]);
            acc += DEC[(b >> 2) & 3] * static_cast<int32_t>(x[c + 1]);
            acc += DEC[(b >> 4) & 3] * static_cast<int32_t>(x[c + 2]);
            acc += DEC[(b >> 6) & 3] * static_cast<int32_t>(x[c + 3]);
        }
        y[r] = acc;
    }
}

void gemv_lut20_scalar(const PackedMatrix& W, const uint8_t* lut_lo, const uint8_t* lut_hi, int32_t num_groups,
                       int32_t* y, int32_t tile_begin, int32_t tile_end) {
    const size_t tile_bytes = ((static_cast<size_t>(num_groups) * 20u) + NBLX_ALIGN - 1) & ~(NBLX_ALIGN - 1);

    for (int32_t t = tile_begin; t < tile_end; ++t) {
        const uint8_t* tile_ptr = W.data.data() + static_cast<size_t>(t) * tile_bytes;
        int32_t acc[32] = {};

        for (int32_t g = 0; g < num_groups; ++g) {
            const uint8_t* lo = lut_lo + static_cast<size_t>(g) * 16u;
            const uint8_t* hi = lut_hi + static_cast<size_t>(g) * 16u;
            const uint8_t* g_ptr = tile_ptr + static_cast<size_t>(g) * 20u;
            uint32_t sign_mask = 0;
            std::memcpy(&sign_mask, g_ptr + 16, sizeof(uint32_t));

            for (int32_t b = 0; b < 16; ++b) {
                uint8_t packed = g_ptr[b];
                uint8_t i0 = packed & 0x0Fu;
                uint8_t i1 = (packed >> 4) & 0x0Fu;
                int16_t v0 = static_cast<int16_t>(static_cast<uint16_t>(lo[i0]) | (static_cast<uint16_t>(hi[i0]) << 8));
                int16_t v1 = static_cast<int16_t>(static_cast<uint16_t>(lo[i1]) | (static_cast<uint16_t>(hi[i1]) << 8));
                acc[b]      += ((sign_mask >> b) & 1u) ? -static_cast<int32_t>(v0) : static_cast<int32_t>(v0);
                acc[b + 16] += ((sign_mask >> (b + 16)) & 1u) ? -static_cast<int32_t>(v1) : static_cast<int32_t>(v1);
            }
        }
        const int32_t r_base = t * 32;
        const int32_t r_lim  = (r_base + 32 < W.rows) ? 32 : (W.rows - r_base);
        for (int32_t j = 0; j < r_lim; ++j) y[r_base + j] = acc[j];
    }
}

void gemv_col_major_relu2_scalar(const PackedMatrix& W, const int32_t* nz_idx, const int8_t* nz_val, int32_t nnz,
                                 int32_t* y, int32_t tile_begin, int32_t tile_end) {
    static constexpr int8_t DEC[4] = {0, 1, -1, 0};
    const size_t tile_bytes = ((static_cast<size_t>(W.cols) * 16u) + NBLX_ALIGN - 1) & ~(NBLX_ALIGN - 1);

    for (int32_t t = tile_begin; t < tile_end; ++t) {
        const uint8_t* tile_ptr = W.data.data() + static_cast<size_t>(t) * tile_bytes;
        alignas(64) int32_t acc[64] = {};

        for (int32_t i = 0; i < nnz; ++i) {
            const int32_t k  = nz_idx[i];
            const int32_t xk = static_cast<int32_t>(nz_val[i]);
            const uint8_t* col_ptr = tile_ptr + static_cast<size_t>(k) * 16u;
            for (int32_t b = 0; b < 16; ++b) {
                uint8_t byte = col_ptr[b];
                acc[b +  0] += DEC[(byte >> 0) & 3] * xk;
                acc[b + 16] += DEC[(byte >> 2) & 3] * xk;
                acc[b + 32] += DEC[(byte >> 4) & 3] * xk;
                acc[b + 48] += DEC[(byte >> 6) & 3] * xk;
            }
        }
        const int32_t r_base = t * 64;
        const int32_t r_lim  = (r_base + 64 < W.rows) ? 64 : (W.rows - r_base);
        for (int32_t j = 0; j < r_lim; ++j) y[r_base + j] = acc[j];
    }
}

} // namespace nibblx
