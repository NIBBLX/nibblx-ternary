#include "nibblx/lm_head.hpp"
#include <cmath>
#include <cstring>
#include <algorithm>
#include <stdexcept>
#include <array>

#if defined(__AVX2__) || defined(__AVX512F__)
#include <immintrin.h>
#endif
#if defined(__ARM_NEON) || defined(__aarch64__)
#include <arm_neon.h>
#endif

namespace nibblx {

namespace {

inline uint16_t fp32_to_bf16(float f) noexcept {
    uint32_t u = 0;
    std::memcpy(&u, &f, 4);
    return static_cast<uint16_t>(u >> 16);
}
inline float bf16_to_fp32(uint16_t b) noexcept {
    uint32_t u = static_cast<uint32_t>(b) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, 4);
    return f;
}

inline int popcnt64(uint64_t x) noexcept {
#if defined(__GNUC__) || defined(__clang__)
    return __builtin_popcountll(x);
#else
    int c = 0;
    while (x) { x &= (x - 1); ++c; }
    return c;
#endif
}

inline float next_uniform_f32(uint64_t& state) noexcept {
    state ^= state << 13;
    state ^= state >> 7;
    state ^= state << 17;
    return static_cast<float>((state >> 40) & 0xFFFFFFu) / 16777216.0f;
}

#if defined(__AVX512F__) && defined(__AVX512BW__)
// Native 512-bit XNOR + nibble-LUT popcount (works on ALL AVX-512F+BW CPUs: Zen 4/5, Intel Xeon)
inline int32_t xnor_popcnt_avx512(const uint8_t* a, const uint8_t* b, int32_t bytes) noexcept {
    const __m512i lut = _mm512_broadcast_i32x4(_mm_setr_epi8(
        0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3, 3, 4
    ));
    const __m512i mask0f = _mm512_set1_epi8(0x0F);
    const __m512i ones   = _mm512_set1_epi8(-1);
    const __m512i zero   = _mm512_setzero_si512();
    __m512i total = _mm512_setzero_si512();

    int32_t i = 0;
    for (; i + 64 <= bytes; i += 64) {
        __m512i va = _mm512_loadu_si512(reinterpret_cast<const void*>(a + i));
        __m512i vb = _mm512_loadu_si512(reinterpret_cast<const void*>(b + i));
        __m512i xnor_v = _mm512_xor_si512(_mm512_xor_si512(va, vb), ones);
        __m512i lo = _mm512_shuffle_epi8(lut, _mm512_and_si512(xnor_v, mask0f));
        __m512i hi = _mm512_shuffle_epi8(lut, _mm512_and_si512(_mm512_srli_epi16(xnor_v, 4), mask0f));
        __m512i cnt8 = _mm512_add_epi8(lo, hi);
        total = _mm512_add_epi64(total, _mm512_sad_epu8(cnt8, zero));
    }
    alignas(64) uint64_t tmp[8];
    _mm512_store_si512(reinterpret_cast<void*>(tmp), total);
    int32_t sum = static_cast<int32_t>(tmp[0] + tmp[1] + tmp[2] + tmp[3] + tmp[4] + tmp[5] + tmp[6] + tmp[7]);
    for (; i + 8 <= bytes; i += 8) {
        uint64_t wa, wb;
        std::memcpy(&wa, a + i, 8);
        std::memcpy(&wb, b + i, 8);
        sum += popcnt64(~(wa ^ wb));
    }
    return sum;
}
#endif

#if defined(__AVX2__)
// Ultra-fast AVX2 256-bit XNOR + vpshufb popcount over 32-byte aligned rows (320 bytes = 10 YMM loads for D=2560)
inline int32_t xnor_popcnt_avx2(const uint8_t* a, const uint8_t* b, int32_t bytes) noexcept {
    const __m256i lut    = _mm256_setr_epi8(
        0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3, 3, 4,
        0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3, 3, 4
    );
    const __m256i mask0f = _mm256_set1_epi8(0x0F);
    const __m256i ones   = _mm256_set1_epi8(-1);
    const __m256i zero   = _mm256_setzero_si256();
    __m256i total = _mm256_setzero_si256();

    int32_t i = 0;
    for (; i + 32 <= bytes; i += 32) {
        __m256i va = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a + i));
        __m256i vb = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b + i));
        __m256i xnor_v = _mm256_xor_si256(_mm256_xor_si256(va, vb), ones);
        __m256i lo = _mm256_shuffle_epi8(lut, _mm256_and_si256(xnor_v, mask0f));
        __m256i hi = _mm256_shuffle_epi8(lut, _mm256_and_si256(_mm256_srli_epi16(xnor_v, 4), mask0f));
        __m256i cnt8 = _mm256_add_epi8(lo, hi);
        total = _mm256_add_epi64(total, _mm256_sad_epu8(cnt8, zero));
    }
    alignas(32) uint64_t tmp[4];
    _mm256_store_si256(reinterpret_cast<__m256i*>(tmp), total);
    int32_t sum = static_cast<int32_t>(tmp[0] + tmp[1] + tmp[2] + tmp[3]);
    for (; i + 8 <= bytes; i += 8) {
        uint64_t wa, wb;
        std::memcpy(&wa, a + i, 8);
        std::memcpy(&wb, b + i, 8);
        sum += popcnt64(~(wa ^ wb));
    }
    return sum;
}
#endif

#if defined(__ARM_NEON) || defined(__aarch64__)
// Native ARM NEON hardware vcntq_u8 XNOR popcount (Apple Silicon M1-M4 / ARM64)
inline int32_t xnor_popcnt_neon(const uint8_t* a, const uint8_t* b, int32_t bytes) noexcept {
    int32_t sum = 0;
    int32_t i = 0;
    for (; i + 16 <= bytes; i += 16) {
        uint8x16_t va = vld1q_u8(a + i);
        uint8x16_t vb = vld1q_u8(b + i);
        uint8x16_t xn = vmvnq_u8(veorq_u8(va, vb));
        uint8x16_t cnt = vcntq_u8(xn);
#if defined(__aarch64__)
        sum += static_cast<int32_t>(vaddlvq_u8(cnt));
#else
        uint16x8_t p16 = vpaddlq_u8(cnt);
        uint32x4_t p32 = vpaddlq_u16(p16);
        uint64x2_t p64 = vpaddlq_u32(p32);
        sum += static_cast<int32_t>(vgetq_lane_u64(p64, 0) + vgetq_lane_u64(p64, 1));
#endif
    }
    for (; i + 8 <= bytes; i += 8) {
        uint64_t wa, wb;
        std::memcpy(&wa, a + i, 8);
        std::memcpy(&wb, b + i, 8);
        sum += popcnt64(~(wa ^ wb));
    }
    return sum;
}
#endif

} // namespace

void ShortlistLMHead::init_from_fp32(const float* w_fp32, int32_t vocab_size, int32_t hidden_size) {
    if ((hidden_size % 64) != 0) {
        throw std::invalid_argument("ShortlistLMHead requires hidden_size divisible by 64");
    }
    vocab_size_ = vocab_size;
    hidden_size_ = hidden_size;
    blocks_per_row_ = hidden_size / Q4_BLOCK;
    coarse_words_per_row_ = hidden_size / 64;

    q4_data_.resize(static_cast<size_t>(vocab_size) * blocks_per_row_ * Q4_BYTES);
    coarse_bits_.resize(static_cast<size_t>(vocab_size) * coarse_words_per_row_);
    coarse_scales_.resize(static_cast<size_t>(vocab_size));

    for (int32_t v = 0; v < vocab_size; ++v) {
        const float* row = w_fp32 + static_cast<size_t>(v) * hidden_size;
        uint8_t* dst_row = q4_data_.data() + static_cast<size_t>(v) * blocks_per_row_ * Q4_BYTES;
        uint64_t* c_row  = coarse_bits_.data() + static_cast<size_t>(v) * coarse_words_per_row_;

        double sum_abs = 0.0;
        for (int32_t b = 0; b < blocks_per_row_; ++b) {
            const float* blk = row + b * Q4_BLOCK;
            float max_a = 0.0f;
            for (int i = 0; i < Q4_BLOCK; ++i) {
                float a = std::fabs(blk[i]);
                sum_abs += a;
                if (a > max_a) max_a = a;
            }
            float scale = (max_a > 1e-12f) ? (max_a / 7.0f) : 0.0f;
            float inv_s = (scale > 0.0f) ? (1.0f / scale) : 0.0f;
            uint16_t s16 = fp32_to_bf16(scale);

            uint8_t* bd = dst_row + static_cast<size_t>(b) * Q4_BYTES;
            std::memcpy(bd, &s16, 2);
            for (int i = 0; i < 16; ++i) {
                int q0 = std::clamp(static_cast<int>(std::nearbyint(blk[i] * inv_s)) + 8, 0, 15);
                int q1 = std::clamp(static_cast<int>(std::nearbyint(blk[i + 16] * inv_s)) + 8, 0, 15);
                bd[2 + i] = static_cast<uint8_t>(q0 | (q1 << 4));
            }
        }
        coarse_scales_[v] = static_cast<float>(sum_abs / static_cast<double>(hidden_size));

        for (int32_t w = 0; w < coarse_words_per_row_; ++w) {
            uint64_t bits = 0;
            for (int j = 0; j < 64; ++j) {
                if (row[w * 64 + j] >= 0.0f) bits |= (1ull << j);
            }
            c_row[w] = bits;
        }
    }
}

void ShortlistLMHead::init_synthetic(int32_t vocab_size, int32_t hidden_size, uint32_t seed) {
    if ((hidden_size % 64) != 0) {
        throw std::invalid_argument("ShortlistLMHead requires hidden_size divisible by 64");
    }
    vocab_size_ = vocab_size;
    hidden_size_ = hidden_size;
    blocks_per_row_ = hidden_size / Q4_BLOCK;
    coarse_words_per_row_ = hidden_size / 64;

    q4_data_.resize(static_cast<size_t>(vocab_size) * blocks_per_row_ * Q4_BYTES);
    coarse_bits_.resize(static_cast<size_t>(vocab_size) * coarse_words_per_row_);
    coarse_scales_.resize(static_cast<size_t>(vocab_size));

    uint64_t s = static_cast<uint64_t>(seed) ^ 0x9E3779B97F4A7C15ull;
    auto next_u64 = [&]() -> uint64_t {
        s ^= s << 13; s ^= s >> 7; s ^= s << 17; return s;
    };

    const uint16_t unit_scale = fp32_to_bf16(0.02f);
    for (int32_t v = 0; v < vocab_size; ++v) {
        uint8_t* dst_row = q4_data_.data() + static_cast<size_t>(v) * blocks_per_row_ * Q4_BYTES;
        uint64_t* c_row  = coarse_bits_.data() + static_cast<size_t>(v) * coarse_words_per_row_;
        for (int32_t b = 0; b < blocks_per_row_; ++b) {
            uint8_t* bd = dst_row + static_cast<size_t>(b) * Q4_BYTES;
            std::memcpy(bd, &unit_scale, 2);
            uint64_t r0 = next_u64(), r1 = next_u64();
            std::memcpy(bd + 2,  &r0, 8);
            std::memcpy(bd + 10, &r1, 8);
        }
        for (int32_t w = 0; w < coarse_words_per_row_; ++w) c_row[w] = next_u64();
        coarse_scales_[v] = 0.08f;
    }
}

float ShortlistLMHead::eval_q4_row(int32_t row, const float* x, ISA isa) const noexcept {
    const uint8_t* src = q4_data_.data() + static_cast<size_t>(row) * blocks_per_row_ * Q4_BYTES;

#if defined(__AVX512F__) && defined(__AVX512BW__)
    if (isa == ISA::AVX512) {
        const __m128i mask0f = _mm_set1_epi8(0x0F);
        const __m128i bias8  = _mm_set1_epi8(8);
        __m512 acc = _mm512_setzero_ps();

        for (int32_t b = 0; b < blocks_per_row_; ++b) {
            const uint8_t* bd = src + static_cast<size_t>(b) * Q4_BYTES;
            uint16_t s16 = 0;
            std::memcpy(&s16, bd, 2);
            const __m512 vscale = _mm512_set1_ps(bf16_to_fp32(s16));

            const __m128i p  = _mm_loadu_si128(reinterpret_cast<const __m128i*>(bd + 2));
            const __m128i q0 = _mm_sub_epi8(_mm_and_si128(p, mask0f), bias8);
            const __m128i q1 = _mm_sub_epi8(_mm_and_si128(_mm_srli_epi16(p, 4), mask0f), bias8);

            const float* xb = x + b * 32;
            __m512 f0 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(q0));
            __m512 f1 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(q1));
            __m512 s_blk = _mm512_mul_ps(f0, _mm512_loadu_ps(xb + 0));
            s_blk = _mm512_fmadd_ps(f1, _mm512_loadu_ps(xb + 16), s_blk);
            acc = _mm512_fmadd_ps(s_blk, vscale, acc);
        }
        return _mm512_reduce_add_ps(acc);
    }
#endif

#if defined(__AVX2__)
    if (isa == ISA::AVX2 || isa == ISA::AVX512) {
        const __m128i mask0f = _mm_set1_epi8(0x0F);
        const __m128i bias8  = _mm_set1_epi8(8);
        __m256 acc = _mm256_setzero_ps();

        for (int32_t b = 0; b < blocks_per_row_; ++b) {
            const uint8_t* bd = src + static_cast<size_t>(b) * Q4_BYTES;
            uint16_t s16 = 0;
            std::memcpy(&s16, bd, 2);
            const __m256 vscale = _mm256_set1_ps(bf16_to_fp32(s16));

            const __m128i p  = _mm_loadu_si128(reinterpret_cast<const __m128i*>(bd + 2));
            const __m128i q0 = _mm_sub_epi8(_mm_and_si128(p, mask0f), bias8);
            const __m128i q1 = _mm_sub_epi8(_mm_and_si128(_mm_srli_epi16(p, 4), mask0f), bias8);

            const float* xb = x + b * 32;
            __m256 s_blk = _mm256_setzero_ps();
            s_blk = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q0)),
                                    _mm256_loadu_ps(xb +  0), s_blk);
            s_blk = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q0, 8))),
                                    _mm256_loadu_ps(xb +  8), s_blk);
            s_blk = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q1)),
                                    _mm256_loadu_ps(xb + 16), s_blk);
            s_blk = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q1, 8))),
                                    _mm256_loadu_ps(xb + 24), s_blk);

            acc = _mm256_fmadd_ps(s_blk, vscale, acc);
        }
        __m128 lo = _mm256_castps256_ps128(acc);
        __m128 hi = _mm256_extractf128_ps(acc, 1);
        __m128 s  = _mm_add_ps(lo, hi);
        s = _mm_add_ps(s, _mm_movehl_ps(s, s));
        s = _mm_add_ss(s, _mm_shuffle_ps(s, s, 1));
        return _mm_cvtss_f32(s);
    }
#endif

#if defined(__ARM_NEON) || defined(__aarch64__)
    if (isa == ISA::NEON) {
        const uint8x16_t mask0f = vdupq_n_u8(0x0F);
        const int8x16_t  bias8  = vdupq_n_s8(8);
        float32x4_t acc = vdupq_n_f32(0.0f);

        for (int32_t b = 0; b < blocks_per_row_; ++b) {
            const uint8_t* bd = src + static_cast<size_t>(b) * Q4_BYTES;
            uint16_t s16 = 0;
            std::memcpy(&s16, bd, 2);
            const float32x4_t vscale = vdupq_n_f32(bf16_to_fp32(s16));

            uint8x16_t p  = vld1q_u8(bd + 2);
            int8x16_t  q0 = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(p, mask0f)), bias8);
            int8x16_t  q1 = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(p, 4)), bias8);

            const float* xb = x + b * 32;
            int16x8_t q0_lo = vmovl_s8(vget_low_s8(q0));
            int16x8_t q0_hi = vmovl_s8(vget_high_s8(q0));
            int16x8_t q1_lo = vmovl_s8(vget_low_s8(q1));
            int16x8_t q1_hi = vmovl_s8(vget_high_s8(q1));

            float32x4_t s_blk = vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(q0_lo))),  vld1q_f32(xb +  0));
            s_blk = vmlaq_f32(s_blk, vcvtq_f32_s32(vmovl_s16(vget_high_s16(q0_lo))), vld1q_f32(xb +  4));
            s_blk = vmlaq_f32(s_blk, vcvtq_f32_s32(vmovl_s16(vget_low_s16(q0_hi))),  vld1q_f32(xb +  8));
            s_blk = vmlaq_f32(s_blk, vcvtq_f32_s32(vmovl_s16(vget_high_s16(q0_hi))), vld1q_f32(xb + 12));
            s_blk = vmlaq_f32(s_blk, vcvtq_f32_s32(vmovl_s16(vget_low_s16(q1_lo))),  vld1q_f32(xb + 16));
            s_blk = vmlaq_f32(s_blk, vcvtq_f32_s32(vmovl_s16(vget_high_s16(q1_lo))), vld1q_f32(xb + 20));
            s_blk = vmlaq_f32(s_blk, vcvtq_f32_s32(vmovl_s16(vget_low_s16(q1_hi))),  vld1q_f32(xb + 24));
            s_blk = vmlaq_f32(s_blk, vcvtq_f32_s32(vmovl_s16(vget_high_s16(q1_hi))), vld1q_f32(xb + 28));
            acc = vmlaq_f32(acc, s_blk, vscale);
        }
#if defined(__aarch64__)
        return vaddvq_f32(acc);
#else
        float32x2_t s2 = vadd_f32(vget_low_f32(acc), vget_high_f32(acc));
        return vget_lane_f32(vpadd_f32(s2, s2), 0);
#endif
    }
#endif

    (void)isa;
    float sum = 0.0f;
    for (int32_t b = 0; b < blocks_per_row_; ++b) {
        const uint8_t* bd = src + static_cast<size_t>(b) * Q4_BYTES;
        uint16_t s16 = 0;
        std::memcpy(&s16, bd, 2);
        const float scale = bf16_to_fp32(s16);
        const float* xb = x + b * 32;
        float bsum = 0.0f;
        for (int i = 0; i < 16; ++i) {
            int q0 = static_cast<int>(bd[2 + i] & 0x0Fu) - 8;
            int q1 = static_cast<int>((bd[2 + i] >> 4) & 0x0Fu) - 8;
            bsum += static_cast<float>(q0) * xb[i] + static_cast<float>(q1) * xb[i + 16];
        }
        sum += bsum * scale;
    }
    return sum;
}

void ShortlistLMHead::forward_exact_q4(const float* x, float* logits_out, ISA isa, ThreadPool* pool) const {
    if (!pool || pool->size() <= 1) {
        for (int32_t v = 0; v < vocab_size_; ++v) logits_out[v] = eval_q4_row(v, x, isa);
        return;
    }
    pool->parallel_for_threads([&](int tid, int nt) {
        int32_t v0 = (vocab_size_ * tid) / nt;
        int32_t v1 = (vocab_size_ * (tid + 1)) / nt;
        for (int32_t v = v0; v < v1; ++v) logits_out[v] = eval_q4_row(v, x, isa);
    });
}

ShortlistLMHead::TopResult ShortlistLMHead::forward_shortlist(const float* x, int32_t shortlist_k,
                                                              ISA isa, ThreadPool* pool,
                                                              const uint8_t* repeat_mask, float repeat_penalty,
                                                              float temperature, float top_p, uint64_t* rng_state) const {
    shortlist_k = std::clamp(shortlist_k, 1, vocab_size_);

    thread_local AlignedBuffer<uint64_t> x_bits;
    thread_local AlignedBuffer<float>    coarse_scores;
    if (x_bits.size() < static_cast<size_t>(coarse_words_per_row_)) {
        x_bits.resize(static_cast<size_t>(coarse_words_per_row_));
    }
    if (coarse_scores.size() < static_cast<size_t>(vocab_size_)) {
        coarse_scores.resize(static_cast<size_t>(vocab_size_));
    }

    for (int32_t w = 0; w < coarse_words_per_row_; ++w) {
        uint64_t bits = 0;
        for (int j = 0; j < 64; ++j) {
            if (x[w * 64 + j] >= 0.0f) bits |= (1ull << j);
        }
        x_bits[w] = bits;
    }

    const uint64_t* xb_ptr = x_bits.data();
    const uint8_t*  xb_b   = reinterpret_cast<const uint8_t*>(xb_ptr);
    float* cs_ptr          = coarse_scores.data();
    const int32_t words    = coarse_words_per_row_;
    const int32_t row_b    = words * 8;
    const int32_t D        = hidden_size_;

    // STAGE 1: AVX-512 / AVX2 / ARM NEON 1-bit XNOR+POPCNT coarse screening
    const int nt = (pool && pool->size() > 1) ? pool->size() : 1;
    std::vector<float> t_min(nt, 1e30f), t_max(nt, -1e30f);

    auto stage1_range = [&](int tid, int n_threads) {
        int32_t v0 = (vocab_size_ * tid) / n_threads;
        int32_t v1 = (vocab_size_ * (tid + 1)) / n_threads;
        float lmin = 1e30f, lmax = -1e30f;

        for (int32_t v = v0; v < v1; ++v) {
            int32_t matches = 0;
            const uint8_t* cw_b = reinterpret_cast<const uint8_t*>(coarse_bits_.data() + static_cast<size_t>(v) * words);
            (void)cw_b; (void)xb_b; (void)row_b;
#if defined(__AVX512F__) && defined(__AVX512BW__)
            if (isa == ISA::AVX512) {
                matches = xnor_popcnt_avx512(cw_b, xb_b, row_b);
            } else
#endif
#if defined(__AVX2__)
            if (isa == ISA::AVX2 || isa == ISA::AVX512) {
                matches = xnor_popcnt_avx2(cw_b, xb_b, row_b);
            } else
#endif
#if defined(__ARM_NEON) || defined(__aarch64__)
            if (isa == ISA::NEON) {
                matches = xnor_popcnt_neon(cw_b, xb_b, row_b);
            } else
#endif
            {
                const uint64_t* cw = coarse_bits_.data() + static_cast<size_t>(v) * words;
                for (int32_t w = 0; w < words; ++w) matches += popcnt64(~(cw[w] ^ xb_ptr[w]));
            }
            float sc = static_cast<float>(2 * matches - D) * coarse_scales_[v];
            cs_ptr[v] = sc;
            if (sc < lmin) lmin = sc;
            if (sc > lmax) lmax = sc;
        }
        t_min[tid] = lmin;
        t_max[tid] = lmax;
    };

    if (nt <= 1) stage1_range(0, 1);
    else pool->parallel_for_threads(stage1_range);

    float gmin = t_min[0], gmax = t_max[0];
    for (int t = 1; t < nt; ++t) {
        if (t_min[t] < gmin) gmin = t_min[t];
        if (t_max[t] > gmax) gmax = t_max[t];
    }

    // O(V) 256-bin histogram threshold selection
    float thresh = gmin;
    if (gmax > gmin + 1e-12f) {
        std::array<int32_t, 256> hist{};
        const float inv_span = 255.0f / (gmax - gmin);
        for (int32_t v = 0; v < vocab_size_; ++v) {
            int b = static_cast<int>((cs_ptr[v] - gmin) * inv_span);
            if (b < 0) b = 0;
            if (b > 255) b = 255;
            ++hist[b];
        }
        int32_t accum = 0;
        int cut_bin = 0;
        for (int b = 255; b >= 0; --b) {
            accum += hist[b];
            if (accum >= shortlist_k) {
                cut_bin = b;
                break;
            }
        }
        thresh = gmin + (static_cast<float>(cut_bin) / 255.0f) * (gmax - gmin);
    }

    thread_local std::vector<int32_t> cand_ids;
    cand_ids.clear();
    cand_ids.reserve(static_cast<size_t>(shortlist_k) + 256u);
    bool has_eos = false, has_eot = false;
    for (int32_t v = 0; v < vocab_size_; ++v) {
        if (cs_ptr[v] >= thresh) {
            if (v == 128001) has_eos = true;
            if (v == 128009) has_eot = true;
            cand_ids.push_back(v);
            if (static_cast<int32_t>(cand_ids.size()) >= shortlist_k) break;
        }
    }
    if (vocab_size_ > 128009) {
        if (!has_eos) cand_ids.push_back(128001);
        if (!has_eot) cand_ids.push_back(128009);
    }

    const int32_t n_cand = static_cast<int32_t>(cand_ids.size());
    const int32_t* cid_ptr = cand_ids.data();
    const bool use_rp = (repeat_mask != nullptr && repeat_penalty > 1.0f);

    // Fast path: Greedy argmax (temperature <= 0)
    if (temperature <= 0.0f || rng_state == nullptr) {
        std::vector<TopResult> local_best(nt);
        auto stage2_range = [&](int tid, int n_threads) {
            int32_t i0 = (n_cand * tid) / n_threads;
            int32_t i1 = (n_cand * (tid + 1)) / n_threads;
            TopResult lb{};
            for (int32_t i = i0; i < i1; ++i) {
                int32_t tok_id = cid_ptr[i];
                float val = eval_q4_row(tok_id, x, isa);
                if (use_rp && repeat_mask[tok_id] && tok_id != 128001 && tok_id != 128009) {
                    val = (val > 0.0f) ? (val / repeat_penalty) : (val * repeat_penalty);
                }
                if (val > lb.best_logit) {
                    lb.best_logit = val;
                    lb.best_token = tok_id;
                }
            }
            local_best[tid] = lb;
        };

        if (nt <= 1) stage2_range(0, 1);
        else pool->parallel_for_threads(stage2_range);

        TopResult best = local_best[0];
        for (int t = 1; t < nt; ++t) {
            if (local_best[t].best_logit > best.best_logit) best = local_best[t];
        }
        return best;
    }

    // Sampling path: score all K candidates, then top-64 + nucleus (top-p) sampling
    thread_local std::vector<float> cand_logits;
    if (cand_logits.size() < static_cast<size_t>(n_cand)) cand_logits.resize(static_cast<size_t>(n_cand));
    float* cl_ptr = cand_logits.data();

    auto stage2_all = [&](int tid, int n_threads) {
        int32_t i0 = (n_cand * tid) / n_threads;
        int32_t i1 = (n_cand * (tid + 1)) / n_threads;
        for (int32_t i = i0; i < i1; ++i) {
            int32_t tok_id = cid_ptr[i];
            float val = eval_q4_row(tok_id, x, isa);
            if (use_rp && repeat_mask[tok_id] && tok_id != 128001 && tok_id != 128009) {
                val = (val > 0.0f) ? (val / repeat_penalty) : (val * repeat_penalty);
            }
            cl_ptr[i] = val;
        }
    };
    if (nt <= 1) stage2_all(0, 1);
    else pool->parallel_for_threads(stage2_all);

    const int32_t top_k = std::min<int32_t>(n_cand, 64);
    std::vector<std::pair<float, int32_t>> scored;
    scored.reserve(static_cast<size_t>(n_cand));
    for (int32_t i = 0; i < n_cand; ++i) scored.emplace_back(cl_ptr[i], cid_ptr[i]);
    std::partial_sort(scored.begin(), scored.begin() + top_k, scored.end(),
                      [](const auto& a, const auto& b) { return a.first > b.first; });
    scored.resize(static_cast<size_t>(top_k));

    const float max_l = scored[0].first;
    const float inv_t = 1.0f / std::max(temperature, 1e-4f);
    std::vector<float> probs(static_cast<size_t>(top_k));
    float sum_p = 0.0f;
    for (int32_t i = 0; i < top_k; ++i) {
        probs[static_cast<size_t>(i)] = std::exp((scored[static_cast<size_t>(i)].first - max_l) * inv_t);
        sum_p += probs[static_cast<size_t>(i)];
    }
    float inv_sum = (sum_p > 0.0f) ? (1.0f / sum_p) : 1.0f;
    float cum = 0.0f;
    int32_t cutoff = top_k;
    for (int32_t i = 0; i < top_k; ++i) {
        probs[static_cast<size_t>(i)] *= inv_sum;
        cum += probs[static_cast<size_t>(i)];
        if (cum >= top_p && i >= 0) {
            cutoff = i + 1;
            break;
        }
    }
    float norm_cut = 0.0f;
    for (int32_t i = 0; i < cutoff; ++i) norm_cut += probs[static_cast<size_t>(i)];
    float r = next_uniform_f32(*rng_state) * norm_cut;
    float acc = 0.0f;
    for (int32_t i = 0; i < cutoff; ++i) {
        acc += probs[static_cast<size_t>(i)];
        if (r <= acc || i == cutoff - 1) {
            return TopResult{scored[static_cast<size_t>(i)].second, scored[static_cast<size_t>(i)].first};
        }
    }
    return TopResult{scored[0].second, scored[0].first};
}


void ShortlistLMHead::init_from_q4_raw(const uint8_t* q4_bytes, int32_t vocab_size, int32_t hidden_size) {
    if ((hidden_size % 64) != 0) {
        throw std::invalid_argument("ShortlistLMHead::init_from_q4_raw requires hidden_size divisible by 64");
    }
    vocab_size_ = vocab_size;
    hidden_size_ = hidden_size;
    blocks_per_row_ = hidden_size / Q4_BLOCK;
    coarse_words_per_row_ = hidden_size / 64;

    const size_t row_bytes = static_cast<size_t>(blocks_per_row_) * Q4_BYTES;
    const size_t total_q4 = static_cast<size_t>(vocab_size) * row_bytes;
    q4_data_.resize(total_q4);
    std::memcpy(q4_data_.data(), q4_bytes, total_q4);

    coarse_bits_.resize(static_cast<size_t>(vocab_size) * coarse_words_per_row_);
    coarse_scales_.resize(static_cast<size_t>(vocab_size));

    std::vector<float> tmp_row(static_cast<size_t>(hidden_size));
    for (int32_t v = 0; v < vocab_size; ++v) {
        dequant_row(v, tmp_row.data());
        double sum_abs = 0.0;
        for (int32_t i = 0; i < hidden_size; ++i) {
            sum_abs += std::fabs(tmp_row[static_cast<size_t>(i)]);
        }
        coarse_scales_[v] = static_cast<float>(sum_abs / static_cast<double>(hidden_size));
        uint64_t* c_row = coarse_bits_.data() + static_cast<size_t>(v) * coarse_words_per_row_;
        for (int32_t w = 0; w < coarse_words_per_row_; ++w) {
            uint64_t bits = 0;
            for (int j = 0; j < 64; ++j) {
                if (tmp_row[static_cast<size_t>(w * 64 + j)] >= 0.0f) bits |= (1ull << j);
            }
            c_row[w] = bits;
        }
    }
}

void ShortlistLMHead::dequant_row(int32_t row, float* out) const noexcept {
    const uint8_t* src = q4_data_.data() + static_cast<size_t>(row) * blocks_per_row_ * Q4_BYTES;
    for (int32_t b = 0; b < blocks_per_row_; ++b) {
        const uint8_t* bd = src + static_cast<size_t>(b) * Q4_BYTES;
        uint16_t s16 = 0;
        std::memcpy(&s16, bd, 2);
        const float scale = bf16_to_fp32(s16);
        float* dst = out + b * Q4_BLOCK;
        for (int i = 0; i < 16; ++i) {
            uint8_t byte = bd[2 + i];
            int q0 = static_cast<int>(byte & 0x0Fu) - 8;
            int q1 = static_cast<int>(byte >> 4) - 8;
            dst[i]      = static_cast<float>(q0) * scale;
            dst[i + 16] = static_cast<float>(q1) * scale;
        }
    }
}

} // namespace nibblx
