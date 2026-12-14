#pragma once

#include "nibblx/types.hpp"
#include "nibblx/thread_pool.hpp"
#include <cstdint>
#include <vector>

namespace nibblx {

// 128K Vocab Tied Embedding + LM Head Engine (v3.0: AVX-512 + AVX2 + ARM NEON):
// Supports BOTH:
//   1. Exact Q4_0 Baseline (18 bytes / 32 weights = 4.5 bpw -> ~184.7 MB for 128,256 x 2,560)
//   2. NIBBLX 2-Stage Coarse-to-Fine Shortlist LM Head:
//      - Stage 1: 1-Bit Sign-Projected Coarse Screening across all V rows (41.0 MB DRAM read)
//      - Stage 2: Exact Q4_0 Fine Rescoring ONLY on Top-K shortlist candidates (e.g. K=4096 -> 5.9 MB DRAM read)
//      - Guaranteed rescoring of stop tokens (128001, 128009), O(1) repetition penalty, and optional temp/top-p sampling.
class ShortlistLMHead {
public:
    static constexpr int32_t Q4_BLOCK = 32;
    static constexpr int32_t Q4_BYTES = 18; // 2B bf16 scale + 16B packed nibbles

    ShortlistLMHead() = default;

    void init_from_fp32(const float* w_fp32, int32_t vocab_size, int32_t hidden_size);
    void init_from_q4_raw(const uint8_t* q4_bytes, int32_t vocab_size, int32_t hidden_size);
    void init_synthetic(int32_t vocab_size, int32_t hidden_size, uint32_t seed = 1337);

    // Dequantize one embedding row into FP32 `out[0..hidden_size-1]` (tied embed_tokens lookup)
    void dequant_row(int32_t row, float* out) const noexcept;

    // Baseline Exact Q4_0: computes all V logits (reads full ~184.7 MB from DRAM)
    void forward_exact_q4(const float* x, float* logits_out, ISA isa, ThreadPool* pool = nullptr) const;

    // NIBBLX 2-Stage Coarse-to-Fine Shortlist (greedy or temp/top-p sampling)
    struct TopResult {
        int32_t best_token = 0;
        float   best_logit = -1e30f;
    };
    TopResult forward_shortlist(const float* x, int32_t shortlist_k, ISA isa, ThreadPool* pool = nullptr,
                                const uint8_t* repeat_mask = nullptr, float repeat_penalty = 1.0f,
                                float temperature = 0.0f, float top_p = 0.9f, uint64_t* rng_state = nullptr) const;

    int32_t vocab_size()  const noexcept { return vocab_size_; }
    int32_t hidden_size() const noexcept { return hidden_size_; }
    size_t  q4_bytes()    const noexcept { return q4_data_.size(); }
    size_t  coarse_bytes() const noexcept { return coarse_bits_.bytes() + coarse_scales_.bytes(); }

private:
    float eval_q4_row(int32_t row, const float* x, ISA isa) const noexcept;

    int32_t vocab_size_  = 0;
    int32_t hidden_size_ = 0;
    int32_t blocks_per_row_ = 0;
    int32_t coarse_words_per_row_ = 0; // uint64_t words per row (hidden_size / 64)

    AlignedBuffer<uint8_t>  q4_data_;       // [vocab_size * blocks_per_row * 18]
    AlignedBuffer<uint64_t> coarse_bits_;   // [vocab_size * (hidden_size / 64)] (1 bit/weight)
    AlignedBuffer<float>    coarse_scales_; // [vocab_size] mean(|W_row|)
};

} // namespace nibblx
