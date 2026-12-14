#pragma once

#include "nibblx/types.hpp"
#include "nibblx/transformer.hpp"
#include "nibblx/lm_head.hpp"
#include "nibblx/kv_cache.hpp"
#include "nibblx/thread_pool.hpp"
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace nibblx {

enum class SpeculateMode : uint8_t {
    OFF        = 0,
    NGRAM      = 1,
    EARLY_EXIT = 2,
    HYBRID     = 3
};

inline const char* speculate_mode_name(SpeculateMode m) noexcept {
    switch (m) {
        case SpeculateMode::OFF:        return "off";
        case SpeculateMode::NGRAM:      return "ngram";
        case SpeculateMode::EARLY_EXIT: return "early-exit";
        case SpeculateMode::HYBRID:     return "hybrid";
    }
    return "off";
}

struct AccuracyReport {
    int32_t steps          = 0;
    int32_t top1_matches   = 0;
    double  avg_logit_diff = 0.0;
    double  max_logit_diff = 0.0;
    double match_pct() const noexcept {
        return (steps > 0) ? (100.0 * static_cast<double>(top1_matches) / static_cast<double>(steps)) : 0.0;
    }
};

struct GenerateStats {
    int32_t prompt_tokens    = 0;
    int32_t generated_tokens = 0;
    int32_t spec_drafted     = 0;
    int32_t spec_accepted    = 0;
    int32_t spec_ngram_hits  = 0;
    int32_t spec_ee_hits     = 0;
    double  prefill_ms       = 0.0;
    double  decode_ms        = 0.0;
    double  peak_rss_mb      = 0.0;

    double prefill_tok_s() const noexcept {
        return (prefill_ms > 0.0) ? (1000.0 * prompt_tokens / prefill_ms) : 0.0;
    }
    double decode_tok_s() const noexcept {
        return (decode_ms > 0.0) ? (1000.0 * generated_tokens / decode_ms) : 0.0;
    }
};

class BitNetModel {
public:
    BitNetModel() = default;

    void load_nblx(const std::string& path, int32_t max_seq_len = 4096, int32_t num_threads = 0);
    void reset_kv_cache();
    void truncate_kv_cache(int32_t new_len);

    // Single-token decode step (full model)
    int32_t forward_step(int32_t token_id, int32_t pos,
                         bool compute_logits = true,
                         bool use_shortlist = true,
                         int32_t shortlist_k = 4096,
                         float repeat_penalty = 1.0f,
                         float temperature = 0.0f,
                         float top_p = 0.9f,
                         uint64_t* rng_state = nullptr);

    // v2.1 Early-Exit Self-Speculation draft step (runs only first `draft_layers` layers)
    int32_t forward_draft_step(int32_t token_id, int32_t pos,
                               int32_t draft_layers,
                               bool use_shortlist = true,
                               int32_t shortlist_k = 4096);

    // v2.1 100% Micro-Batched Forward Step (B <= 8 tokens) for Vec-LUT prefill & speculative verification
    void forward_batch(const int32_t* token_ids, int32_t count, int32_t start_pos,
                       int32_t* out_next_tokens,
                       bool compute_all_logits,
                       bool use_shortlist = true,
                       int32_t shortlist_k = 4096);

    // Full prefill (micro-batched) + autoregressive decode (with 2-Tier Hybrid Universal Speculative Decoding)
    GenerateStats generate(const std::vector<int32_t>& prompt_ids,
                           int32_t max_new_tokens,
                           bool use_shortlist,
                           int32_t shortlist_k,
                           const std::function<bool(int32_t)>& on_token,
                           int32_t speculate_k = 0,
                           SpeculateMode spec_mode = SpeculateMode::HYBRID,
                           float repeat_penalty = 1.0f,
                           float temperature = 0.0f,
                           float top_p = 0.9f,
                           uint32_t seed = 42);

    // v3.0 Real-Model Accuracy Auditor: compares Shortlist(K) vs Exact Q4_0 across `steps` tokens
    AccuracyReport verify_shortlist_accuracy(const std::vector<int32_t>& prompt_ids,
                                             int32_t steps,
                                             int32_t shortlist_k = 4096);

    const BitNetConfig& config() const noexcept { return cfg_; }
    ISA active_isa() const noexcept { return isa_; }
    int32_t num_threads() const noexcept { return num_threads_; }

    static double current_peak_rss_mb() noexcept;

private:
    int32_t eval_lm_head(const float* hidden_final, bool use_shortlist, int32_t shortlist_k, float repeat_penalty = 1.0f, float temperature = 0.0f, float top_p = 0.9f, uint64_t* rng_state = nullptr);

    BitNetConfig cfg_;
    ISA isa_ = ISA::SCALAR;
    int32_t num_threads_ = 1;

    std::vector<BitNetLayerWeights> layers_;
    AlignedBuffer<float> final_norm_;
    ShortlistLMHead lm_head_;

    std::vector<Hadamard3BitKVCache> kv_caches_;
    std::unique_ptr<BitNetLayerScratch> scratch_;
    std::unique_ptr<ThreadPool> pool_;

    AlignedBuffer<float> hidden_a_;
    AlignedBuffer<float> hidden_b_;
    AlignedBuffer<float> batch_hidden_a_;
    AlignedBuffer<float> batch_hidden_b_;
    AlignedBuffer<float> norm_final_buf_;
    AlignedBuffer<float> exact_logits_buf_;
    std::vector<uint8_t> repeat_mask_;
};

} // namespace nibblx
