#include "nibblx/model.hpp"
#include "nibblx/math_ops.hpp"
#include "nibblx/nblx_format.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <stdexcept>

#if defined(__linux__) || defined(__APPLE__)
#include <sys/resource.h>
#elif defined(_WIN32)
#include <windows.h>
#include <psapi.h>
#endif

namespace nibblx {

namespace {

int32_t parse_layer_index(const std::string& name) {
    const std::string prefix = "model.layers.";
    if (name.rfind(prefix, 0) != 0) return -1;
    size_t pos = prefix.size();
    size_t dot = name.find('.', pos);
    if (dot == std::string::npos) return -1;
    return std::stoi(name.substr(pos, dot - pos));
}

AlignedBuffer<float> extract_fp32(const PackedMatrix& m, int32_t expected_len) {
    if (m.mode != PackMode::FP32_RAW) {
        throw std::runtime_error("Expected FP32_RAW tensor for " + m.name);
    }
    size_t count = m.data.size() / sizeof(float);
    if (static_cast<int32_t>(count) < expected_len) {
        throw std::runtime_error("FP32 tensor too small for " + m.name);
    }
    AlignedBuffer<float> buf(static_cast<size_t>(expected_len));
    std::memcpy(buf.data(), m.data.data(), static_cast<size_t>(expected_len) * sizeof(float));
    return buf;
}

AlignedBuffer<float> make_ones(int32_t len) {
    AlignedBuffer<float> buf(static_cast<size_t>(len));
    for (int32_t i = 0; i < len; ++i) buf[i] = 1.0f;
    return buf;
}

// Tier A: Zero-extra-model N-gram Prompt/History Lookup Drafter (runs in < 5 microseconds!)
std::vector<int32_t> draft_ngram_tokens(const std::vector<int32_t>& history, int32_t max_k) {
    std::vector<int32_t> drafts;
    if (max_k <= 0 || history.size() < 4) return drafts;
    const size_t n = history.size();

    // v2.2 High-confidence N-gram lookup: require >= 3 consecutive token match to prevent wasted misses
    for (size_t ng = 4; ng >= 3; --ng) {
        if (n <= ng + 1) continue;
        // Search backwards for most recent matching n-gram
        for (size_t i = n - ng - 1; i > 0; --i) {
            bool match = true;
            for (size_t j = 0; j < ng; ++j) {
                if (history[i - 1 + j] != history[n - ng + j]) {
                    match = false;
                    break;
                }
            }
            if (match) {
                size_t start = i - 1 + ng;
                for (int32_t k = 0; k < max_k && start + static_cast<size_t>(k) < n; ++k) {
                    drafts.push_back(history[start + static_cast<size_t>(k)]);
                }
                if (!drafts.empty()) return drafts;
            }
        }
    }
    return drafts;
}

} // namespace

double BitNetModel::current_peak_rss_mb() noexcept {
#if defined(__linux__)
    struct rusage ru{};
    if (getrusage(RUSAGE_SELF, &ru) == 0) {
        return static_cast<double>(ru.ru_maxrss) / 1024.0;
    }
#elif defined(__APPLE__)
    struct rusage ru{};
    if (getrusage(RUSAGE_SELF, &ru) == 0) {
        return static_cast<double>(ru.ru_maxrss) / (1024.0 * 1024.0);
    }
#elif defined(_WIN32)
    PROCESS_MEMORY_COUNTERS pmc{};
    if (GetProcessMemoryInfo(GetCurrentProcess(), &pmc, sizeof(pmc))) {
        return static_cast<double>(pmc.PeakWorkingSetSize) / (1024.0 * 1024.0);
    }
#endif
    return 0.0;
}

void BitNetModel::load_nblx(const std::string& path, int32_t max_seq_len, int32_t num_threads) {
    auto cpu = detect_cpu_features();
    isa_ = cpu.best_isa;
    if (num_threads > 0) {
        num_threads_ = num_threads;
    } else if (cpu.num_cores >= 8) {
        // Auto-select physical cores (avoid SMT contention on 8/16/32-thread Ryzens/Intels)
        num_threads_ = std::clamp(cpu.num_cores / 2, 4, 12);
    } else {
        num_threads_ = std::max(1, cpu.num_cores);
    }
    pool_ = std::make_unique<ThreadPool>(num_threads_);

    std::vector<PackedMatrix> tensors = load_nblx_file(path);
    if (tensors.empty()) {
        throw std::runtime_error("BitNetModel: .nblx file contains no tensors: " + path);
    }

    int32_t max_layer = -1;
    int32_t hidden_size = 0;
    int32_t intermediate_size = 0;
    int32_t kv_dim = 0;
    int32_t vocab_size = 0;

    for (const auto& t : tensors) {
        int32_t lidx = parse_layer_index(t.name);
        if (lidx > max_layer) max_layer = lidx;
        if (t.name.find("self_attn.q_proj") != std::string::npos) {
            hidden_size = t.rows;
        } else if (t.name.find("self_attn.k_proj") != std::string::npos) {
            kv_dim = t.rows;
        } else if (t.name.find("mlp.gate_proj") != std::string::npos) {
            intermediate_size = t.rows;
        } else if (t.name == "model.embed_tokens.weight" || t.name == "lm_head.weight") {
            vocab_size = t.rows;
            if (hidden_size == 0) hidden_size = t.cols;
        }
    }

    if (max_layer < 0 || hidden_size <= 0 || intermediate_size <= 0 || kv_dim <= 0) {
        throw std::runtime_error("BitNetModel: missing required BitNet layer tensors in " + path);
    }

    cfg_.num_layers        = max_layer + 1;
    cfg_.hidden_size       = hidden_size;
    cfg_.intermediate_size = intermediate_size;
    cfg_.max_seq_len       = max_seq_len;
    cfg_.head_dim          = (hidden_size >= 2560) ? 128 : 64;
    if (hidden_size % cfg_.head_dim != 0) cfg_.head_dim = 64;
    cfg_.num_heads         = hidden_size / cfg_.head_dim;
    cfg_.num_kv_heads      = std::max(1, kv_dim / cfg_.head_dim);
    cfg_.vocab_size        = (vocab_size > 0) ? vocab_size : 256;

    layers_.clear();
    layers_.resize(static_cast<size_t>(cfg_.num_layers));
    for (int32_t l = 0; l < cfg_.num_layers; ++l) {
        layers_[l].cfg = cfg_;
        layers_[l].input_layernorm          = make_ones(cfg_.hidden_size);
        layers_[l].attn_sub_norm            = make_ones(cfg_.hidden_size);
        layers_[l].post_attention_layernorm = make_ones(cfg_.hidden_size);
        layers_[l].ffn_sub_norm             = make_ones(cfg_.intermediate_size);
    }
    final_norm_ = make_ones(cfg_.hidden_size);

    bool has_embed = false;
    for (auto& t : tensors) {
        if (t.name == "model.norm.weight") {
            final_norm_ = extract_fp32(t, cfg_.hidden_size);
            continue;
        }
        if (t.name == "model.embed_tokens.weight" || t.name == "lm_head.weight") {
            if (t.mode == PackMode::Q4_0_EMBED) {
                lm_head_.init_from_q4_raw(t.data.data(), t.rows, t.cols);
                has_embed = true;
            } else if (t.mode == PackMode::FP32_RAW) {
                lm_head_.init_from_fp32(reinterpret_cast<const float*>(t.data.data()), t.rows, t.cols);
                has_embed = true;
            }
            continue;
        }

        int32_t lidx = parse_layer_index(t.name);
        if (lidx < 0 || lidx >= cfg_.num_layers) continue;
        auto& lw = layers_[lidx];

        if (t.name.find("self_attn.q_proj") != std::string::npos) {
            lw.q_proj = std::move(t);
        } else if (t.name.find("self_attn.k_proj") != std::string::npos) {
            lw.k_proj = std::move(t);
        } else if (t.name.find("self_attn.v_proj") != std::string::npos) {
            lw.v_proj = std::move(t);
        } else if (t.name.find("self_attn.o_proj") != std::string::npos) {
            lw.o_proj = std::move(t);
        } else if (t.name.find("mlp.gate_proj") != std::string::npos) {
            lw.gate_proj = std::move(t);
        } else if (t.name.find("mlp.up_proj") != std::string::npos) {
            lw.up_proj = std::move(t);
        } else if (t.name.find("mlp.down_proj") != std::string::npos) {
            lw.down_proj = std::move(t);
        } else if (t.name.find("input_layernorm") != std::string::npos) {
            lw.input_layernorm = extract_fp32(t, cfg_.hidden_size);
        } else if (t.name.find("attn_sub_norm") != std::string::npos ||
                   t.name.find("self_attn.inner_attn_ln") != std::string::npos) {
            lw.attn_sub_norm = extract_fp32(t, cfg_.hidden_size);
        } else if (t.name.find("post_attention_layernorm") != std::string::npos) {
            lw.post_attention_layernorm = extract_fp32(t, cfg_.hidden_size);
        } else if (t.name.find("ffn_sub_norm") != std::string::npos ||
                   t.name.find("mlp.ffn_layernorm") != std::string::npos) {
            lw.ffn_sub_norm = extract_fp32(t, cfg_.intermediate_size);
        }
    }

    if (!has_embed) {
        lm_head_.init_synthetic(cfg_.vocab_size, cfg_.hidden_size, 1337u);
    }

    kv_caches_.clear();
    kv_caches_.reserve(static_cast<size_t>(cfg_.num_layers));
    for (int32_t l = 0; l < cfg_.num_layers; ++l) {
        kv_caches_.emplace_back(cfg_.num_kv_heads, cfg_.head_dim, cfg_.max_seq_len);
    }

    scratch_ = std::make_unique<BitNetLayerScratch>(cfg_);
    hidden_a_.resize(static_cast<size_t>(cfg_.hidden_size));
    hidden_b_.resize(static_cast<size_t>(cfg_.hidden_size));
    batch_hidden_a_.resize(static_cast<size_t>(BitNetLayerScratch::MAX_BATCH) * cfg_.hidden_size);
    batch_hidden_b_.resize(static_cast<size_t>(BitNetLayerScratch::MAX_BATCH) * cfg_.hidden_size);
    norm_final_buf_.resize(static_cast<size_t>(cfg_.hidden_size));
    exact_logits_buf_.resize(static_cast<size_t>(cfg_.vocab_size));
    repeat_mask_.assign(static_cast<size_t>(cfg_.vocab_size), 0);
}

void BitNetModel::reset_kv_cache() {
    for (auto& kv : kv_caches_) kv.reset();
}

void BitNetModel::truncate_kv_cache(int32_t new_len) {
    for (auto& kv : kv_caches_) kv.truncate(new_len);
}

int32_t BitNetModel::eval_lm_head(const float* hidden_final, bool use_shortlist, int32_t shortlist_k,
                                  float repeat_penalty, float temperature, float top_p, uint64_t* rng_state) {
    rms_norm(hidden_final, final_norm_.data(), norm_final_buf_.data(),
             cfg_.hidden_size, cfg_.rms_norm_eps);

    const uint8_t* rmask = (repeat_penalty > 1.0f && !repeat_mask_.empty()) ? repeat_mask_.data() : nullptr;

    if (use_shortlist && cfg_.vocab_size > shortlist_k) {
        auto res = lm_head_.forward_shortlist(norm_final_buf_.data(), shortlist_k, isa_, pool_.get(),
                                              rmask, repeat_penalty, temperature, top_p, rng_state);
        return res.best_token;
    }

    lm_head_.forward_exact_q4(norm_final_buf_.data(), exact_logits_buf_.data(), isa_, pool_.get());
    int32_t best_id = 0;
    float best_val = -1e30f;
    for (int32_t v = 0; v < cfg_.vocab_size; ++v) {
        float val = exact_logits_buf_[v];
        if (rmask && rmask[v] && v != 128001 && v != 128009) {
            val = (val > 0.0f) ? (val / repeat_penalty) : (val * repeat_penalty);
        }
        if (val > best_val) {
            best_val = val;
            best_id = v;
        }
    }
    return best_id;
}

int32_t BitNetModel::forward_step(int32_t token_id, int32_t pos,
                                  bool compute_logits,
                                  bool use_shortlist,
                                  int32_t shortlist_k,
                                  float repeat_penalty,
                                  float temperature,
                                  float top_p,
                                  uint64_t* rng_state) {
    if (token_id < 0 || token_id >= cfg_.vocab_size) token_id = 0;
    lm_head_.dequant_row(token_id, hidden_a_.data());

    float* cur_in  = hidden_a_.data();
    float* cur_out = hidden_b_.data();

    for (int32_t l = 0; l < cfg_.num_layers; ++l) {
        bitnet_layer_forward(layers_[l], kv_caches_[l], *scratch_,
                             cur_in, cur_out, pos, isa_, pool_.get());
        std::swap(cur_in, cur_out);
    }

    if (!compute_logits) return -1;
    return eval_lm_head(cur_in, use_shortlist, shortlist_k, repeat_penalty, temperature, top_p, rng_state);
}

int32_t BitNetModel::forward_draft_step(int32_t token_id, int32_t pos,
                                        int32_t draft_layers,
                                        bool use_shortlist,
                                        int32_t shortlist_k) {
    if (token_id < 0 || token_id >= cfg_.vocab_size) token_id = 0;
    const int32_t L = std::clamp(draft_layers, 1, cfg_.num_layers);
    lm_head_.dequant_row(token_id, hidden_a_.data());

    float* cur_in  = hidden_a_.data();
    float* cur_out = hidden_b_.data();

    for (int32_t l = 0; l < L; ++l) {
        bitnet_layer_forward(layers_[l], kv_caches_[l], *scratch_,
                             cur_in, cur_out, pos, isa_, pool_.get());
        std::swap(cur_in, cur_out);
    }

    return eval_lm_head(cur_in, use_shortlist, shortlist_k);
}

void BitNetModel::forward_batch(const int32_t* token_ids, int32_t count, int32_t start_pos,
                                int32_t* out_next_tokens,
                                bool compute_all_logits,
                                bool use_shortlist,
                                int32_t shortlist_k) {
    if (count <= 0) return;
    if (count == 1) {
        out_next_tokens[0] = forward_step(token_ids[0], start_pos, true, use_shortlist, shortlist_k);
        return;
    }

    const int32_t D = cfg_.hidden_size;
    int32_t done = 0;
    while (done < count) {
        const int32_t B = std::min(BitNetLayerScratch::MAX_BATCH, count - done);
        float* ptrs_a[BitNetLayerScratch::MAX_BATCH];
        float* ptrs_b[BitNetLayerScratch::MAX_BATCH];
        for (int32_t b = 0; b < B; ++b) {
            ptrs_a[b] = batch_hidden_a_.data() + static_cast<size_t>(b) * D;
            ptrs_b[b] = batch_hidden_b_.data() + static_cast<size_t>(b) * D;
            int32_t tid = token_ids[done + b];
            if (tid < 0 || tid >= cfg_.vocab_size) tid = 0;
            lm_head_.dequant_row(tid, ptrs_a[b]);
        }

        float** cur_in  = ptrs_a;
        float** cur_out = ptrs_b;
        for (int32_t l = 0; l < cfg_.num_layers; ++l) {
            bitnet_layer_forward_batch(layers_[l], kv_caches_[l], *scratch_,
                                       cur_in, cur_out, B, start_pos + done, isa_, pool_.get());
            std::swap(cur_in, cur_out);
        }

        if (compute_all_logits) {
            for (int32_t b = 0; b < B; ++b) {
                out_next_tokens[done + b] = eval_lm_head(cur_in[b], use_shortlist, shortlist_k);
            }
        } else if (done + B == count) {
            out_next_tokens[count - 1] = eval_lm_head(cur_in[B - 1], use_shortlist, shortlist_k);
        }
        done += B;
    }
}

GenerateStats BitNetModel::generate(const std::vector<int32_t>& prompt_ids,
                                    int32_t max_new_tokens,
                                    bool use_shortlist,
                                    int32_t shortlist_k,
                                    const std::function<bool(int32_t)>& on_token,
                                    int32_t speculate_k,
                                    SpeculateMode spec_mode,
                                    float repeat_penalty,
                                    float temperature,
                                    float top_p,
                                    uint32_t seed) {
    uint64_t rng_state = static_cast<uint64_t>(seed) ^ 0x9E3779B97F4A7C15ull;
    if (rng_state == 0) rng_state = 1;
    GenerateStats st{};
    if (prompt_ids.empty()) return st;

    reset_kv_cache();
    if (!repeat_mask_.empty()) std::fill(repeat_mask_.begin(), repeat_mask_.end(), uint8_t{0});
    std::vector<int32_t> recent_gen;
    constexpr size_t REPEAT_WINDOW = 64;
    const int32_t p_len = std::min(static_cast<int32_t>(prompt_ids.size()), cfg_.max_seq_len);
    st.prompt_tokens = p_len;

    std::vector<int32_t> history(prompt_ids.begin(), prompt_ids.begin() + p_len);
    std::vector<int32_t> prefill_out(static_cast<size_t>(p_len), -1);

    // 1. 100% Micro-Batched Vec-LUT + Mode 2 Prefill (up to 8x DRAM reuse across all 7 projections!)
    auto t0 = std::chrono::steady_clock::now();
    forward_batch(prompt_ids.data(), p_len, 0, prefill_out.data(), false, use_shortlist, shortlist_k);
    auto t1 = std::chrono::steady_clock::now();
    st.prefill_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

    int32_t pos = p_len;
    int32_t next_tok = prefill_out[static_cast<size_t>(p_len - 1)];

    // 2. Autoregressive Decode with v2.1 2-Tier Hybrid Universal Speculative Decoding (100% Lossless!)
    auto d0 = std::chrono::steady_clock::now();
    int32_t generated = 0;
    const int32_t max_spec = (spec_mode == SpeculateMode::OFF)
        ? 0
        : std::clamp(speculate_k, 0, BitNetLayerScratch::MAX_BATCH - 1);

    const int32_t draft_layers = std::max(1, cfg_.num_layers / 4);
    int32_t ee_cooldown = 0;
    int32_t ee_attempts = 0;
    int32_t ee_accepted = 0;

    while (generated < max_new_tokens && pos < cfg_.max_seq_len) {
        // Emit `next_tok`
        generated++;
        st.generated_tokens = generated;
        history.push_back(next_tok);
        if (repeat_penalty > 1.0f && next_tok >= 0 && next_tok < cfg_.vocab_size) {
            repeat_mask_[static_cast<size_t>(next_tok)] = 1;
            recent_gen.push_back(next_tok);
            if (recent_gen.size() > REPEAT_WINDOW) {
                int32_t old_tok = recent_gen[recent_gen.size() - REPEAT_WINDOW - 1];
                bool still_in = false;
                for (size_t i = recent_gen.size() - REPEAT_WINDOW; i < recent_gen.size(); ++i) {
                    if (recent_gen[i] == old_tok) { still_in = true; break; }
                }
                if (!still_in && old_tok >= 0 && old_tok < cfg_.vocab_size) {
                    repeat_mask_[static_cast<size_t>(old_tok)] = 0;
                }
            }
        }
        if (on_token && !on_token(next_tok)) break;
        if (generated >= max_new_tokens || pos >= cfg_.max_seq_len) break;

        if (max_spec > 0 && repeat_penalty <= 1.0f && temperature <= 0.0f && pos + 2 < cfg_.max_seq_len) {
            int32_t rem = std::min(max_spec, std::min(max_new_tokens - generated, cfg_.max_seq_len - pos - 1));
            std::vector<int32_t> drafts;
            bool used_early_exit = false;

            // Tier A: Instant N-gram lookup (< 5 microseconds)
            if (spec_mode == SpeculateMode::NGRAM || spec_mode == SpeculateMode::HYBRID) {
                drafts = draft_ngram_tokens(history, rem);
            }

            // Tier B: Adaptive Early-Exit Self-Speculation (works on cold/creative prompts with zero extra model!)
            if (drafts.empty() &&
                (spec_mode == SpeculateMode::EARLY_EXIT ||
                 (spec_mode == SpeculateMode::HYBRID && ee_cooldown == 0)) &&
                cfg_.num_layers >= 2) {
                const int32_t ee_k = std::min(rem, 3);
                if (ee_k > 0 && pos + ee_k < cfg_.max_seq_len) {
                    used_early_exit = true;
                    int32_t cur_tok = next_tok;
                    for (int32_t k = 0; k < ee_k; ++k) {
                        cur_tok = forward_draft_step(cur_tok, pos + k, draft_layers, use_shortlist, shortlist_k);
                        drafts.push_back(cur_tok);
                    }
                    // Cleanly roll back early-exit KV entries before full-model batched verification!
                    for (int32_t l = 0; l < draft_layers; ++l) {
                        kv_caches_[l].truncate(pos);
                    }
                }
            } else if (ee_cooldown > 0) {
                --ee_cooldown;
            }

            if (!drafts.empty()) {
                const int32_t K = static_cast<int32_t>(drafts.size());
                st.spec_drafted += K;

                int32_t batch_in[BitNetLayerScratch::MAX_BATCH];
                int32_t batch_out[BitNetLayerScratch::MAX_BATCH];
                batch_in[0] = next_tok;
                for (int32_t k = 0; k < K; ++k) batch_in[1 + k] = drafts[static_cast<size_t>(k)];

                // Verify [next_tok, draft_0, ..., draft_{K-1}] in 1 single DRAM pass!
                forward_batch(batch_in, 1 + K, pos, batch_out, true, use_shortlist, shortlist_k);

                int32_t accepted = 0;
                bool stopped = false;
                for (int32_t k = 0; k < K; ++k) {
                    int32_t target_tok = batch_out[k];
                    if (target_tok == drafts[static_cast<size_t>(k)]) {
                        accepted++;
                        st.spec_accepted++;
                        if (used_early_exit) st.spec_ee_hits++;
                        else                 st.spec_ngram_hits++;
                        generated++;
                        st.generated_tokens = generated;
                        history.push_back(target_tok);
                        if (on_token && !on_token(target_tok)) {
                            stopped = true;
                            break;
                        }
                        if (generated >= max_new_tokens) {
                            stopped = true;
                            break;
                        }
                    } else {
                        // First mismatch: target_tok is the exact corrected token!
                        if (used_early_exit && spec_mode == SpeculateMode::HYBRID) {
                            ee_attempts += K;
                            ee_accepted += accepted;
                            if (accepted == 0) {
                                ee_cooldown = (ee_attempts >= 12 && ee_accepted * 4 < ee_attempts) ? 12 : 4;
                            } else {
                                ee_cooldown = 0;
                            }
                        }
                        next_tok = target_tok;
                        pos += (1 + accepted);
                        truncate_kv_cache(pos);
                        goto next_iter;
                    }
                }
                if (used_early_exit && spec_mode == SpeculateMode::HYBRID) {
                    ee_attempts += K;
                    ee_accepted += accepted;
                    ee_cooldown = 0;
                }
                if (stopped) break;

                // All K drafts accepted! Bonus token is batch_out[K]!
                next_tok = batch_out[K];
                pos += (1 + K);
                continue;
            }
        }

        // Standard single-token decode step
        next_tok = forward_step(next_tok, pos++, true, use_shortlist, shortlist_k, repeat_penalty, temperature, top_p, &rng_state);
    next_iter:;
    }

    auto d1 = std::chrono::steady_clock::now();
    st.decode_ms = std::chrono::duration<double, std::milli>(d1 - d0).count();
    st.peak_rss_mb = current_peak_rss_mb();
    return st;
}


AccuracyReport BitNetModel::verify_shortlist_accuracy(const std::vector<int32_t>& prompt_ids,
                                                      int32_t steps,
                                                      int32_t shortlist_k) {
    AccuracyReport rep{};
    if (prompt_ids.empty() || steps <= 0) return rep;

    reset_kv_cache();
    const int32_t p_len = std::min(static_cast<int32_t>(prompt_ids.size()), cfg_.max_seq_len);
    std::vector<int32_t> prefill_out(static_cast<size_t>(p_len), -1);
    forward_batch(prompt_ids.data(), p_len, 0, prefill_out.data(), false, false, shortlist_k);

    int32_t pos = p_len;
    int32_t tok = prefill_out[static_cast<size_t>(p_len - 1)];
    double sum_diff = 0.0;

    for (int32_t s = 0; s < steps && pos < cfg_.max_seq_len; ++s) {
        if (tok < 0 || tok >= cfg_.vocab_size) tok = 0;
        lm_head_.dequant_row(tok, hidden_a_.data());
        float* cur_in  = hidden_a_.data();
        float* cur_out = hidden_b_.data();
        for (int32_t l = 0; l < cfg_.num_layers; ++l) {
            bitnet_layer_forward(layers_[l], kv_caches_[l], *scratch_,
                                 cur_in, cur_out, pos, isa_, pool_.get());
            std::swap(cur_in, cur_out);
        }
        ++pos;

        rms_norm(cur_in, final_norm_.data(), norm_final_buf_.data(), cfg_.hidden_size, cfg_.rms_norm_eps);

        // Exact Q4_0 ground truth
        lm_head_.forward_exact_q4(norm_final_buf_.data(), exact_logits_buf_.data(), isa_, pool_.get());
        int32_t exact_id = 0;
        float exact_val = exact_logits_buf_[0];
        for (int32_t v = 1; v < cfg_.vocab_size; ++v) {
            if (exact_logits_buf_[v] > exact_val) {
                exact_val = exact_logits_buf_[v];
                exact_id = v;
            }
        }

        // 2-Stage Shortlist prediction
        auto sl = lm_head_.forward_shortlist(norm_final_buf_.data(), shortlist_k, isa_, pool_.get());
        double diff = std::fabs(static_cast<double>(exact_val) - static_cast<double>(sl.best_logit));
        sum_diff += diff;
        if (diff > rep.max_logit_diff) rep.max_logit_diff = diff;
        if (sl.best_token == exact_id) rep.top1_matches++;
        rep.steps++;

        tok = exact_id;
    }
    if (rep.steps > 0) rep.avg_logit_diff = sum_diff / static_cast<double>(rep.steps);
    return rep;
}

} // namespace nibblx
