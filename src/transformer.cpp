#include "nibblx/transformer.hpp"
#include "nibblx/kernels.hpp"
#include "nibblx/math_ops.hpp"
#include <algorithm>
#include <cmath>
#include <cstring>

namespace nibblx {

namespace {

// Deterministic, cache-friendly GQA Attention:
// - Parallelizes across `H_kv` groups when pool is active.
// - Calls kv_cache.get_kv() ONCE per (t, kv_h) per pass instead of once per query head (4x less KV dequant!).
// - Preserves exact deterministic FP32 reduction order (0-ULP delta between 1T Scalar and 4T SIMD!).
void run_gqa_attention(const BitNetConfig& cfg,
                       const Hadamard3BitKVCache& kv_cache,
                       const float* q_buf,
                       float* attn_out,
                       float* scores_all,
                       float* tmp_k_all,
                       float* tmp_v_all,
                       int32_t seq_len,
                       ThreadPool* pool) {
    const int32_t D = cfg.hidden_size;
    const int32_t H = cfg.num_heads;
    const int32_t H_kv = cfg.num_kv_heads;
    const int32_t HD = cfg.head_dim;
    const int32_t kv_groups = H / H_kv;
    const float inv_sqrt_hd = 1.0f / std::sqrt(static_cast<float>(HD));

    std::memset(attn_out, 0, static_cast<size_t>(D) * sizeof(float));

    auto kv_worker = [&](int tid, int nt) {
        int32_t kvh0 = (H_kv * tid) / nt;
        int32_t kvh1 = (H_kv * (tid + 1)) / nt;
        for (int32_t kv_h = kvh0; kv_h < kvh1; ++kv_h) {
            float* tk = tmp_k_all + static_cast<size_t>(kv_h) * HD;
            float* tv = tmp_v_all + static_cast<size_t>(kv_h) * HD;
            const int32_t h_base = kv_h * kv_groups;

            // Pass 1: Fetch each K ONCE and score all `kv_groups` query heads sharing `kv_h`
            for (int32_t t = 0; t < seq_len; ++t) {
                kv_cache.get_kv(t, kv_h, tk, tv);
                for (int32_t g = 0; g < kv_groups; ++g) {
                    const int32_t h = h_base + g;
                    const float* q_h = q_buf + static_cast<size_t>(h) * HD;
                    float dot = 0.0f;
                    for (int32_t d = 0; d < HD; ++d) {
                        dot += q_h[d] * tk[d];
                    }
                    scores_all[static_cast<size_t>(h) * cfg.max_seq_len + t] = dot * inv_sqrt_hd;
                }
            }

            // Softmax for each query head in this KV group
            for (int32_t g = 0; g < kv_groups; ++g) {
                const int32_t h = h_base + g;
                softmax_inplace(scores_all + static_cast<size_t>(h) * cfg.max_seq_len, seq_len);
            }

            // Pass 2: Fetch each V ONCE and accumulate into all `kv_groups` query heads
            for (int32_t t = 0; t < seq_len; ++t) {
                kv_cache.get_kv(t, kv_h, tk, tv);
                for (int32_t g = 0; g < kv_groups; ++g) {
                    const int32_t h = h_base + g;
                    const float prob = scores_all[static_cast<size_t>(h) * cfg.max_seq_len + t];
                    float* out_h = attn_out + static_cast<size_t>(h) * HD;
                    for (int32_t d = 0; d < HD; ++d) {
                        out_h[d] += prob * tv[d];
                    }
                }
            }
        }
    };

    if (!pool || pool->size() <= 1 || seq_len < 16) {
        kv_worker(0, 1);
    } else {
        pool->parallel_for_threads(kv_worker);
    }
}

} // namespace

void bitnet_layer_forward(const BitNetLayerWeights& w,
                          Hadamard3BitKVCache& kv_cache,
                          BitNetLayerScratch& s,
                          const float* x_in,
                          float* x_out,
                          int32_t pos,
                          ISA isa,
                          ThreadPool* pool) {
    const auto& cfg = w.cfg;
    const int32_t D = cfg.hidden_size;
    const int32_t H = cfg.num_heads;
    const int32_t H_kv = cfg.num_kv_heads;
    const int32_t HD = cfg.head_dim;

    // 1. Input RMSNorm
    rms_norm(x_in, w.input_layernorm.data(), s.norm_buf.data(), D, cfg.rms_norm_eps);

    // 2. v2.0 Fused Q, K, V Projections (1 quantize + 1 LUT + 1 thread-pool barrier!)
    linear_forward_fused3(w.q_proj, s.q_buf.data(),
                          w.k_proj, s.k_buf.data(),
                          w.v_proj, s.v_buf.data(),
                          s.norm_buf.data(), isa, pool);

    // 3. RoPE on Q and K
    apply_rope(s.q_buf.data(), H, HD, pos, cfg.rope_theta);
    apply_rope(s.k_buf.data(), H_kv, HD, pos, cfg.rope_theta);

    // 4. Append K, V into Hadamard 3-Bit KV Cache
    kv_cache.append(s.k_buf.data(), s.v_buf.data());
    const int32_t seq_len = kv_cache.seq_len();

    // 5. Multithreaded Grouped-Query Attention (GQA)
    run_gqa_attention(cfg, kv_cache, s.q_buf.data(), s.attn_out.data(),
                      s.scores.data(), s.tmp_k.data(), s.tmp_v.data(),
                      seq_len, pool);

    // 6. Attention SubLN -> O_proj -> Residual Add
    rms_norm(s.attn_out.data(), w.attn_sub_norm.data(), s.norm_buf.data(), D, cfg.rms_norm_eps);
    linear_forward(w.o_proj, s.norm_buf.data(), s.o_out.data(), isa, pool);

    for (int32_t i = 0; i < D; ++i) {
        x_out[i] = x_in[i] + s.o_out[i];
    }

    // 7. Post-Attention RMSNorm
    rms_norm(x_out, w.post_attention_layernorm.data(), s.norm_buf.data(), D, cfg.rms_norm_eps);

    // 8. v2.0 Fused Gate + Up Projections (1 quantize + 1 LUT + 1 thread-pool barrier!)
    linear_forward_fused2(w.gate_proj, s.gate_buf.data(),
                          w.up_proj,   s.up_buf.data(),
                          s.norm_buf.data(), isa, pool);

    relu2_mul(s.gate_buf.data(), s.up_buf.data(), s.ffn_mid.data(), cfg.intermediate_size);

    // SubLN preserves exact 0.0f -> Mode 2 down_proj skips DRAM reads on zeros!
    rms_norm(s.ffn_mid.data(), w.ffn_sub_norm.data(), s.ffn_mid.data(), cfg.intermediate_size, cfg.rms_norm_eps);
    linear_forward(w.down_proj, s.ffn_mid.data(), s.ffn_out.data(), isa, pool);

    for (int32_t i = 0; i < D; ++i) {
        x_out[i] += s.ffn_out[i];
    }
}

void bitnet_layer_forward_batch(const BitNetLayerWeights& w,
                                Hadamard3BitKVCache& kv_cache,
                                BitNetLayerScratch& s,
                                const float* const* x_in_ptrs,
                                float* const* x_out_ptrs,
                                int32_t batch_size,
                                int32_t start_pos,
                                ISA isa,
                                ThreadPool* pool) {
    if (batch_size <= 0) return;
    if (batch_size == 1) {
        bitnet_layer_forward(w, kv_cache, s, x_in_ptrs[0], x_out_ptrs[0], start_pos, isa, pool);
        return;
    }

    const auto& cfg = w.cfg;
    const int32_t D = cfg.hidden_size;
    const int32_t I = cfg.intermediate_size;
    const int32_t H = cfg.num_heads;
    const int32_t H_kv = cfg.num_kv_heads;
    const int32_t HD = cfg.head_dim;
    const int32_t kv_dim = H_kv * HD;
    const int32_t B = std::min(batch_size, BitNetLayerScratch::MAX_BATCH);

    float* norm_p[BitNetLayerScratch::MAX_BATCH];
    float* q_p[BitNetLayerScratch::MAX_BATCH];
    float* k_p[BitNetLayerScratch::MAX_BATCH];
    float* v_p[BitNetLayerScratch::MAX_BATCH];
    float* attn_p[BitNetLayerScratch::MAX_BATCH];
    float* o_p[BitNetLayerScratch::MAX_BATCH];
    float* gate_p[BitNetLayerScratch::MAX_BATCH];
    float* up_p[BitNetLayerScratch::MAX_BATCH];
    float* mid_p[BitNetLayerScratch::MAX_BATCH];
    float* ffn_p[BitNetLayerScratch::MAX_BATCH];

    for (int32_t b = 0; b < B; ++b) {
        norm_p[b] = s.batch_norm.data()    + static_cast<size_t>(b) * D;
        q_p[b]    = s.batch_q.data()       + static_cast<size_t>(b) * D;
        k_p[b]    = s.batch_k.data()       + static_cast<size_t>(b) * kv_dim;
        v_p[b]    = s.batch_v.data()       + static_cast<size_t>(b) * kv_dim;
        attn_p[b] = s.batch_attn.data()    + static_cast<size_t>(b) * D;
        o_p[b]    = s.batch_o.data()       + static_cast<size_t>(b) * D;
        gate_p[b] = s.batch_gate.data()    + static_cast<size_t>(b) * I;
        up_p[b]   = s.batch_up.data()      + static_cast<size_t>(b) * I;
        mid_p[b]  = s.batch_ffn_mid.data() + static_cast<size_t>(b) * I;
        ffn_p[b]  = s.batch_ffn_out.data() + static_cast<size_t>(b) * D;
    }

    // 1. Input RMSNorm for all B tokens
    for (int32_t b = 0; b < B; ++b) {
        rms_norm(x_in_ptrs[b], w.input_layernorm.data(), norm_p[b], D, cfg.rms_norm_eps);
    }

    // 2. Micro-batched Q, K, V projections (weights loaded ONCE from DRAM for all B tokens!)
    linear_forward_batch(w.q_proj, norm_p, q_p, B, isa, pool);
    linear_forward_batch(w.k_proj, norm_p, k_p, B, isa, pool);
    linear_forward_batch(w.v_proj, norm_p, v_p, B, isa, pool);

    // 3. Causal RoPE + KV Cache Append + GQA Attention sequentially across batch tokens
    for (int32_t b = 0; b < B; ++b) {
        apply_rope(q_p[b], H, HD, start_pos + b, cfg.rope_theta);
        apply_rope(k_p[b], H_kv, HD, start_pos + b, cfg.rope_theta);
        kv_cache.append(k_p[b], v_p[b]);
        run_gqa_attention(cfg, kv_cache, q_p[b], attn_p[b],
                          s.scores.data(), s.tmp_k.data(), s.tmp_v.data(),
                          kv_cache.seq_len(), pool);
        rms_norm(attn_p[b], w.attn_sub_norm.data(), norm_p[b], D, cfg.rms_norm_eps);
    }

    // 4. Micro-batched O_proj -> Residual -> Post-Attention RMSNorm
    linear_forward_batch(w.o_proj, norm_p, o_p, B, isa, pool);
    for (int32_t b = 0; b < B; ++b) {
        for (int32_t i = 0; i < D; ++i) x_out_ptrs[b][i] = x_in_ptrs[b][i] + o_p[b][i];
        rms_norm(x_out_ptrs[b], w.post_attention_layernorm.data(), norm_p[b], D, cfg.rms_norm_eps);
    }

    // 5. v2.1 100% Micro-Batched FFN: Gate + Up + Mode 2 Down_proj all share 1 DRAM pass across B tokens!
    linear_forward_batch(w.gate_proj, norm_p, gate_p, B, isa, pool);
    linear_forward_batch(w.up_proj,   norm_p, up_p,   B, isa, pool);
    for (int32_t b = 0; b < B; ++b) {
        relu2_mul(gate_p[b], up_p[b], mid_p[b], I);
        rms_norm(mid_p[b], w.ffn_sub_norm.data(), mid_p[b], I, cfg.rms_norm_eps);
    }
    linear_forward_batch(w.down_proj, mid_p, ffn_p, B, isa, pool);
    for (int32_t b = 0; b < B; ++b) {
        for (int32_t i = 0; i < D; ++i) x_out_ptrs[b][i] += ffn_p[b][i];
    }
}

} // namespace nibblx
