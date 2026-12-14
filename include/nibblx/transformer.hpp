#pragma once

#include "nibblx/types.hpp"
#include "nibblx/nblx_format.hpp"
#include "nibblx/kv_cache.hpp"
#include "nibblx/thread_pool.hpp"
#include <vector>

namespace nibblx {

struct BitNetLayerWeights {
    BitNetConfig cfg;

    AlignedBuffer<float> input_layernorm;
    AlignedBuffer<float> attn_sub_norm;
    AlignedBuffer<float> post_attention_layernorm;
    AlignedBuffer<float> ffn_sub_norm;

    PackedMatrix q_proj;
    PackedMatrix k_proj;
    PackedMatrix v_proj;
    PackedMatrix o_proj;
    PackedMatrix gate_proj;
    PackedMatrix up_proj;
    PackedMatrix down_proj;
};

struct BitNetLayerScratch {
    static constexpr int32_t MAX_BATCH = 8;

    AlignedBuffer<float> norm_buf;
    AlignedBuffer<float> q_buf;
    AlignedBuffer<float> k_buf;
    AlignedBuffer<float> v_buf;
    AlignedBuffer<float> attn_out;
    AlignedBuffer<float> o_out;
    AlignedBuffer<float> gate_buf;
    AlignedBuffer<float> up_buf;
    AlignedBuffer<float> ffn_mid;
    AlignedBuffer<float> ffn_out;
    AlignedBuffer<float> scores;
    AlignedBuffer<float> tmp_k;
    AlignedBuffer<float> tmp_v;

    // Multi-head / batch scratch (zero heap allocations during decode & prefill!)
    AlignedBuffer<float> batch_norm;
    AlignedBuffer<float> batch_q;
    AlignedBuffer<float> batch_k;
    AlignedBuffer<float> batch_v;
    AlignedBuffer<float> batch_attn;
    AlignedBuffer<float> batch_o;
    AlignedBuffer<float> batch_gate;
    AlignedBuffer<float> batch_up;
    AlignedBuffer<float> batch_ffn_mid;
    AlignedBuffer<float> batch_ffn_out;

    explicit BitNetLayerScratch(const BitNetConfig& cfg)
        : norm_buf(cfg.hidden_size),
          q_buf(cfg.hidden_size),
          k_buf(cfg.num_kv_heads * cfg.head_dim),
          v_buf(cfg.num_kv_heads * cfg.head_dim),
          attn_out(cfg.hidden_size),
          o_out(cfg.hidden_size),
          gate_buf(cfg.intermediate_size),
          up_buf(cfg.intermediate_size),
          ffn_mid(cfg.intermediate_size),
          ffn_out(cfg.hidden_size),
          scores(static_cast<size_t>(cfg.num_heads) * cfg.max_seq_len),
          tmp_k(static_cast<size_t>(cfg.num_kv_heads) * cfg.head_dim),
          tmp_v(static_cast<size_t>(cfg.num_kv_heads) * cfg.head_dim),
          batch_norm(static_cast<size_t>(MAX_BATCH) * cfg.hidden_size),
          batch_q(static_cast<size_t>(MAX_BATCH) * cfg.hidden_size),
          batch_k(static_cast<size_t>(MAX_BATCH) * cfg.num_kv_heads * cfg.head_dim),
          batch_v(static_cast<size_t>(MAX_BATCH) * cfg.num_kv_heads * cfg.head_dim),
          batch_attn(static_cast<size_t>(MAX_BATCH) * cfg.hidden_size),
          batch_o(static_cast<size_t>(MAX_BATCH) * cfg.hidden_size),
          batch_gate(static_cast<size_t>(MAX_BATCH) * cfg.intermediate_size),
          batch_up(static_cast<size_t>(MAX_BATCH) * cfg.intermediate_size),
          batch_ffn_mid(static_cast<size_t>(MAX_BATCH) * cfg.intermediate_size),
          batch_ffn_out(static_cast<size_t>(MAX_BATCH) * cfg.hidden_size) {}
};

// Single-token decode forward (Fused QKV + Fused Gate/Up + Multithreaded GQA)
void bitnet_layer_forward(const BitNetLayerWeights& w,
                          Hadamard3BitKVCache& kv_cache,
                          BitNetLayerScratch& scratch,
                          const float* x_in,
                          float* x_out,
                          int32_t pos,
                          ISA isa,
                          ThreadPool* pool = nullptr);

// v2.0 Micro-Batched Layer Forward (B <= 8 tokens) for Vec-LUT prefill & speculative verify
void bitnet_layer_forward_batch(const BitNetLayerWeights& w,
                                Hadamard3BitKVCache& kv_cache,
                                BitNetLayerScratch& scratch,
                                const float* const* x_in_ptrs,
                                float* const* x_out_ptrs,
                                int32_t batch_size,
                                int32_t start_pos,
                                ISA isa,
                                ThreadPool* pool = nullptr);

} // namespace nibblx
