#pragma once

#include "nibblx/types.hpp"
#include <cstdint>
#include <vector>

namespace nibblx {

// v2.1 Dynamic Paged Hadamard 3-Bit KV Cache with Hybrid Sink + Recent FP32 Window.
// - Allocates quantized 3-bit storage lazily in 256-token chunks (cuts short-chat RAM dramatically).
// - Zero heap allocations in append() / quantize_head_3bit().
// - Wrap-safe truncate() for 100% lossless speculative decoding rollback.
class Hadamard3BitKVCache {
public:
    Hadamard3BitKVCache(int32_t num_kv_heads, int32_t head_dim, int32_t max_seq_len,
                        int32_t sink_tokens = 4, int32_t recent_window = 64);

    void reset() noexcept;
    void truncate(int32_t new_len) noexcept;
    int32_t seq_len() const noexcept { return seq_len_; }
    int32_t capacity() const noexcept { return capacity_; }

    void append(const float* k_in, const float* v_in);
    void get_kv(int32_t pos, int32_t kv_head, float* out_k, float* out_v) const;
    size_t memory_bytes_for_len(int32_t len) const noexcept;

private:
    void ensure_capacity(int32_t needed_len);
    void quantize_head_3bit(const float* src, uint8_t* dst_codes, float& out_min, float& out_scale) const;
    void dequantize_head_3bit(const uint8_t* src_codes, float min_val, float scale, float* dst) const;

    int32_t num_kv_heads_;
    int32_t head_dim_;
    int32_t max_seq_len_;
    int32_t sink_tokens_;
    int32_t recent_window_;
    int32_t seq_len_ = 0;
    int32_t capacity_ = 0;
    int32_t bytes_per_3bit_head_ = 0;

    std::vector<float> k_sink_;
    std::vector<float> v_sink_;

    std::vector<float> k_recent_;
    std::vector<float> v_recent_;
    std::vector<int32_t> recent_pos_;

    std::vector<uint8_t> k_q3_codes_;
    std::vector<uint8_t> v_q3_codes_;
    std::vector<float>   k_q3_min_;
    std::vector<float>   k_q3_scale_;
    std::vector<float>   v_q3_min_;
    std::vector<float>   v_q3_scale_;
};

} // namespace nibblx
