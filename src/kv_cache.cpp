#include "nibblx/kv_cache.hpp"
#include "nibblx/math_ops.hpp"
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <algorithm>

namespace nibblx {

Hadamard3BitKVCache::Hadamard3BitKVCache(int32_t num_kv_heads, int32_t head_dim,
                                         int32_t max_seq_len, int32_t sink_tokens,
                                         int32_t recent_window)
    : num_kv_heads_(num_kv_heads),
      head_dim_(head_dim),
      max_seq_len_(max_seq_len),
      sink_tokens_(sink_tokens),
      recent_window_(recent_window),
      seq_len_(0),
      capacity_(0) {
    if ((head_dim & (head_dim - 1)) != 0 || (head_dim % 8) != 0) {
        throw std::invalid_argument("Hadamard3BitKVCache requires power-of-2 head_dim >= 8");
    }
    bytes_per_3bit_head_ = (head_dim_ * 3) / 8;

    k_sink_.resize(static_cast<size_t>(sink_tokens_) * num_kv_heads_ * head_dim_, 0.0f);
    v_sink_.resize(static_cast<size_t>(sink_tokens_) * num_kv_heads_ * head_dim_, 0.0f);

    k_recent_.resize(static_cast<size_t>(recent_window_) * num_kv_heads_ * head_dim_, 0.0f);
    v_recent_.resize(static_cast<size_t>(recent_window_) * num_kv_heads_ * head_dim_, 0.0f);
    recent_pos_.assign(static_cast<size_t>(recent_window_), -1);

    // Lazy initial page: only 256 tokens upfront (grows in 256-token chunks up to max_seq_len_)
    ensure_capacity(std::min(max_seq_len_, 256));
}

void Hadamard3BitKVCache::ensure_capacity(int32_t needed_len) {
    if (needed_len <= capacity_) return;
    int32_t new_cap = ((needed_len + 255) / 256) * 256;
    if (new_cap > max_seq_len_) new_cap = max_seq_len_;
    const size_t total_heads = static_cast<size_t>(new_cap) * num_kv_heads_;
    k_q3_codes_.resize(total_heads * bytes_per_3bit_head_, 0);
    v_q3_codes_.resize(total_heads * bytes_per_3bit_head_, 0);
    k_q3_min_.resize(total_heads, 0.0f);
    k_q3_scale_.resize(total_heads, 0.0f);
    v_q3_min_.resize(total_heads, 0.0f);
    v_q3_scale_.resize(total_heads, 0.0f);
    capacity_ = new_cap;
}

void Hadamard3BitKVCache::reset() noexcept {
    seq_len_ = 0;
    std::fill(recent_pos_.begin(), recent_pos_.end(), -1);
}

void Hadamard3BitKVCache::truncate(int32_t new_len) noexcept {
    if (new_len < 0) new_len = 0;
    if (new_len < seq_len_) {
        seq_len_ = new_len;
        for (int32_t& rp : recent_pos_) {
            if (rp >= new_len) rp = -1;
        }
    }
}

void Hadamard3BitKVCache::quantize_head_3bit(const float* src, uint8_t* dst_codes,
                                             float& out_min, float& out_scale) const {
    float stack_rot[256];
    std::vector<float> heap_rot;
    float* rot = stack_rot;
    if (head_dim_ > 256) {
        heap_rot.resize(static_cast<size_t>(head_dim_));
        rot = heap_rot.data();
    }
    std::memcpy(rot, src, static_cast<size_t>(head_dim_) * sizeof(float));
    fwht_orthonormal(rot, head_dim_);

    float mn = rot[0], mx = rot[0];
    for (int32_t i = 1; i < head_dim_; ++i) {
        if (rot[i] < mn) mn = rot[i];
        if (rot[i] > mx) mx = rot[i];
    }
    out_min = mn;
    float range = mx - mn;
    out_scale = (range > 1e-12f) ? (range / 7.0f) : 0.0f;
    float inv_scale = (out_scale > 0.0f) ? (1.0f / out_scale) : 0.0f;

    for (int32_t i = 0; i < head_dim_; i += 8) {
        uint32_t packed24 = 0;
        for (int32_t j = 0; j < 8; ++j) {
            int32_t q = static_cast<int32_t>(std::nearbyint((rot[i + j] - mn) * inv_scale));
            if (q < 0) q = 0;
            if (q > 7) q = 7;
            packed24 |= (static_cast<uint32_t>(q) << (j * 3));
        }
        uint8_t* out3 = dst_codes + (i / 8) * 3;
        out3[0] = static_cast<uint8_t>(packed24 & 0xFFu);
        out3[1] = static_cast<uint8_t>((packed24 >> 8) & 0xFFu);
        out3[2] = static_cast<uint8_t>((packed24 >> 16) & 0xFFu);
    }
}

void Hadamard3BitKVCache::dequantize_head_3bit(const uint8_t* src_codes, float min_val,
                                               float scale, float* dst) const {
    for (int32_t i = 0; i < head_dim_; i += 8) {
        const uint8_t* in3 = src_codes + (i / 8) * 3;
        uint32_t packed24 = static_cast<uint32_t>(in3[0]) |
                            (static_cast<uint32_t>(in3[1]) << 8) |
                            (static_cast<uint32_t>(in3[2]) << 16);
        for (int32_t j = 0; j < 8; ++j) {
            uint32_t q = (packed24 >> (j * 3)) & 0x7u;
            dst[i + j] = min_val + static_cast<float>(q) * scale;
        }
    }
    fwht_orthonormal(dst, head_dim_);
}

void Hadamard3BitKVCache::append(const float* k_in, const float* v_in) {
    if (seq_len_ >= max_seq_len_) {
        throw std::out_of_range("Hadamard3BitKVCache capacity exceeded");
    }
    ensure_capacity(seq_len_ + 1);
    const int32_t pos = seq_len_;
    const size_t kv_stride = static_cast<size_t>(num_kv_heads_) * head_dim_;

    if (pos < sink_tokens_) {
        std::memcpy(k_sink_.data() + static_cast<size_t>(pos) * kv_stride, k_in, kv_stride * sizeof(float));
        std::memcpy(v_sink_.data() + static_cast<size_t>(pos) * kv_stride, v_in, kv_stride * sizeof(float));
    }

    if (recent_window_ > 0) {
        const int32_t slot = pos % recent_window_;
        recent_pos_[slot] = pos;
        std::memcpy(k_recent_.data() + static_cast<size_t>(slot) * kv_stride, k_in, kv_stride * sizeof(float));
        std::memcpy(v_recent_.data() + static_cast<size_t>(slot) * kv_stride, v_in, kv_stride * sizeof(float));
    }

    for (int32_t h = 0; h < num_kv_heads_; ++h) {
        const size_t idx = static_cast<size_t>(pos) * num_kv_heads_ + h;
        quantize_head_3bit(k_in + h * head_dim_,
                           k_q3_codes_.data() + idx * bytes_per_3bit_head_,
                           k_q3_min_[idx], k_q3_scale_[idx]);
        quantize_head_3bit(v_in + h * head_dim_,
                           v_q3_codes_.data() + idx * bytes_per_3bit_head_,
                           v_q3_min_[idx], v_q3_scale_[idx]);
    }
    ++seq_len_;
}

void Hadamard3BitKVCache::get_kv(int32_t pos, int32_t kv_head, float* out_k, float* out_v) const {
    const size_t kv_stride = static_cast<size_t>(num_kv_heads_) * head_dim_;
    const size_t head_off  = static_cast<size_t>(kv_head) * head_dim_;

    if (pos < sink_tokens_) {
        std::memcpy(out_k, k_sink_.data() + static_cast<size_t>(pos) * kv_stride + head_off, head_dim_ * sizeof(float));
        std::memcpy(out_v, v_sink_.data() + static_cast<size_t>(pos) * kv_stride + head_off, head_dim_ * sizeof(float));
        return;
    }

    if (recent_window_ > 0) {
        const int32_t slot = pos % recent_window_;
        if (recent_pos_[slot] == pos) {
            std::memcpy(out_k, k_recent_.data() + static_cast<size_t>(slot) * kv_stride + head_off, head_dim_ * sizeof(float));
            std::memcpy(out_v, v_recent_.data() + static_cast<size_t>(slot) * kv_stride + head_off, head_dim_ * sizeof(float));
            return;
        }
    }

    const size_t idx = static_cast<size_t>(pos) * num_kv_heads_ + kv_head;
    dequantize_head_3bit(k_q3_codes_.data() + idx * bytes_per_3bit_head_,
                         k_q3_min_[idx], k_q3_scale_[idx], out_k);
    dequantize_head_3bit(v_q3_codes_.data() + idx * bytes_per_3bit_head_,
                         v_q3_min_[idx], v_q3_scale_[idx], out_v);
}

size_t Hadamard3BitKVCache::memory_bytes_for_len(int32_t len) const noexcept {
    size_t q3_per_tok = 2u * static_cast<size_t>(num_kv_heads_) * (bytes_per_3bit_head_ + 2u * sizeof(float));
    size_t window_toks = static_cast<size_t>(std::min(len, sink_tokens_ + recent_window_));
    size_t win_bytes   = 2u * window_toks * static_cast<size_t>(num_kv_heads_) * head_dim_ * sizeof(float);
    return static_cast<size_t>(len) * q3_per_tok + win_bytes;
}

} // namespace nibblx
