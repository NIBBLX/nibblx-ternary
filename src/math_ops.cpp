#include "nibblx/math_ops.hpp"
#include <cmath>
#include <algorithm>

namespace nibblx {

void rms_norm(const float* x, const float* weight, float* out, int32_t n, float eps) {
    double sum_sq = 0.0;
    for (int32_t i = 0; i < n; ++i) {
        double v = static_cast<double>(x[i]);
        sum_sq += v * v;
    }
    float inv_rms = static_cast<float>(1.0 / std::sqrt(sum_sq / static_cast<double>(n) + static_cast<double>(eps)));
    for (int32_t i = 0; i < n; ++i) {
        out[i] = (x[i] * inv_rms) * weight[i];
    }
}

void apply_rope(float* vec, int32_t num_heads, int32_t head_dim, int32_t pos, float theta) {
    const int32_t half = head_dim / 2;
    const double d_pos = static_cast<double>(pos);
    const double d_theta = static_cast<double>(theta);
    for (int32_t i = 0; i < half; ++i) {
        double freq = 1.0 / std::pow(d_theta, (2.0 * static_cast<double>(i)) / static_cast<double>(head_dim));
        double angle = d_pos * freq;
        float cos_a = static_cast<float>(std::cos(angle));
        float sin_a = static_cast<float>(std::sin(angle));
        for (int32_t h = 0; h < num_heads; ++h) {
            float* hv = vec + h * head_dim;
            float x0 = hv[i];
            float x1 = hv[i + half];
            hv[i]        = x0 * cos_a - x1 * sin_a;
            hv[i + half] = x0 * sin_a + x1 * cos_a;
        }
    }
}

void softmax_inplace(float* x, int32_t n) {
    if (n <= 0) return;
    float max_v = x[0];
    for (int32_t i = 1; i < n; ++i) {
        if (x[i] > max_v) max_v = x[i];
    }
    double sum = 0.0;
    for (int32_t i = 0; i < n; ++i) {
        float e = std::exp(x[i] - max_v);
        x[i] = e;
        sum += static_cast<double>(e);
    }
    float inv_sum = static_cast<float>(1.0 / sum);
    for (int32_t i = 0; i < n; ++i) {
        x[i] *= inv_sum;
    }
}

void relu2_mul(const float* gate, const float* up, float* out, int32_t n) {
    for (int32_t i = 0; i < n; ++i) {
        float g = gate[i];
        if (g <= 0.0f) {
            out[i] = 0.0f; // Exact zero preserved for Mode 2 ReLU^2 DRAM skipping!
        } else {
            out[i] = (g * g) * up[i];
        }
    }
}

void fwht_orthonormal(float* x, int32_t n) {
    // Iterative radix-2 butterfly Walsh-Hadamard transform (n must be power of 2)
    for (int32_t len = 1; len < n; len <<= 1) {
        for (int32_t i = 0; i < n; i += (len << 1)) {
            for (int32_t j = 0; j < len; ++j) {
                float u = x[i + j];
                float v = x[i + j + len];
                x[i + j]       = u + v;
                x[i + j + len] = u - v;
            }
        }
    }
    float norm = static_cast<float>(1.0 / std::sqrt(static_cast<double>(n)));
    for (int32_t i = 0; i < n; ++i) {
        x[i] *= norm;
    }
}

} // namespace nibblx
