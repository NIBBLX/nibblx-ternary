#pragma once

#include <cstdint>
#include <cmath>
#include <algorithm>

namespace nibblx {

// Symmetric per-token INT8 activation quantization:
// Maps float x[0..n-1] to int8_t q[0..n-1] in [-127, +127].
// Exact 0.0f always maps to exact 0 (critical for ReLU^2 sparsity preservation).
// Returns act_scale = max_abs / 127.0f so that dequant(q) = q * act_scale.
inline float quantize_activations_int8(const float* x, int8_t* q, int32_t n) noexcept {
    float max_abs = 0.0f;
    for (int32_t i = 0; i < n; ++i) {
        float a = std::fabs(x[i]);
        if (a > max_abs) max_abs = a;
    }
    if (max_abs < 1e-12f) {
        for (int32_t i = 0; i < n; ++i) q[i] = 0;
        return 0.0f;
    }
    const float inv_scale = 127.0f / max_abs;
    for (int32_t i = 0; i < n; ++i) {
        if (x[i] == 0.0f) {
            q[i] = 0;
        } else {
            int32_t v = static_cast<int32_t>(std::nearbyint(x[i] * inv_scale));
            if (v > 127) v = 127;
            if (v < -127) v = -127;
            q[i] = static_cast<int8_t>(v);
        }
    }
    return max_abs / 127.0f;
}

} // namespace nibblx
