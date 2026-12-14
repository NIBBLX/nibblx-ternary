#pragma once

#include <cstdint>

namespace nibblx {

// All non-linear ops are compiled in math_ops.cpp with strict IEEE-754 flags
// (-fno-fast-math -ffp-contract=off) to guarantee cross-platform determinism
// and 0.000 perplexity drift.

void rms_norm(const float* x, const float* weight, float* out, int32_t n, float eps);
void apply_rope(float* vec, int32_t num_heads, int32_t head_dim, int32_t pos, float theta);
void softmax_inplace(float* x, int32_t n);
void relu2_mul(const float* gate, const float* up, float* out, int32_t n);

// Orthonormal Fast Walsh-Hadamard Transform (FWHT) of power-of-2 length n (e.g. head_dim = 128).
// Self-inverse: fwht_orthonormal(fwht_orthonormal(x)) == x.
void fwht_orthonormal(float* x, int32_t n);

} // namespace nibblx
