#include "nibblx/types.hpp"
#include <thread>
#if defined(_MSC_VER) && (defined(_M_X64) || defined(_M_IX86))
#include <intrin.h>
#endif

namespace nibblx {

CpuFeatures detect_cpu_features() {
    CpuFeatures f;
    unsigned int hc = std::thread::hardware_concurrency();
    f.num_cores = hc > 0 ? static_cast<int>(hc) : 1;

#if defined(__x86_64__) || defined(_M_X64)
#if defined(__GNUC__) || defined(__clang__)
    __builtin_cpu_init();
#if defined(__AVX512F__) && defined(__AVX512BW__)
    if (__builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512bw")) {
        f.has_avx512 = true;
    }
#endif
#if defined(__AVX2__)
    if (__builtin_cpu_supports("avx2")) {
        f.has_avx2 = true;
    }
#endif
#elif defined(_MSC_VER)
    int info0[4] = {0, 0, 0, 0};
    __cpuid(info0, 0);
    if (info0[0] >= 7) {
        int info7[4] = {0, 0, 0, 0};
        __cpuidex(info7, 7, 0);
#if defined(__AVX512F__) && defined(__AVX512BW__)
        if ((info7[1] & (1 << 16)) && (info7[1] & (1 << 30))) {
            f.has_avx512 = true;
        }
#endif
#if defined(__AVX2__)
        if (info7[1] & (1 << 5)) {
            f.has_avx2 = true;
        }
#endif
    }
#endif
    if (f.has_avx512) {
        f.best_isa = ISA::AVX512;
    } else if (f.has_avx2) {
        f.best_isa = ISA::AVX2;
    } else {
        f.best_isa = ISA::SCALAR;
    }
#elif defined(__ARM_NEON) || defined(__aarch64__)
    f.has_neon = true;
    f.best_isa = ISA::NEON;
#else
    f.best_isa = ISA::SCALAR;
#endif
    return f;
}

const char* isa_name(ISA isa) {
    switch (isa) {
        case ISA::SCALAR: return "SCALAR";
        case ISA::AVX2:   return "AVX2";
        case ISA::AVX512: return "AVX-512";
        case ISA::NEON:   return "ARM-NEON";
    }
    return "UNKNOWN";
}

const char* mode_name(PackMode mode) {
    switch (mode) {
        case PackMode::TL2_ALIGNED:          return "Mode0_TL2_ALIGNED";
        case PackMode::SHERRY_125:           return "Mode1_SHERRY_125";
        case PackMode::COL_MAJOR_RELU2_SKIP: return "Mode2_COL_MAJOR_RELU2_SKIP";
        case PackMode::I2_S_BASELINE:        return "Baseline_I2_S";
        case PackMode::FP32_RAW:             return "Mode4_FP32_RAW";
        case PackMode::Q4_0_EMBED:           return "Mode5_Q4_0_EMBED";
    }
    return "UNKNOWN";
}

} // namespace nibblx
