#pragma once

#include <cstdint>
#include <cstddef>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <string>
#include <stdexcept>
#include <new>

namespace nibblx {

constexpr uint32_t NBLX_MAGIC = 0x584C424Eu; // "NBLX" little-endian
constexpr uint32_t NBLX_VERSION = 1u;
constexpr size_t   NBLX_ALIGN = 64;

enum class PackMode : uint8_t {
    TL2_ALIGNED          = 0, // Mode 0: 3 trits -> 5 bits (1.667 bpw), 32-row tiled symmetric 14-entry LUT
    SHERRY_125           = 1, // Mode 1: Fixed-width 1.25-bit (4 weights -> 5 bits), 16-entry symmetric LUT, ZERO variable shifts!
    COL_MAJOR_RELU2_SKIP = 2, // Mode 2: 64-row tiled column-major 2-bit ternary with pre-compacted nz_idx/nz_val DRAM skip
    I2_S_BASELINE        = 3, // Baseline dense 2-bit packed ternary (4 weights/byte) for benchmarking
    FP32_RAW             = 4, // Exact FP32 tensor (LayerNorm / SubLN weights)
    Q4_0_EMBED           = 5  // Quantized Q4_0 tied embedding + LM Head (18B per 32 weights)
};

enum class ISA : uint8_t {
    SCALAR = 0,
    AVX2   = 1,
    AVX512 = 2,
    NEON   = 3
};

struct CpuFeatures {
    bool has_avx2   = false;
    bool has_avx512 = false;
    bool has_neon   = false;
    ISA  best_isa   = ISA::SCALAR;
    int  num_cores  = 1;
};

CpuFeatures detect_cpu_features();
const char* isa_name(ISA isa);
const char* mode_name(PackMode mode);

// 64-byte aligned RAII buffer to eliminate unaligned loads and false sharing
template <typename T>
class AlignedBuffer {
public:
    AlignedBuffer() = default;
    explicit AlignedBuffer(size_t count) { resize(count); }
    ~AlignedBuffer() { release(); }

    AlignedBuffer(const AlignedBuffer& other) {
        if (other.size_ > 0) {
            resize(other.size_);
            std::memcpy(data_, other.data_, other.size_ * sizeof(T));
        }
    }
    AlignedBuffer& operator=(const AlignedBuffer& other) {
        if (this != &other) {
            release();
            if (other.size_ > 0) {
                resize(other.size_);
                std::memcpy(data_, other.data_, other.size_ * sizeof(T));
            }
        }
        return *this;
    }
    AlignedBuffer(AlignedBuffer&& other) noexcept : data_(other.data_), size_(other.size_) {
        other.data_ = nullptr;
        other.size_ = 0;
    }
    AlignedBuffer& operator=(AlignedBuffer&& other) noexcept {
        if (this != &other) {
            release();
            data_ = other.data_;
            size_ = other.size_;
            other.data_ = nullptr;
            other.size_ = 0;
        }
        return *this;
    }

    void resize(size_t count) {
        release();
        if (count == 0) return;
        size_t bytes = count * sizeof(T);
        size_t aligned_bytes = (bytes + NBLX_ALIGN - 1) & ~(NBLX_ALIGN - 1);
#if defined(_MSC_VER)
        data_ = static_cast<T*>(_aligned_malloc(aligned_bytes, NBLX_ALIGN));
#else
        if (posix_memalign(reinterpret_cast<void**>(&data_), NBLX_ALIGN, aligned_bytes) != 0) {
            data_ = nullptr;
        }
#endif
        if (!data_) throw std::bad_alloc();
        std::memset(data_, 0, aligned_bytes);
        size_ = count;
    }

    T* data() noexcept { return data_; }
    const T* data() const noexcept { return data_; }
    size_t size() const noexcept { return size_; }
    size_t bytes() const noexcept { return size_ * sizeof(T); }
    bool empty() const noexcept { return size_ == 0; }

    T& operator[](size_t i) noexcept { return data_[i]; }
    const T& operator[](size_t i) const noexcept { return data_[i]; }

private:
    void release() noexcept {
        if (data_) {
#if defined(_MSC_VER)
            _aligned_free(data_);
#else
            std::free(data_);
#endif
            data_ = nullptr;
            size_ = 0;
        }
    }
    T* data_ = nullptr;
    size_t size_ = 0;
};

struct BitNetConfig {
    int32_t num_layers        = 30;
    int32_t hidden_size       = 2560;
    int32_t intermediate_size = 6912;
    int32_t num_heads         = 20;
    int32_t num_kv_heads      = 5;
    int32_t head_dim          = 128;
    int32_t vocab_size        = 128256;
    int32_t max_seq_len       = 4096;
    int32_t bos_token_id      = 128000;
    int32_t eos_token_id      = 128001;
    int32_t eot_token_id      = 128009;
    float   rms_norm_eps      = 1e-5f;
    float   rope_theta        = 500000.0f;
};

} // namespace nibblx
