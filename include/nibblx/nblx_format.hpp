#pragma once

#include "nibblx/types.hpp"
#include <cstdint>
#include <string>
#include <vector>

namespace nibblx {

// 16 canonical symmetric 4-weight patterns for Mode 1 (SHERRY_125: 5 bits / 4 weights = 1.250 bpw).
// Together with 1-bit sign negation, represents 31 exact ternary 4-tuples (all 0-nz, all 1-nz, 11/12 2-nz).
inline constexpr int8_t SHERRY_PATTERNS[16][4] = {
    { 0,  0,  0,  0}, // 0
    { 1,  0,  0,  0}, // 1
    { 0,  1,  0,  0}, // 2
    { 0,  0,  1,  0}, // 3
    { 0,  0,  0,  1}, // 4
    { 1,  1,  0,  0}, // 5
    { 1,  0,  1,  0}, // 6
    { 1,  0,  0,  1}, // 7
    { 0,  1,  1,  0}, // 8
    { 0,  1,  0,  1}, // 9
    { 0,  0,  1,  1}, // 10
    { 1, -1,  0,  0}, // 11
    { 1,  0, -1,  0}, // 12
    { 1,  0,  0, -1}, // 13
    { 0,  1, -1,  0}, // 14
    { 0,  0,  1, -1}  // 15
};

struct PackedMatrix {
    std::string name;
    int32_t rows = 0;
    int32_t cols = 0;
    int32_t padded_rows = 0;
    int32_t padded_cols = 0;
    PackMode mode = PackMode::TL2_ALIGNED;
    float weight_scale = 1.0f;
    float measured_sparsity = 0.0f;

    // 64-byte aligned packed payload
    AlignedBuffer<uint8_t> data;

    // Tile constants
    static constexpr int32_t MODE0_TILE_ROWS = 32; // TL2_ALIGNED: 32 rows x 3 cols -> 20 bytes (1.667 bpw)
    static constexpr int32_t MODE1_TILE_ROWS = 32; // SHERRY_125:  32 rows x 4 cols -> 20 bytes (1.250 bpw)
    static constexpr int32_t MODE2_TILE_ROWS = 64; // COL_MAJOR:   64 rows x 1 col  -> 16 bytes (2.000 bpw, skipped on x==0)

    double effective_bpw() const noexcept {
        if (rows == 0 || cols == 0) return 0.0;
        return (static_cast<double>(data.size()) * 8.0) /
               (static_cast<double>(rows) * static_cast<double>(cols));
    }
};

PackedMatrix pack_tl2_aligned(const int8_t* w, int32_t rows, int32_t cols, float scale = 1.0f, const std::string& name = "");
PackedMatrix pack_sherry_125(const int8_t* w, int32_t rows, int32_t cols, float scale = 1.0f, const std::string& name = "");
PackedMatrix pack_col_major_relu2(const int8_t* w, int32_t rows, int32_t cols, float scale = 1.0f, const std::string& name = "");
PackedMatrix pack_i2_s_baseline(const int8_t* w, int32_t rows, int32_t cols, float scale = 1.0f, const std::string& name = "");

// Auto-packer: Mode 2 for down_proj, Mode 1 (SHERRY_125) if allow_sherry_125 && sparsity >= threshold, else Mode 0 (TL2_ALIGNED)
PackedMatrix pack_auto(const int8_t* w, int32_t rows, int32_t cols, float scale,
                       const std::string& name, bool is_down_proj = false,
                       float sherry_threshold = 0.55f);

std::vector<int8_t> unpack_to_ternary(const PackedMatrix& m);

struct NblxFileHeader {
    uint32_t magic;
    uint32_t version;
    uint32_t num_tensors;
    uint32_t reserved;
};

struct NblxTensorRecord {
    char     name[64];
    int32_t  rows;
    int32_t  cols;
    int32_t  padded_rows;
    int32_t  padded_cols;
    uint8_t  mode;
    uint8_t  pad[3];
    float    weight_scale;
    float    measured_sparsity;
    uint64_t data_offset;
    uint64_t data_size;
    uint64_t reserved[4];
};

void save_nblx_file(const std::string& path, const std::vector<PackedMatrix>& tensors);
std::vector<PackedMatrix> load_nblx_file(const std::string& path);

} // namespace nibblx
