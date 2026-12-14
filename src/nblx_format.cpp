#include "nibblx/nblx_format.hpp"
#include <fstream>
#include <cstring>
#include <stdexcept>
#include <algorithm>
#include <cstdlib>

namespace nibblx {

namespace {

inline uint8_t encode_2bit(int8_t w) noexcept {
    if (w > 0) return 1u;
    if (w < 0) return 2u;
    return 0u;
}

inline int8_t decode_2bit(uint8_t c) noexcept {
    if (c == 1u) return 1;
    if (c == 2u) return -1;
    return 0;
}

inline size_t align_up(size_t v, size_t a) noexcept {
    return (v + a - 1) & ~(a - 1);
}

float compute_sparsity(const int8_t* w, int32_t rows, int32_t cols) {
    size_t total = static_cast<size_t>(rows) * static_cast<size_t>(cols);
    if (total == 0) return 0.0f;
    size_t zeros = 0;
    for (size_t i = 0; i < total; ++i) {
        if (w[i] == 0) ++zeros;
    }
    return static_cast<float>(static_cast<double>(zeros) / static_cast<double>(total));
}

// Encodes a 4-tuple (w0,w1,w2,w3) into (idx in 0..15, sign in 0..1) via nearest L1 match
// against the 31 exact Sherry 1.25-bit symmetric ternary patterns.
inline void encode_sherry4(int8_t w0, int8_t w1, int8_t w2, int8_t w3,
                           uint8_t& out_idx, uint8_t& out_sign) noexcept {
    int best_dist = 100;
    uint8_t best_i = 0;
    uint8_t best_s = 0;
    const int8_t v[4] = {w0, w1, w2, w3};

    for (uint8_t i = 0; i < 16; ++i) {
        int d_pos = 0, d_neg = 0;
        for (int j = 0; j < 4; ++j) {
            int p = SHERRY_PATTERNS[i][j];
            d_pos += std::abs(v[j] - p);
            d_neg += std::abs(v[j] + p);
        }
        if (d_pos < best_dist) {
            best_dist = d_pos;
            best_i = i;
            best_s = 0;
            if (best_dist == 0) break;
        }
        if (i > 0 && d_neg < best_dist) {
            best_dist = d_neg;
            best_i = i;
            best_s = 1;
            if (best_dist == 0) break;
        }
    }
    out_idx  = best_i;
    out_sign = best_s;
}

} // namespace

// Mode 0: TL2_ALIGNED (3 trits -> 5 bits = 1.667 bpw, 32-row tiled symmetric 14-entry LUT)
PackedMatrix pack_tl2_aligned(const int8_t* w, int32_t rows, int32_t cols, float scale, const std::string& name) {
    PackedMatrix m;
    m.name = name;
    m.rows = rows;
    m.cols = cols;
    m.padded_rows = ((rows + 31) / 32) * 32;
    m.padded_cols = ((cols + 2) / 3) * 3;
    m.mode = PackMode::TL2_ALIGNED;
    m.weight_scale = scale;
    m.measured_sparsity = compute_sparsity(w, rows, cols);

    const int32_t num_tiles  = m.padded_rows / 32;
    const int32_t num_groups = m.padded_cols / 3;
    const size_t tile_bytes  = align_up(static_cast<size_t>(num_groups) * 20u, NBLX_ALIGN);
    m.data.resize(static_cast<size_t>(num_tiles) * tile_bytes);

    for (int32_t t = 0; t < num_tiles; ++t) {
        uint8_t* tile_ptr = m.data.data() + static_cast<size_t>(t) * tile_bytes;
        const int32_t r_base = t * 32;

        for (int32_t g = 0; g < num_groups; ++g) {
            uint8_t* g_ptr = tile_ptr + static_cast<size_t>(g) * 20u;
            uint32_t sign_mask = 0;
            const int32_t c0 = g * 3;

            for (int32_t b = 0; b < 16; ++b) {
                auto enc = [&](int32_t rl) -> uint8_t {
                    const int32_t r = r_base + rl;
                    int8_t w0 = (r < rows && c0 + 0 < cols) ? w[static_cast<size_t>(r) * cols + c0 + 0] : 0;
                    int8_t w1 = (r < rows && c0 + 1 < cols) ? w[static_cast<size_t>(r) * cols + c0 + 1] : 0;
                    int8_t w2 = (r < rows && c0 + 2 < cols) ? w[static_cast<size_t>(r) * cols + c0 + 2] : 0;
                    int32_t raw = w0 * 9 + w1 * 3 + w2;
                    if (raw < 0) {
                        sign_mask |= (1u << rl);
                        return static_cast<uint8_t>(-raw);
                    }
                    return static_cast<uint8_t>(raw);
                };
                uint8_t lo = enc(b);
                uint8_t hi = enc(b + 16);
                g_ptr[b] = static_cast<uint8_t>((lo & 0x0Fu) | ((hi & 0x0Fu) << 4));
            }
            std::memcpy(g_ptr + 16, &sign_mask, sizeof(uint32_t));
        }
    }
    return m;
}

// Mode 1: SHERRY_125 (Fixed-Width 1.25-Bit: 4 weights -> 5 bits, 32-row tiled symmetric 16-entry LUT, ZERO variable shifts!)
PackedMatrix pack_sherry_125(const int8_t* w, int32_t rows, int32_t cols, float scale, const std::string& name) {
    PackedMatrix m;
    m.name = name;
    m.rows = rows;
    m.cols = cols;
    m.padded_rows = ((rows + 31) / 32) * 32;
    m.padded_cols = ((cols + 3) / 4) * 4;
    m.mode = PackMode::SHERRY_125;
    m.weight_scale = scale;
    m.measured_sparsity = compute_sparsity(w, rows, cols);

    const int32_t num_tiles  = m.padded_rows / 32;
    const int32_t num_groups = m.padded_cols / 4;
    const size_t tile_bytes  = align_up(static_cast<size_t>(num_groups) * 20u, NBLX_ALIGN);
    m.data.resize(static_cast<size_t>(num_tiles) * tile_bytes);

    for (int32_t t = 0; t < num_tiles; ++t) {
        uint8_t* tile_ptr = m.data.data() + static_cast<size_t>(t) * tile_bytes;
        const int32_t r_base = t * 32;

        for (int32_t g = 0; g < num_groups; ++g) {
            uint8_t* g_ptr = tile_ptr + static_cast<size_t>(g) * 20u;
            uint32_t sign_mask = 0;
            const int32_t c0 = g * 4;

            for (int32_t b = 0; b < 16; ++b) {
                auto enc = [&](int32_t rl) -> uint8_t {
                    const int32_t r = r_base + rl;
                    int8_t w0 = (r < rows && c0 + 0 < cols) ? w[static_cast<size_t>(r) * cols + c0 + 0] : 0;
                    int8_t w1 = (r < rows && c0 + 1 < cols) ? w[static_cast<size_t>(r) * cols + c0 + 1] : 0;
                    int8_t w2 = (r < rows && c0 + 2 < cols) ? w[static_cast<size_t>(r) * cols + c0 + 2] : 0;
                    int8_t w3 = (r < rows && c0 + 3 < cols) ? w[static_cast<size_t>(r) * cols + c0 + 3] : 0;
                    uint8_t idx = 0, sgn = 0;
                    encode_sherry4(w0, w1, w2, w3, idx, sgn);
                    if (sgn) sign_mask |= (1u << rl);
                    return idx;
                };
                uint8_t lo = enc(b);
                uint8_t hi = enc(b + 16);
                g_ptr[b] = static_cast<uint8_t>((lo & 0x0Fu) | ((hi & 0x0Fu) << 4));
            }
            std::memcpy(g_ptr + 16, &sign_mask, sizeof(uint32_t));
        }
    }
    return m;
}

// Mode 2: COL_MAJOR_RELU2_SKIP (64-row tiled column-major 2-bit ternary)
PackedMatrix pack_col_major_relu2(const int8_t* w, int32_t rows, int32_t cols, float scale, const std::string& name) {
    PackedMatrix m;
    m.name = name;
    m.rows = rows;
    m.cols = cols;
    m.padded_rows = ((rows + 63) / 64) * 64;
    m.padded_cols = cols;
    m.mode = PackMode::COL_MAJOR_RELU2_SKIP;
    m.weight_scale = scale;
    m.measured_sparsity = compute_sparsity(w, rows, cols);

    const int32_t num_tiles = m.padded_rows / 64;
    const size_t tile_bytes = align_up(static_cast<size_t>(cols) * 16u, NBLX_ALIGN);
    m.data.resize(static_cast<size_t>(num_tiles) * tile_bytes);

    for (int32_t t = 0; t < num_tiles; ++t) {
        uint8_t* tile_ptr = m.data.data() + static_cast<size_t>(t) * tile_bytes;
        const int32_t r_base = t * 64;

        for (int32_t k = 0; k < cols; ++k) {
            uint8_t* col_ptr = tile_ptr + static_cast<size_t>(k) * 16u;
            for (int32_t b = 0; b < 16; ++b) {
                int32_t r0 = r_base + b;
                int32_t r1 = r_base + 16 + b;
                int32_t r2 = r_base + 32 + b;
                int32_t r3 = r_base + 48 + b;
                uint8_t c0 = (r0 < rows) ? encode_2bit(w[static_cast<size_t>(r0) * cols + k]) : 0u;
                uint8_t c1 = (r1 < rows) ? encode_2bit(w[static_cast<size_t>(r1) * cols + k]) : 0u;
                uint8_t c2 = (r2 < rows) ? encode_2bit(w[static_cast<size_t>(r2) * cols + k]) : 0u;
                uint8_t c3 = (r3 < rows) ? encode_2bit(w[static_cast<size_t>(r3) * cols + k]) : 0u;
                col_ptr[b] = static_cast<uint8_t>(c0 | (c1 << 2) | (c2 << 4) | (c3 << 6));
            }
        }
    }
    return m;
}

// Baseline: I2_S (row-major 2-bit packed ternary, 4 weights/byte)
PackedMatrix pack_i2_s_baseline(const int8_t* w, int32_t rows, int32_t cols, float scale, const std::string& name) {
    PackedMatrix m;
    m.name = name;
    m.rows = rows;
    m.cols = cols;
    m.padded_rows = rows;
    m.padded_cols = ((cols + 31) / 32) * 32;
    m.mode = PackMode::I2_S_BASELINE;
    m.weight_scale = scale;
    m.measured_sparsity = compute_sparsity(w, rows, cols);

    const size_t row_bytes = static_cast<size_t>(m.padded_cols) / 4u;
    m.data.resize(static_cast<size_t>(rows) * row_bytes);

    for (int32_t r = 0; r < rows; ++r) {
        uint8_t* dst = m.data.data() + static_cast<size_t>(r) * row_bytes;
        for (int32_t c = 0; c < m.padded_cols; c += 4) {
            uint8_t c0 = (c + 0 < cols) ? encode_2bit(w[static_cast<size_t>(r) * cols + c + 0]) : 0u;
            uint8_t c1 = (c + 1 < cols) ? encode_2bit(w[static_cast<size_t>(r) * cols + c + 1]) : 0u;
            uint8_t c2 = (c + 2 < cols) ? encode_2bit(w[static_cast<size_t>(r) * cols + c + 2]) : 0u;
            uint8_t c3 = (c + 3 < cols) ? encode_2bit(w[static_cast<size_t>(r) * cols + c + 3]) : 0u;
            dst[c >> 2] = static_cast<uint8_t>(c0 | (c1 << 2) | (c2 << 4) | (c3 << 6));
        }
    }
    return m;
}

PackedMatrix pack_auto(const int8_t* w, int32_t rows, int32_t cols, float scale,
                       const std::string& name, bool is_down_proj, float sherry_threshold) {
    if (is_down_proj) {
        return pack_col_major_relu2(w, rows, cols, scale, name);
    }
    float p = compute_sparsity(w, rows, cols);
    if (p >= sherry_threshold) {
        return pack_sherry_125(w, rows, cols, scale, name);
    }
    return pack_tl2_aligned(w, rows, cols, scale, name);
}

std::vector<int8_t> unpack_to_ternary(const PackedMatrix& m) {
    std::vector<int8_t> out(static_cast<size_t>(m.rows) * static_cast<size_t>(m.cols), 0);

    if (m.mode == PackMode::I2_S_BASELINE) {
        const size_t row_bytes = static_cast<size_t>(m.padded_cols) / 4u;
        for (int32_t r = 0; r < m.rows; ++r) {
            const uint8_t* src = m.data.data() + static_cast<size_t>(r) * row_bytes;
            for (int32_t c = 0; c < m.cols; ++c) {
                uint8_t code = (src[c >> 2] >> ((c & 3) * 2)) & 0x03u;
                out[static_cast<size_t>(r) * m.cols + c] = decode_2bit(code);
            }
        }
    } else if (m.mode == PackMode::COL_MAJOR_RELU2_SKIP) {
        const int32_t num_tiles = m.padded_rows / 64;
        const size_t tile_bytes = align_up(static_cast<size_t>(m.cols) * 16u, NBLX_ALIGN);
        for (int32_t t = 0; t < num_tiles; ++t) {
            const uint8_t* tile_ptr = m.data.data() + static_cast<size_t>(t) * tile_bytes;
            const int32_t r_base = t * 64;
            for (int32_t k = 0; k < m.cols; ++k) {
                const uint8_t* col_ptr = tile_ptr + static_cast<size_t>(k) * 16u;
                for (int32_t b = 0; b < 16; ++b) {
                    uint8_t byte = col_ptr[b];
                    int32_t rs[4] = {r_base + b, r_base + 16 + b, r_base + 32 + b, r_base + 48 + b};
                    for (int s = 0; s < 4; ++s) {
                        if (rs[s] < m.rows) {
                            out[static_cast<size_t>(rs[s]) * m.cols + k] = decode_2bit((byte >> (s * 2)) & 0x03u);
                        }
                    }
                }
            }
        }
    } else if (m.mode == PackMode::TL2_ALIGNED) {
        const int32_t num_tiles  = m.padded_rows / 32;
        const int32_t num_groups = m.padded_cols / 3;
        const size_t tile_bytes  = align_up(static_cast<size_t>(num_groups) * 20u, NBLX_ALIGN);
        for (int32_t t = 0; t < num_tiles; ++t) {
            const uint8_t* tile_ptr = m.data.data() + static_cast<size_t>(t) * tile_bytes;
            const int32_t r_base = t * 32;
            for (int32_t g = 0; g < num_groups; ++g) {
                const uint8_t* g_ptr = tile_ptr + static_cast<size_t>(g) * 20u;
                uint32_t sign_mask = 0;
                std::memcpy(&sign_mask, g_ptr + 16, sizeof(uint32_t));
                const int32_t c0 = g * 3;
                for (int32_t rl = 0; rl < 32; ++rl) {
                    const int32_t r = r_base + rl;
                    if (r >= m.rows) continue;
                    uint8_t nib = (rl < 16) ? (g_ptr[rl] & 0x0Fu) : ((g_ptr[rl - 16] >> 4) & 0x0Fu);
                    int32_t val = static_cast<int32_t>(nib);
                    if ((sign_mask >> rl) & 1u) val = -val;
                    int32_t shifted = val + 13;
                    int8_t w2 = static_cast<int8_t>((shifted % 3) - 1); shifted /= 3;
                    int8_t w1 = static_cast<int8_t>((shifted % 3) - 1); shifted /= 3;
                    int8_t w0 = static_cast<int8_t>(shifted - 1);
                    if (c0 + 0 < m.cols) out[static_cast<size_t>(r) * m.cols + c0 + 0] = w0;
                    if (c0 + 1 < m.cols) out[static_cast<size_t>(r) * m.cols + c0 + 1] = w1;
                    if (c0 + 2 < m.cols) out[static_cast<size_t>(r) * m.cols + c0 + 2] = w2;
                }
            }
        }
    } else if (m.mode == PackMode::SHERRY_125) {
        const int32_t num_tiles  = m.padded_rows / 32;
        const int32_t num_groups = m.padded_cols / 4;
        const size_t tile_bytes  = align_up(static_cast<size_t>(num_groups) * 20u, NBLX_ALIGN);
        for (int32_t t = 0; t < num_tiles; ++t) {
            const uint8_t* tile_ptr = m.data.data() + static_cast<size_t>(t) * tile_bytes;
            const int32_t r_base = t * 32;
            for (int32_t g = 0; g < num_groups; ++g) {
                const uint8_t* g_ptr = tile_ptr + static_cast<size_t>(g) * 20u;
                uint32_t sign_mask = 0;
                std::memcpy(&sign_mask, g_ptr + 16, sizeof(uint32_t));
                const int32_t c0 = g * 4;
                for (int32_t rl = 0; rl < 32; ++rl) {
                    const int32_t r = r_base + rl;
                    if (r >= m.rows) continue;
                    uint8_t nib = (rl < 16) ? (g_ptr[rl] & 0x0Fu) : ((g_ptr[rl - 16] >> 4) & 0x0Fu);
                    int8_t sgn = ((sign_mask >> rl) & 1u) ? -1 : 1;
                    for (int j = 0; j < 4; ++j) {
                        if (c0 + j < m.cols) {
                            out[static_cast<size_t>(r) * m.cols + c0 + j] = static_cast<int8_t>(SHERRY_PATTERNS[nib][j] * sgn);
                        }
                    }
                }
            }
        }
    }
    return out;
}

void save_nblx_file(const std::string& path, const std::vector<PackedMatrix>& tensors) {
    std::ofstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("Failed to open .nblx file for writing: " + path);

    NblxFileHeader hdr{};
    hdr.magic = NBLX_MAGIC;
    hdr.version = NBLX_VERSION;
    hdr.num_tensors = static_cast<uint32_t>(tensors.size());
    hdr.reserved = 0;

    const size_t header_and_dir = sizeof(NblxFileHeader) + tensors.size() * sizeof(NblxTensorRecord);
    size_t cur_offset = align_up(header_and_dir, NBLX_ALIGN);

    std::vector<NblxTensorRecord> records(tensors.size());
    for (size_t i = 0; i < tensors.size(); ++i) {
        const auto& t = tensors[i];
        auto& rec = records[i];
        std::memset(&rec, 0, sizeof(rec));
        std::strncpy(rec.name, t.name.c_str(), sizeof(rec.name) - 1);
        rec.rows = t.rows;
        rec.cols = t.cols;
        rec.padded_rows = t.padded_rows;
        rec.padded_cols = t.padded_cols;
        rec.mode = static_cast<uint8_t>(t.mode);
        rec.weight_scale = t.weight_scale;
        rec.measured_sparsity = t.measured_sparsity;
        rec.data_offset = cur_offset;
        rec.data_size = t.data.size();
        cur_offset = align_up(cur_offset + t.data.size(), NBLX_ALIGN);
    }

    f.write(reinterpret_cast<const char*>(&hdr), sizeof(hdr));
    if (!records.empty()) {
        f.write(reinterpret_cast<const char*>(records.data()),
                static_cast<std::streamsize>(records.size() * sizeof(NblxTensorRecord)));
    }

    std::vector<uint8_t> zeros(NBLX_ALIGN, 0);
    size_t pos = header_and_dir;
    for (size_t i = 0; i < tensors.size(); ++i) {
        size_t pad = records[i].data_offset - pos;
        if (pad > 0) {
            f.write(reinterpret_cast<const char*>(zeros.data()), static_cast<std::streamsize>(pad));
            pos += pad;
        }
        f.write(reinterpret_cast<const char*>(tensors[i].data.data()),
                static_cast<std::streamsize>(tensors[i].data.size()));
        pos += tensors[i].data.size();
    }
    if (!f) throw std::runtime_error("Write error on .nblx file: " + path);
}

std::vector<PackedMatrix> load_nblx_file(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("Failed to open .nblx file for reading: " + path);

    NblxFileHeader hdr{};
    f.read(reinterpret_cast<char*>(&hdr), sizeof(hdr));
    if (!f || hdr.magic != NBLX_MAGIC || hdr.version != NBLX_VERSION) {
        throw std::runtime_error("Invalid .nblx header or unsupported version: " + path);
    }

    std::vector<NblxTensorRecord> records(hdr.num_tensors);
    if (hdr.num_tensors > 0) {
        f.read(reinterpret_cast<char*>(records.data()),
               static_cast<std::streamsize>(records.size() * sizeof(NblxTensorRecord)));
    }

    std::vector<PackedMatrix> out;
    out.reserve(hdr.num_tensors);
    for (const auto& rec : records) {
        PackedMatrix m;
        m.name = std::string(rec.name, strnlen(rec.name, sizeof(rec.name)));
        m.rows = rec.rows;
        m.cols = rec.cols;
        m.padded_rows = rec.padded_rows;
        m.padded_cols = rec.padded_cols;
        m.mode = static_cast<PackMode>(rec.mode);
        m.weight_scale = rec.weight_scale;
        m.measured_sparsity = rec.measured_sparsity;
        m.data.resize(rec.data_size);
        f.seekg(static_cast<std::streamoff>(rec.data_offset), std::ios::beg);
        f.read(reinterpret_cast<char*>(m.data.data()), static_cast<std::streamsize>(rec.data_size));
        if (!f) throw std::runtime_error("Truncated tensor payload in .nblx file: " + m.name);
        out.push_back(std::move(m));
    }
    return out;
}

} // namespace nibblx
