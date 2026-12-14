#pragma once

#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace nibblx {

// Zero-dependency Pure C++20 Byte-Level BPE Tokenizer (.ntok v1 binary format).
// Exported from HuggingFace `tokenizer.json` (LLaMA-3 / BitNet b1.58 2B4T) via `tools/convert_to_nblx.py`,
// with a built-in byte-level ASCII fallback when no .ntok file is supplied (e.g., synthetic testing).
class NblxTokenizer {
public:
    static constexpr uint32_t NTOK_MAGIC   = 0x4B4F544Eu; // "NTOK"
    static constexpr uint32_t NTOK_VERSION = 1u;

    NblxTokenizer() = default;

    // Load binary .ntok exported from HuggingFace tokenizer.json
    void load(const std::string& path);

    // Initialize built-in byte-level fallback tokenizer (vocab_size >= 256) for offline synthetic testing
    void init_byte_fallback(int32_t vocab_size = 256, int32_t bos = 1, int32_t eos = 2);

    // Encode UTF-8 string into token IDs (optional BOS prefix)
    std::vector<int32_t> encode(const std::string& text, bool add_bos = true) const;

    // Decode a single token ID or a sequence of token IDs back to UTF-8 text
    std::string decode_token(int32_t id) const;
    std::string decode(const std::vector<int32_t>& ids) const;

    bool is_eos(int32_t id) const noexcept {
        return id == eos_id_ || (eot_id_ >= 0 && id == eot_id_);
    }

    int32_t vocab_size() const noexcept { return static_cast<int32_t>(id_to_piece_.size()); }
    int32_t bos_id()     const noexcept { return bos_id_; }
    int32_t eos_id()     const noexcept { return eos_id_; }
    int32_t eot_id()     const noexcept { return eot_id_; }

private:
    int32_t bos_id_ = 128000;
    int32_t eos_id_ = 128001;
    int32_t eot_id_ = 128009;
    bool    byte_fallback_ = false;

    std::vector<std::string> id_to_piece_;          // raw decoded bytes for each token ID
    std::unordered_map<std::string, int32_t> piece_to_id_;
    std::unordered_map<uint64_t, int32_t> merge_ranks_; // key = (uint64_t(a) << 32) | uint32_t(b) -> rank
    std::unordered_map<uint64_t, int32_t> merge_result_; // key -> merged token id
};

} // namespace nibblx
