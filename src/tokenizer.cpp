#include "nibblx/tokenizer.hpp"
#include <fstream>
#include <limits>
#include <stdexcept>
#include <cstring>

namespace nibblx {

namespace {

inline uint64_t pair_key(int32_t a, int32_t b) noexcept {
    return (static_cast<uint64_t>(static_cast<uint32_t>(a)) << 32) |
           static_cast<uint64_t>(static_cast<uint32_t>(b));
}

} // namespace

void NblxTokenizer::init_byte_fallback(int32_t vocab_size, int32_t bos, int32_t eos) {
    if (vocab_size < 256) vocab_size = 256;
    byte_fallback_ = true;
    bos_id_ = (bos >= 0 && bos < vocab_size) ? bos : 1;
    eos_id_ = (eos >= 0 && eos < vocab_size) ? eos : 2;
    eot_id_ = -1;

    id_to_piece_.clear();
    piece_to_id_.clear();
    merge_ranks_.clear();
    merge_result_.clear();

    id_to_piece_.resize(static_cast<size_t>(vocab_size));
    for (int32_t i = 0; i < 256; ++i) {
        char c = static_cast<char>(i);
        std::string s(1, c);
        id_to_piece_[i] = s;
        piece_to_id_[s] = i;
    }
    for (int32_t i = 256; i < vocab_size; ++i) {
        id_to_piece_[i] = "<tok_" + std::to_string(i) + ">";
    }
}

void NblxTokenizer::load(const std::string& path) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) {
        throw std::runtime_error("NblxTokenizer: failed to open " + path);
    }

    uint32_t magic = 0, version = 0, vocab_sz = 0, num_merges = 0;
    int32_t bos = 0, eos = 0, eot = -1;
    ifs.read(reinterpret_cast<char*>(&magic), 4);
    ifs.read(reinterpret_cast<char*>(&version), 4);
    ifs.read(reinterpret_cast<char*>(&vocab_sz), 4);
    ifs.read(reinterpret_cast<char*>(&num_merges), 4);
    ifs.read(reinterpret_cast<char*>(&bos), 4);
    ifs.read(reinterpret_cast<char*>(&eos), 4);
    ifs.read(reinterpret_cast<char*>(&eot), 4);

    if (!ifs || magic != NTOK_MAGIC || version != NTOK_VERSION) {
        throw std::runtime_error("NblxTokenizer: invalid .ntok header in " + path);
    }

    byte_fallback_ = false;
    bos_id_ = bos;
    eos_id_ = eos;
    eot_id_ = eot;

    id_to_piece_.clear();
    piece_to_id_.clear();
    merge_ranks_.clear();
    merge_result_.clear();

    id_to_piece_.resize(vocab_sz);
    piece_to_id_.reserve(vocab_sz * 2u);

    for (uint32_t i = 0; i < vocab_sz; ++i) {
        uint16_t len = 0;
        ifs.read(reinterpret_cast<char*>(&len), 2);
        std::string piece(len, '\0');
        if (len > 0) {
            ifs.read(piece.data(), len);
        }
        id_to_piece_[i] = piece;
        if (piece_to_id_.find(piece) == piece_to_id_.end()) {
            piece_to_id_[piece] = static_cast<int32_t>(i);
        }
    }

    merge_ranks_.reserve(num_merges * 2u + 16u);
    merge_result_.reserve(num_merges * 2u + 16u);

    for (uint32_t r = 0; r < num_merges; ++r) {
        int32_t a = 0, b = 0, merged = 0;
        ifs.read(reinterpret_cast<char*>(&a), 4);
        ifs.read(reinterpret_cast<char*>(&b), 4);
        ifs.read(reinterpret_cast<char*>(&merged), 4);
        uint64_t k = pair_key(a, b);
        merge_ranks_[k]  = static_cast<int32_t>(r);
        merge_result_[k] = merged;
    }

    if (!ifs) {
        throw std::runtime_error("NblxTokenizer: truncated .ntok file " + path);
    }
}

std::vector<int32_t> NblxTokenizer::encode(const std::string& text, bool add_bos) const {
    std::vector<int32_t> ids;
    if (add_bos && bos_id_ >= 0 && bos_id_ < vocab_size()) {
        ids.push_back(bos_id_);
    }
    if (text.empty()) return ids;

    if (byte_fallback_) {
        for (unsigned char c : text) {
            ids.push_back(static_cast<int32_t>(c));
        }
        return ids;
    }

    // Initialize sequence as single-byte tokens
    std::vector<int32_t> seq;
    seq.reserve(text.size());
    for (unsigned char c : text) {
        std::string s(1, static_cast<char>(c));
        auto it = piece_to_id_.find(s);
        if (it != piece_to_id_.end()) {
            seq.push_back(it->second);
        } else {
            seq.push_back(0);
        }
    }

    // Standard BPE greedy lowest-rank merge loop
    while (seq.size() >= 2) {
        int32_t best_rank = std::numeric_limits<int32_t>::max();
        size_t best_pos = std::numeric_limits<size_t>::max();
        int32_t best_merged = -1;

        for (size_t i = 0; i + 1 < seq.size(); ++i) {
            uint64_t k = pair_key(seq[i], seq[i + 1]);
            auto it = merge_ranks_.find(k);
            if (it != merge_ranks_.end() && it->second < best_rank) {
                best_rank = it->second;
                best_pos = i;
                best_merged = merge_result_.at(k);
            }
        }
        if (best_pos == std::numeric_limits<size_t>::max()) break;

        seq[best_pos] = best_merged;
        seq.erase(seq.begin() + static_cast<std::ptrdiff_t>(best_pos + 1));
    }

    ids.insert(ids.end(), seq.begin(), seq.end());
    return ids;
}

std::string NblxTokenizer::decode_token(int32_t id) const {
    if (id < 0 || id >= vocab_size()) return "";
    if (id == bos_id_ || id == eos_id_ || (eot_id_ >= 0 && id == eot_id_)) return "";
    return id_to_piece_[static_cast<size_t>(id)];
}

std::string NblxTokenizer::decode(const std::vector<int32_t>& ids) const {
    std::string out;
    for (int32_t id : ids) {
        out += decode_token(id);
    }
    return out;
}

} // namespace nibblx
