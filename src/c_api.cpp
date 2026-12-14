#include "nibblx/c_api.h"
#include "nibblx/model.hpp"
#include "nibblx/tokenizer.hpp"
#include <algorithm>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

struct nibblx_engine {
    nibblx::BitNetModel model;
    nibblx::NblxTokenizer tok;
};

namespace {

std::vector<int32_t> encode_chat_capi(const nibblx::NblxTokenizer& tok, const std::string& user_msg) {
    if (tok.vocab_size() < 128010) {
        return tok.encode(user_msg, true);
    }
    constexpr int32_t BOS = 128000, START_HDR = 128006, END_HDR = 128007, EOT = 128009;
    std::vector<int32_t> ids;
    ids.push_back(BOS);
    ids.push_back(START_HDR);
    auto u = tok.encode("user", false);
    ids.insert(ids.end(), u.begin(), u.end());
    ids.push_back(END_HDR);
    auto nl = tok.encode("\n\n", false);
    ids.insert(ids.end(), nl.begin(), nl.end());
    auto m = tok.encode(user_msg, false);
    ids.insert(ids.end(), m.begin(), m.end());
    ids.push_back(EOT);
    ids.push_back(START_HDR);
    auto a = tok.encode("assistant", false);
    ids.insert(ids.end(), a.begin(), a.end());
    ids.push_back(END_HDR);
    ids.insert(ids.end(), nl.begin(), nl.end());
    return ids;
}

} // namespace

extern "C" {

const char* nibblx_version(void) {
    return "3.0.0";
}

nibblx_engine_t* nibblx_engine_create(const char* model_path,
                                      const char* tokenizer_path,
                                      int32_t max_seq_len,
                                      int32_t num_threads) {
    if (!model_path) return nullptr;
    try {
        auto eng = std::make_unique<nibblx_engine>();
        eng->model.load_nblx(model_path, max_seq_len > 0 ? max_seq_len : 4096, num_threads);
        if (tokenizer_path && tokenizer_path[0] != '\0') {
            eng->tok.load(tokenizer_path);
        } else {
            const auto& cfg = eng->model.config();
            eng->tok.init_byte_fallback(cfg.vocab_size, cfg.bos_token_id, cfg.eos_token_id);
        }
        return eng.release();
    } catch (...) {
        return nullptr;
    }
}

int32_t nibblx_engine_generate(nibblx_engine_t* engine,
                               const char* prompt,
                               int32_t max_new_tokens,
                               int32_t chat_template,
                               int32_t shortlist_k,
                               int32_t speculate_k,
                               char* out_buf,
                               size_t out_buf_size,
                               nibblx_gen_metrics_t* out_metrics) {
    if (!engine || !prompt || !out_buf || out_buf_size == 0) return -1;
    try {
        std::string p(prompt);
        auto ids = chat_template ? encode_chat_capi(engine->tok, p) : engine->tok.encode(p, true);
        std::string out_text;
        bool use_sl = (shortlist_k > 0);
        auto st = engine->model.generate(ids, max_new_tokens > 0 ? max_new_tokens : 64,
                                         use_sl, shortlist_k > 0 ? shortlist_k : 4096,
                                         [&](int32_t tid) -> bool {
                                             if (engine->tok.is_eos(tid)) return false;
                                             out_text += engine->tok.decode_token(tid);
                                             return true;
                                         },
                                         speculate_k, nibblx::SpeculateMode::NGRAM);
        size_t ncopy = std::min(out_text.size(), out_buf_size - 1);
        std::memcpy(out_buf, out_text.data(), ncopy);
        out_buf[ncopy] = '\0';
        if (out_metrics) {
            out_metrics->prompt_tokens    = st.prompt_tokens;
            out_metrics->generated_tokens = st.generated_tokens;
            out_metrics->spec_drafted     = st.spec_drafted;
            out_metrics->spec_accepted    = st.spec_accepted;
            out_metrics->prefill_ms       = st.prefill_ms;
            out_metrics->decode_ms        = st.decode_ms;
            out_metrics->peak_rss_mb      = st.peak_rss_mb;
        }
        return static_cast<int32_t>(ncopy);
    } catch (...) {
        return -1;
    }
}

void nibblx_engine_destroy(nibblx_engine_t* engine) {
    delete engine;
}

} // extern "C"
