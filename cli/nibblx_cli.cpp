#include "nibblx/model.hpp"
#include "nibblx/tokenizer.hpp"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <string>
#include <vector>

static void print_usage(const char* prog) {
    std::fprintf(stderr,
        "NIBBLX-Ternary v3.0 CLI — Ultra-Fast Zero-Dependency Ternary CPU AI Engine\n"
        "Usage: %s --model <file.nblx> [options]\n"
        "Options:\n"
        "  --model <path>          Path to .nblx model file (required)\n"
        "  --tokenizer <path>      Path to .ntok tokenizer file (optional; uses byte fallback if omitted)\n"
        "  --prompt <text>         Prompt text for single-shot generation\n"
        "  --interactive           Start interactive chat REPL\n"
        "  --chat                  Wrap prompt in BitNet b1.58 / LLaMA-3 Instruct chat template (stops cleanly on <|eot_id|>)\n"
        "  --speculate <K>         Lossless speculative draft tokens (0=off, 4=recommended; 0=off [default], 4=high-confidence ngram)\n"
        "  --speculate-mode <M>    Drafter mode: ngram (default when --speculate > 0), hybrid, early-exit, off\n"
        "  --max-tokens <N>        Maximum new tokens to generate (default: 128)\n"
        "  --ctx <N>               Maximum KV cache context length (default: 4096)\n"
        "  --threads <N>           Worker threads (default: auto physical cores)\n"
        "  --shortlist <K>         2-Stage LM Head shortlist K (default: 4096; 0 = exact Q4_0)\n"
        "  --repeat-penalty <F>    Repetition penalty over last 64 generated tokens (default: 1.10; 1.0 = off)\n"
        "  --temp <F>              Sampling temperature (0.0 = deterministic greedy [default], e.g. 0.7)\n"
        "  --top-p <F>             Nucleus top-p sampling threshold (default: 0.90)\n"
        "  --verify-accuracy       Audit Shortlist(K) vs Exact Q4_0 Top-1 agreement on real model\n"
        "  --ignore-eos            Do not stop on EOS/EOT token (useful for throughput benchmarking)\n",
        prog);
}

static nibblx::SpeculateMode parse_spec_mode(const std::string& s) {
    if (s == "off" || s == "none") return nibblx::SpeculateMode::OFF;
    if (s == "ngram")              return nibblx::SpeculateMode::NGRAM;
    if (s == "early-exit" || s == "ee") return nibblx::SpeculateMode::EARLY_EXIT;
    return nibblx::SpeculateMode::HYBRID;
}

// Build LLaMA-3 / BitNet b1.58 2B4T Instruct chat token sequence using exact special token IDs:
// <|begin_of_text|>(128000) <|start_header_id|>(128006) user <|end_header_id|>(128007) \n\n {prompt} <|eot_id|>(128009)
// <|start_header_id|>(128006) assistant <|end_header_id|>(128007) \n\n
static std::vector<int32_t> encode_bitnet_chat(const nibblx::NblxTokenizer& tok, const std::string& user_msg) {
    if (tok.vocab_size() < 128010) {
        return tok.encode(user_msg, true);
    }
    constexpr int32_t BOS       = 128000;
    constexpr int32_t START_HDR = 128006;
    constexpr int32_t END_HDR   = 128007;
    constexpr int32_t EOT       = 128009;

    std::vector<int32_t> ids;
    auto nl = tok.encode("\n\n", false);
    ids.push_back(BOS);
    ids.push_back(START_HDR);
    auto sys_h = tok.encode("system", false);
    ids.insert(ids.end(), sys_h.begin(), sys_h.end());
    ids.push_back(END_HDR);
    ids.insert(ids.end(), nl.begin(), nl.end());
    auto sys_m = tok.encode("You are a helpful AI assistant.", false);
    ids.insert(ids.end(), sys_m.begin(), sys_m.end());
    ids.push_back(EOT);
    ids.push_back(START_HDR);
    auto u = tok.encode("user", false);
    ids.insert(ids.end(), u.begin(), u.end());
    ids.push_back(END_HDR);
    ids.insert(ids.end(), nl.begin(), nl.end());
    auto msg = tok.encode(user_msg, false);
    ids.insert(ids.end(), msg.begin(), msg.end());
    ids.push_back(EOT);
    ids.push_back(START_HDR);
    auto a = tok.encode("assistant", false);
    ids.insert(ids.end(), a.begin(), a.end());
    ids.push_back(END_HDR);
    ids.insert(ids.end(), nl.begin(), nl.end());
    return ids;
}

int main(int argc, char** argv) {
    std::string model_path;
    std::string tok_path;
    std::string prompt = "Hello NIBBLX";
    bool interactive = false;
    bool chat_mode = false;
    bool ignore_eos = false;
    int32_t max_tokens = 128;
    int32_t ctx_len = 4096;
    int32_t threads = 0;
    int32_t shortlist_k = 4096;
    int32_t speculate_k = 0;
    float repeat_penalty = 1.10f;
    float temperature = 0.0f;
    float top_p = 0.90f;
    bool verify_acc = false;
    nibblx::SpeculateMode spec_mode = nibblx::SpeculateMode::NGRAM;

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--model" && i + 1 < argc) {
            model_path = argv[++i];
        } else if (arg == "--tokenizer" && i + 1 < argc) {
            tok_path = argv[++i];
        } else if (arg == "--prompt" && i + 1 < argc) {
            prompt = argv[++i];
        } else if (arg == "--interactive") {
            interactive = true;
        } else if (arg == "--chat") {
            chat_mode = true;
        } else if (arg == "--ignore-eos") {
            ignore_eos = true;
        } else if (arg == "--max-tokens" && i + 1 < argc) {
            max_tokens = std::atoi(argv[++i]);
        } else if (arg == "--ctx" && i + 1 < argc) {
            ctx_len = std::atoi(argv[++i]);
        } else if (arg == "--threads" && i + 1 < argc) {
            threads = std::atoi(argv[++i]);
        } else if (arg == "--shortlist" && i + 1 < argc) {
            shortlist_k = std::atoi(argv[++i]);
        } else if (arg == "--speculate" && i + 1 < argc) {
            speculate_k = std::atoi(argv[++i]);
        } else if (arg == "--speculate-mode" && i + 1 < argc) {
            spec_mode = parse_spec_mode(argv[++i]);
        } else if (arg == "--repeat-penalty" && i + 1 < argc) {
            repeat_penalty = static_cast<float>(std::atof(argv[++i]));
        } else if (arg == "--temp" && i + 1 < argc) {
            temperature = static_cast<float>(std::atof(argv[++i]));
        } else if (arg == "--top-p" && i + 1 < argc) {
            top_p = static_cast<float>(std::atof(argv[++i]));
        } else if (arg == "--verify-accuracy") {
            verify_acc = true;
        } else if (arg == "-h" || arg == "--help") {
            print_usage(argv[0]);
            return 0;
        }
    }

    if (model_path.empty()) {
        print_usage(argv[0]);
        return 1;
    }

    try {
        nibblx::BitNetModel model;
        model.load_nblx(model_path, ctx_len, threads);
        const auto& cfg = model.config();

        nibblx::NblxTokenizer tok;
        if (!tok_path.empty()) {
            tok.load(tok_path);
        } else {
            tok.init_byte_fallback(cfg.vocab_size, cfg.bos_token_id, cfg.eos_token_id);
        }

        std::printf("NIBBLX-Ternary v3.0 | ISA=%s | Threads=%d | Layers=%d | Hidden=%d | Vocab=%d | Ctx=%d | LM=%s | Spec=%d (%s)\n",
                    nibblx::isa_name(model.active_isa()),
                    model.num_threads(),
                    cfg.num_layers, cfg.hidden_size, cfg.vocab_size, cfg.max_seq_len,
                    (shortlist_k > 0) ? ("Shortlist K=" + std::to_string(shortlist_k)).c_str() : "Exact Q4_0",
                    speculate_k, nibblx::speculate_mode_name(spec_mode));

        auto run_prompt = [&](const std::string& text) {
            auto ids = chat_mode ? encode_bitnet_chat(tok, text) : tok.encode(text, true);
            bool use_sl = (shortlist_k > 0);
            auto st = model.generate(ids, max_tokens, use_sl, shortlist_k, [&](int32_t tid) -> bool {
                if (!ignore_eos && tok.is_eos(tid)) return false;
                std::string piece = tok.decode_token(tid);
                std::fwrite(piece.data(), 1, piece.size(), stdout);
                std::fflush(stdout);
                return true;
            }, speculate_k, spec_mode, repeat_penalty, temperature, top_p, 42u);
            std::printf("\n\n[STATS] prompt=%d tok (%.2f ms, %.2f tok/s) | decode=%d tok (%.2f ms, %.2f tok/s) | spec=%d/%d (ng=%d,ee=%d) | Peak RSS=%.1f MB\n",
                        st.prompt_tokens, st.prefill_ms, st.prefill_tok_s(),
                        st.generated_tokens, st.decode_ms, st.decode_tok_s(),
                        st.spec_accepted, st.spec_drafted, st.spec_ngram_hits, st.spec_ee_hits,
                        st.peak_rss_mb);
        };

        if (verify_acc) {
            auto ids = chat_mode ? encode_bitnet_chat(tok, prompt) : tok.encode(prompt, true);
            int32_t steps = std::min(max_tokens, 64);
            auto rep = model.verify_shortlist_accuracy(ids, steps, shortlist_k > 0 ? shortlist_k : 4096);
            std::printf("[ACCURACY AUDIT] Shortlist(K=%d) vs Exact Q4_0 over %d steps: Top-1 Match = %d/%d (%.2f%%) | Avg Logit Diff = %.6f | Max Logit Diff = %.6f\n",
                        shortlist_k > 0 ? shortlist_k : 4096, rep.steps, rep.top1_matches, rep.steps,
                        rep.match_pct(), rep.avg_logit_diff, rep.max_logit_diff);
            return 0;
        }
        if (!interactive) {
            run_prompt(prompt);
        } else {
            std::string line;
            std::printf("Interactive mode ready (%s, type 'exit' to quit).\n",
                        chat_mode ? "BitNet Instruct chat template" : "raw completion");
            while (true) {
                std::printf("\n> ");
                std::fflush(stdout);
                if (!std::getline(std::cin, line)) break;
                if (line == "exit" || line == "quit") break;
                if (line.empty()) continue;
                run_prompt(line);
            }
        }
    } catch (const std::exception& e) {
        std::fprintf(stderr, "Error: %s\n", e.what());
        return 1;
    }
    return 0;
}
