#include "nibblx/model.hpp"
#include "nibblx/tokenizer.hpp"

#if defined(_WIN32)
#include <winsock2.h>
#include <ws2tcpip.h>
using sock_t = SOCKET;
#define NBLX_CLOSE_SOCK closesocket
#define NBLX_INVALID_SOCK INVALID_SOCKET
#else
#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>
using sock_t = int;
#define NBLX_CLOSE_SOCK ::close
#define NBLX_INVALID_SOCK (-1)
#endif

#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace {

std::string json_escape(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 16);
    for (unsigned char c : s) {
        switch (c) {
            case '"':  out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (c < 0x20) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", c);
                    out += buf;
                } else {
                    out.push_back(static_cast<char>(c));
                }
        }
    }
    return out;
}

// Extract last `"content": "..."` string from OpenAI-compatible JSON payload
std::string extract_last_content(const std::string& body) {
    size_t pos = body.rfind("\"content\"");
    if (pos == std::string::npos) return "";
    size_t colon = body.find(':', pos + 9);
    if (colon == std::string::npos) return "";
    size_t q1 = body.find('"', colon + 1);
    if (q1 == std::string::npos) return "";
    std::string out;
    for (size_t i = q1 + 1; i < body.size(); ++i) {
        if (body[i] == '\\' && i + 1 < body.size()) {
            char n = body[++i];
            if (n == 'n') out.push_back('\n');
            else if (n == 't') out.push_back('\t');
            else if (n == 'r') out.push_back('\r');
            else out.push_back(n);
        } else if (body[i] == '"') {
            break;
        } else {
            out.push_back(body[i]);
        }
    }
    return out;
}

int32_t extract_int_field(const std::string& body, const std::string& key, int32_t def_val) {
    size_t pos = body.find("\"" + key + "\"");
    if (pos == std::string::npos) return def_val;
    size_t colon = body.find(':', pos + key.size() + 2);
    if (colon == std::string::npos) return def_val;
    return std::atoi(body.c_str() + colon + 1);
}

std::vector<int32_t> encode_chat_server(const nibblx::NblxTokenizer& tok, const std::string& user_msg) {
    if (tok.vocab_size() < 128010) return tok.encode(user_msg, true);
    constexpr int32_t BOS = 128000, START_HDR = 128006, END_HDR = 128007, EOT = 128009;
    auto nl = tok.encode("\n\n", false);
    std::vector<int32_t> ids = {BOS, START_HDR};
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

void send_http(sock_t fd, int status, const char* status_text, const std::string& json_body) {
    std::string resp =
        "HTTP/1.1 " + std::to_string(status) + " " + status_text + "\r\n"
        "Content-Type: application/json\r\n"
        "Access-Control-Allow-Origin: *\r\n"
        "Content-Length: " + std::to_string(json_body.size()) + "\r\n"
        "Connection: close\r\n\r\n" + json_body;
    std::ptrdiff_t sent = 0;
    while (static_cast<size_t>(sent) < resp.size()) {
        auto n = ::send(fd, resp.data() + sent, static_cast<int>(resp.size() - static_cast<size_t>(sent)), 0);
        if (n <= 0) break;
        sent += n;
    }
}

nibblx::SpeculateMode parse_spec_mode(const std::string& s) {
    if (s == "off" || s == "none") return nibblx::SpeculateMode::OFF;
    if (s == "ngram")              return nibblx::SpeculateMode::NGRAM;
    if (s == "early-exit" || s == "ee") return nibblx::SpeculateMode::EARLY_EXIT;
    return nibblx::SpeculateMode::HYBRID;
}

} // namespace

int main(int argc, char** argv) {
    std::string model_path;
    std::string tok_path;
    int port = 8080;
    int32_t threads = 0;
    int32_t ctx_len = 4096;
    int32_t shortlist_k = 4096;
    int32_t speculate_k = 0;
    nibblx::SpeculateMode spec_mode = nibblx::SpeculateMode::NGRAM;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--model" && i + 1 < argc) model_path = argv[++i];
        else if (a == "--tokenizer" && i + 1 < argc) tok_path = argv[++i];
        else if (a == "--port" && i + 1 < argc) port = std::atoi(argv[++i]);
        else if (a == "--threads" && i + 1 < argc) threads = std::atoi(argv[++i]);
        else if (a == "--ctx" && i + 1 < argc) ctx_len = std::atoi(argv[++i]);
        else if (a == "--shortlist" && i + 1 < argc) shortlist_k = std::atoi(argv[++i]);
        else if (a == "--speculate" && i + 1 < argc) speculate_k = std::atoi(argv[++i]);
        else if (a == "--speculate-mode" && i + 1 < argc) spec_mode = parse_spec_mode(argv[++i]);
    }

    if (model_path.empty()) {
        std::fprintf(stderr, "Usage: %s --model <file.nblx> [--tokenizer <file.ntok>] [--port 8080] [--threads 4] [--speculate 4] [--speculate-mode hybrid]\n", argv[0]);
        return 1;
    }

    nibblx::BitNetModel model;
    model.load_nblx(model_path, ctx_len, threads);
    nibblx::NblxTokenizer tok;
    if (!tok_path.empty()) tok.load(tok_path);
    else tok.init_byte_fallback(model.config().vocab_size, model.config().bos_token_id, model.config().eos_token_id);

#if defined(_WIN32)
    WSADATA wsa{}; WSAStartup(MAKEWORD(2, 2), &wsa);
#endif
    sock_t server_fd = ::socket(AF_INET, SOCK_STREAM, 0);
    if (server_fd == NBLX_INVALID_SOCK) {
        std::perror("socket");
        return 1;
    }
    int opt = 1;
    ::setsockopt(server_fd, SOL_SOCKET, SO_REUSEADDR, reinterpret_cast<const char*>(&opt), sizeof(opt));

    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    addr.sin_port = htons(static_cast<uint16_t>(port));

    if (::bind(server_fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) < 0) {
        std::perror("bind");
        NBLX_CLOSE_SOCK(server_fd);
        return 1;
    }
    if (::listen(server_fd, 16) < 0) {
        std::perror("listen");
        NBLX_CLOSE_SOCK(server_fd);
        return 1;
    }

    std::printf("NIBBLX-Ternary v3.0 OpenAI-Compatible Server listening on http://127.0.0.1:%d\n", port);
    std::printf("Endpoints: GET /health | POST /v1/chat/completions\n");
    std::fflush(stdout);

    while (true) {
        sock_t cfd = ::accept(server_fd, nullptr, nullptr);
        if (cfd == NBLX_INVALID_SOCK) continue;

        std::string req;
        char buf[4096];
        std::ptrdiff_t n = ::recv(cfd, buf, sizeof(buf), 0);
        if (n > 0) req.assign(buf, static_cast<size_t>(n));

        if (req.rfind("GET /health", 0) == 0) {
            send_http(cfd, 200, "OK", "{\"status\":\"ok\",\"engine\":\"nibblx-ternary\",\"version\":\"2.1.0\"}");
        } else if (req.rfind("POST /v1/chat/completions", 0) == 0) {
            size_t body_pos = req.find("\r\n\r\n");
            std::string body = (body_pos != std::string::npos) ? req.substr(body_pos + 4) : "";
            std::string prompt = extract_last_content(body);
            int32_t max_toks = extract_int_field(body, "max_tokens", 128);
            if (max_toks <= 0 || max_toks > 2048) max_toks = 128;

            auto ids = encode_chat_server(tok, prompt);
            std::string reply;
            auto st = model.generate(ids, max_toks, shortlist_k > 0, shortlist_k > 0 ? shortlist_k : 4096,
                                     [&](int32_t tid) -> bool {
                                         if (tok.is_eos(tid)) return false;
                                         reply += tok.decode_token(tid);
                                         return true;
                                     },
                                     speculate_k, spec_mode, 1.10f);

            char json_buf[512];
            std::snprintf(json_buf, sizeof(json_buf),
                          "\"usage\":{\"prompt_tokens\":%d,\"completion_tokens\":%d,\"prefill_tok_s\":%.2f,\"decode_tok_s\":%.2f,\"spec_accepted\":%d,\"spec_drafted\":%d,\"peak_rss_mb\":%.1f}}",
                          st.prompt_tokens, st.generated_tokens, st.prefill_tok_s(), st.decode_tok_s(),
                          st.spec_accepted, st.spec_drafted, st.peak_rss_mb);

            std::string resp_json =
                "{\"id\":\"nibblx-v2.1\",\"object\":\"chat.completion\",\"model\":\"bitnet-b1.58-2B-4T\","
                "\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\",\"content\":\"" +
                json_escape(reply) + "\"},\"finish_reason\":\"stop\"}]," + std::string(json_buf);
            send_http(cfd, 200, "OK", resp_json);
        } else {
            send_http(cfd, 404, "Not Found", "{\"error\":\"not_found\"}");
        }
        NBLX_CLOSE_SOCK(cfd);
    }
    return 0;
}
