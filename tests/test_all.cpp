#include "nibblx/types.hpp"
#include "nibblx/nblx_format.hpp"
#include "nibblx/kernels.hpp"
#include "nibblx/math_ops.hpp"
#include "nibblx/kv_cache.hpp"
#include "nibblx/lm_head.hpp"
#include "nibblx/transformer.hpp"
#include "nibblx/tokenizer.hpp"
#include "nibblx/model.hpp"
#include "nibblx/c_api.h"

#include <iostream>
#include <fstream>
#include <vector>
#include <random>
#include <cmath>
#include <cstring>
#include <cassert>

using namespace nibblx;

namespace {

std::vector<int8_t> gen_ternary(int32_t rows, int32_t cols, float sparsity, uint32_t seed) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> dist(0.0f, 1.0f);
    std::vector<int8_t> w(static_cast<size_t>(rows) * cols);
    for (auto& v : w) {
        float u = dist(rng);
        if (u < sparsity) v = 0;
        else v = (dist(rng) < 0.5f) ? 1 : -1;
    }
    return w;
}

std::vector<int8_t> gen_activations(int32_t cols, float zero_frac, uint32_t seed) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> u01(0.0f, 1.0f);
    std::uniform_int_distribution<int> val_dist(-127, 127);
    std::vector<int8_t> x(cols);
    for (auto& v : x) {
        if (u01(rng) < zero_frac) v = 0;
        else v = static_cast<int8_t>(val_dist(rng));
    }
    return x;
}

std::vector<int32_t> naive_gemv(const std::vector<int8_t>& w, const std::vector<int8_t>& x, int32_t rows, int32_t cols) {
    std::vector<int32_t> y(rows, 0);
    for (int32_t r = 0; r < rows; ++r) {
        int32_t s = 0;
        for (int32_t c = 0; c < cols; ++c) {
            s += static_cast<int32_t>(w[static_cast<size_t>(r) * cols + c]) * static_cast<int32_t>(x[c]);
        }
        y[r] = s;
    }
    return y;
}

void test_pack_unpack_and_gemv(ISA best_isa) {
    std::cout << "[TEST 1 & 2] Pack/Unpack Round-Trip & Bit-Exact GEMV (Scalar vs " << isa_name(best_isa) << ", 1T & 4T)...\n";
    ThreadPool pool(4);

    struct Shape { int32_t r; int32_t c; float p; float act_z; };
    std::vector<Shape> shapes = {
        {64, 128, 0.40f, 0.0f},
        {77, 131, 0.55f, 0.3f},
        {256, 640, 0.70f, 0.7f},
        {320, 1024, 0.90f, 0.75f},
        {128, 2560, 0.42f, 0.0f},
        {96,  256,  0.00f, 0.0f},
        {64,  256,  1.00f, 0.0f}
    };

    int total_checks = 0;
    for (size_t si = 0; si < shapes.size(); ++si) {
        auto sh = shapes[si];
        auto w = gen_ternary(sh.r, sh.c, sh.p, 1000u + static_cast<uint32_t>(si));
        auto x = gen_activations(sh.c, sh.act_z, 2000u + static_cast<uint32_t>(si));

        std::vector<PackedMatrix> variants;
        variants.push_back(pack_i2_s_baseline(w.data(), sh.r, sh.c, 1.0f, "i2s"));
        variants.push_back(pack_tl2_aligned(w.data(), sh.r, sh.c, 1.0f, "tl2"));
        variants.push_back(pack_sherry_125(w.data(), sh.r, sh.c, 1.0f, "sherry125"));
        variants.push_back(pack_col_major_relu2(w.data(), sh.r, sh.c, 1.0f, "colmajor"));

        for (const auto& pm : variants) {
            auto unpacked = unpack_to_ternary(pm);
            if (pm.mode != PackMode::SHERRY_125) {
                if (unpacked != w) {
                    std::cerr << "FAIL: Lossless unpack mismatch for " << mode_name(pm.mode) << "\n";
                    std::exit(1);
                }
            }
            auto y_ref = naive_gemv(unpacked, x, sh.r, sh.c);

            AlignedBuffer<int8_t> x_pad(static_cast<size_t>(pm.padded_cols));
            std::memcpy(x_pad.data(), x.data(), static_cast<size_t>(sh.c));

            AlignedBuffer<int32_t> y_sc(static_cast<size_t>(sh.r));
            AlignedBuffer<int32_t> y_simd1(static_cast<size_t>(sh.r));
            AlignedBuffer<int32_t> y_simd4(static_cast<size_t>(sh.r));

            gemv_int32(pm, x_pad.data(), y_sc.data(), ISA::SCALAR, nullptr);
            gemv_int32(pm, x_pad.data(), y_simd1.data(), best_isa, nullptr);
            gemv_int32(pm, x_pad.data(), y_simd4.data(), best_isa, &pool);

            for (int32_t r = 0; r < sh.r; ++r) {
                if (y_sc[r] != y_ref[r] || y_simd1[r] != y_ref[r] || y_simd4[r] != y_ref[r]) {
                    std::cerr << "FAIL: Bit-exact GEMV mismatch in " << mode_name(pm.mode)
                              << " shape=" << sh.r << "x" << sh.c << " row=" << r
                              << " ref=" << y_ref[r] << " sc=" << y_sc[r]
                              << " simd1=" << y_simd1[r] << " simd4=" << y_simd4[r] << "\n";
                    std::exit(1);
                }
            }
            ++total_checks;
        }
    }
    std::cout << "  PASS (" << total_checks << " mode x shape combinations verified 100% bit-exact, 0-bit delta)\n";
}

void test_nblx_file_roundtrip(ISA best_isa) {
    std::cout << "[TEST 3] .nblx v1 Binary Container Save/Load Round-Trip...\n";
    auto w0 = gen_ternary(128, 256, 0.35f, 301);
    auto w1 = gen_ternary(128, 256, 0.70f, 302);
    auto w2 = gen_ternary(128, 384, 0.45f, 303);

    std::vector<PackedMatrix> orig;
    orig.push_back(pack_auto(w0.data(), 128, 256, 0.125f, "model.layers.0.self_attn.q_proj", false, 0.55f));
    orig.push_back(pack_auto(w1.data(), 128, 256, 0.250f, "model.layers.0.self_attn.o_proj", false, 0.55f));
    orig.push_back(pack_auto(w2.data(), 128, 384, 0.500f, "model.layers.0.mlp.down_proj", true, 0.55f));

    assert(orig[0].mode == PackMode::TL2_ALIGNED);
    assert(orig[1].mode == PackMode::SHERRY_125);
    assert(orig[2].mode == PackMode::COL_MAJOR_RELU2_SKIP);

    const std::string path = "test_roundtrip.nblx";
    save_nblx_file(path, orig);
    auto loaded = load_nblx_file(path);
    assert(loaded.size() == orig.size());

    for (size_t i = 0; i < orig.size(); ++i) {
        assert(loaded[i].name == orig[i].name);
        assert(loaded[i].mode == orig[i].mode);
        assert(unpack_to_ternary(loaded[i]) == unpack_to_ternary(orig[i]));
        auto x = gen_activations(orig[i].cols, 0.5f, 400u + static_cast<uint32_t>(i));
        AlignedBuffer<int8_t> x_pad(static_cast<size_t>(orig[i].padded_cols));
        std::memcpy(x_pad.data(), x.data(), static_cast<size_t>(orig[i].cols));
        AlignedBuffer<int32_t> y1(static_cast<size_t>(orig[i].rows));
        AlignedBuffer<int32_t> y2(static_cast<size_t>(orig[i].rows));
        gemv_int32(orig[i], x_pad.data(), y1.data(), best_isa, nullptr);
        gemv_int32(loaded[i], x_pad.data(), y2.data(), best_isa, nullptr);
        for (int32_t r = 0; r < orig[i].rows; ++r) assert(y1[r] == y2[r]);
    }
    std::remove(path.c_str());
    std::cout << "  PASS (TL2, SHERRY_125, COL_MAJOR round-trip + reloaded bit-exact GEMV verified)\n";
}

void test_hadamard_3bit_kv_cache() {
    std::cout << "[TEST 4] Hadamard 3-Bit KV Cache (FWHT Orthonormality, Sink/Recent Exactness, 3-Bit Accuracy)...\n";
    constexpr int32_t HD = 128, KVH = 5;
    std::mt19937 rng(777);
    std::normal_distribution<float> nd(0.0f, 1.0f);

    std::vector<float> v(HD), v_orig(HD);
    for (int i = 0; i < HD; ++i) v[i] = v_orig[i] = nd(rng);
    fwht_orthonormal(v.data(), HD);
    fwht_orthonormal(v.data(), HD);
    float max_err = 0.0f;
    for (int i = 0; i < HD; ++i) max_err = std::max(max_err, std::fabs(v[i] - v_orig[i]));
    assert(max_err < 1e-5f);

    Hadamard3BitKVCache cache(KVH, HD, 256, 4, 64);
    std::vector<std::vector<float>> all_k(100), all_v(100);
    for (int t = 0; t < 100; ++t) {
        all_k[t].resize(KVH * HD);
        all_v[t].resize(KVH * HD);
        for (int i = 0; i < KVH * HD; ++i) { all_k[t][i] = nd(rng); all_v[t][i] = nd(rng); }
        all_k[t][0] = 15.0f;
        cache.append(all_k[t].data(), all_v[t].data());
    }
    std::vector<float> out_k(HD), out_v(HD);
    for (int t : {0, 1, 2, 3, 36, 99}) {
        cache.get_kv(t, 0, out_k.data(), out_v.data());
        for (int d = 0; d < HD; ++d) assert(out_k[d] == all_k[t][d] && out_v[d] == all_v[t][d]);
    }
    double cos_sum = 0.0; int cos_cnt = 0;
    for (int t = 4; t < 36; ++t) {
        for (int h = 0; h < KVH; ++h) {
            cache.get_kv(t, h, out_k.data(), out_v.data());
            const float* ref = all_k[t].data() + h * HD;
            double dot = 0, n1 = 0, n2 = 0;
            for (int d = 0; d < HD; ++d) { dot += ref[d]*out_k[d]; n1 += ref[d]*ref[d]; n2 += out_k[d]*out_k[d]; }
            cos_sum += dot / (std::sqrt(n1) * std::sqrt(n2));
            ++cos_cnt;
        }
    }
    double avg_cos = cos_sum / cos_cnt;
    assert(avg_cos > 0.97);
    std::cout << "  PASS (FWHT max_err=" << max_err << ", Sink/Recent=0.0 err, 3-bit Middle avg cosine=" << avg_cos << ")\n";
}

void test_shortlist_lm_head(ISA best_isa) {
    std::cout << "[TEST 5] 2-Stage Coarse-to-Fine Shortlist LM Head (Top-1 Recall & Exact Q4_0 Match)...\n";
    constexpr int32_t V = 4096, D = 256;
    std::mt19937 rng(4242);
    std::normal_distribution<float> nd(0.0f, 0.2f);
    std::vector<float> w_fp(static_cast<size_t>(V) * D);
    for (auto& v : w_fp) v = nd(rng);

    std::vector<float> x(D);
    for (int i = 0; i < D; ++i) x[i] = nd(rng);
    const int32_t target_tok = 1777;
    for (int i = 0; i < D; ++i) w_fp[static_cast<size_t>(target_tok) * D + i] = x[i] * 2.0f + nd(rng) * 0.05f;

    ShortlistLMHead head;
    head.init_from_fp32(w_fp.data(), V, D);

    ThreadPool pool(4);
    std::vector<float> exact_logits(V);
    head.forward_exact_q4(x.data(), exact_logits.data(), best_isa, &pool);

    int32_t exact_best = 0;
    for (int32_t v = 1; v < V; ++v) {
        if (exact_logits[v] > exact_logits[exact_best]) exact_best = v;
    }

    auto res = head.forward_shortlist(x.data(), 128, best_isa, &pool);
    assert(exact_best == target_tok);
    assert(res.best_token == exact_best);
    assert(std::fabs(res.best_logit - exact_logits[exact_best]) < 1e-4f);
    std::cout << "  PASS (Shortlist Top-1=" << res.best_token << " matches Exact Q4_0 Top-1=" << exact_best
              << ", logit=" << res.best_logit << ")\n";
}

void test_end_to_end_bitnet_layer(ISA best_isa) {
    std::cout << "[TEST 6] End-to-End BitNet b1.58 Transformer Layer (SIMD 4T vs Scalar 1T Bit-Exactness)...\n";
    BitNetConfig cfg;
    cfg.hidden_size = 256; cfg.intermediate_size = 640;
    cfg.num_heads = 4; cfg.num_kv_heads = 2; cfg.head_dim = 64; cfg.max_seq_len = 128;

    BitNetLayerWeights w;
    w.cfg = cfg;
    w.input_layernorm.resize(cfg.hidden_size);
    w.attn_sub_norm.resize(cfg.hidden_size);
    w.post_attention_layernorm.resize(cfg.hidden_size);
    w.ffn_sub_norm.resize(cfg.intermediate_size);
    for (int i = 0; i < cfg.hidden_size; ++i) w.input_layernorm[i] = w.attn_sub_norm[i] = w.post_attention_layernorm[i] = 1.0f;
    for (int i = 0; i < cfg.intermediate_size; ++i) w.ffn_sub_norm[i] = 1.0f;

    auto mk = [&](int r, int c, float p, uint32_t seed, bool is_down) {
        auto raw = gen_ternary(r, c, p, seed);
        return pack_auto(raw.data(), r, c, 0.05f, "w", is_down, 0.55f);
    };
    const int32_t kv_dim = cfg.num_kv_heads * cfg.head_dim;
    w.q_proj    = mk(cfg.hidden_size, cfg.hidden_size, 0.40f, 501, false);
    w.k_proj    = mk(kv_dim,          cfg.hidden_size, 0.65f, 502, false);
    w.v_proj    = mk(kv_dim,          cfg.hidden_size, 0.42f, 503, false);
    w.o_proj    = mk(cfg.hidden_size, cfg.hidden_size, 0.60f, 504, false);
    w.gate_proj = mk(cfg.intermediate_size, cfg.hidden_size, 0.42f, 505, false);
    w.up_proj   = mk(cfg.intermediate_size, cfg.hidden_size, 0.42f, 506, false);
    w.down_proj = mk(cfg.hidden_size, cfg.intermediate_size, 0.45f, 507, true);

    Hadamard3BitKVCache kv_sc(cfg.num_kv_heads, cfg.head_dim, cfg.max_seq_len, 4, 16);
    Hadamard3BitKVCache kv_simd(cfg.num_kv_heads, cfg.head_dim, cfg.max_seq_len, 4, 16);
    BitNetLayerScratch sc_buf(cfg), simd_buf(cfg);
    ThreadPool pool(4);

    std::mt19937 rng(999);
    std::normal_distribution<float> nd(0.0f, 0.5f);
    AlignedBuffer<float> x_in(cfg.hidden_size), out_sc(cfg.hidden_size), out_simd(cfg.hidden_size);

    for (int pos = 0; pos < 30; ++pos) {
        for (int i = 0; i < cfg.hidden_size; ++i) x_in[i] = nd(rng);
        bitnet_layer_forward(w, kv_sc,   sc_buf,   x_in.data(), out_sc.data(),   pos, ISA::SCALAR, nullptr);
        bitnet_layer_forward(w, kv_simd, simd_buf, x_in.data(), out_simd.data(), pos, best_isa,    &pool);
        if (std::memcmp(out_sc.data(), out_simd.data(), static_cast<size_t>(cfg.hidden_size) * sizeof(float)) != 0) {
            std::cerr << "FAIL: BitNet layer mismatch at pos=" << pos << "\n";
            std::exit(1);
        }
    }
    std::cout << "  PASS (30 decode steps across TL2 + SHERRY_125 + Mode 2 + 3-bit KV: 0-bit / 0-ULP delta!)\n";
}

void test_tokenizer_and_multilayer_model() {
    std::cout << "[TEST 7] v1.1 BPE Tokenizer (.ntok) + Multi-Layer BitNetModel Loader & Deterministic Generation...\n";

    // 7a. Write a tiny .ntok v1 file with a BPE merge ("H"+"i" -> 256) and test round-trip
    const std::string ntok_path = "test_v11.ntok";
    {
        std::ofstream ofs(ntok_path, std::ios::binary);
        uint32_t magic = NblxTokenizer::NTOK_MAGIC, ver = NblxTokenizer::NTOK_VERSION, vocab = 257, nmerges = 1;
        int32_t bos = 1, eos = 2, eot = -1;
        ofs.write(reinterpret_cast<const char*>(&magic), 4);
        ofs.write(reinterpret_cast<const char*>(&ver), 4);
        ofs.write(reinterpret_cast<const char*>(&vocab), 4);
        ofs.write(reinterpret_cast<const char*>(&nmerges), 4);
        ofs.write(reinterpret_cast<const char*>(&bos), 4);
        ofs.write(reinterpret_cast<const char*>(&eos), 4);
        ofs.write(reinterpret_cast<const char*>(&eot), 4);
        for (int i = 0; i < 256; ++i) {
            uint16_t len = 1;
            char c = static_cast<char>(i);
            ofs.write(reinterpret_cast<const char*>(&len), 2);
            ofs.write(&c, 1);
        }
        uint16_t len2 = 2;
        ofs.write(reinterpret_cast<const char*>(&len2), 2);
        ofs.write("Hi", 2);
        int32_t a = 'H', b = 'i', m = 256;
        ofs.write(reinterpret_cast<const char*>(&a), 4);
        ofs.write(reinterpret_cast<const char*>(&b), 4);
        ofs.write(reinterpret_cast<const char*>(&m), 4);
    }

    NblxTokenizer tok;
    tok.load(ntok_path);
    auto ids = tok.encode("Hi!", true);
    assert(ids.size() == 3);
    assert(ids[0] == 1 && ids[1] == 256 && ids[2] == static_cast<int32_t>('!'));
    assert(tok.decode(ids) == "Hi!");
    std::remove(ntok_path.c_str());

    // 7b. Build a 2-layer .nblx with FP32_RAW norms and Q4_0_EMBED and verify deterministic generation
    const int32_t H = 128, I = 320, KV = 64;
    std::vector<PackedMatrix> tensors;
    auto mk_norm = [](const std::string& name, int32_t n) {
        PackedMatrix pm;
        pm.name = name; pm.rows = n; pm.cols = 1; pm.padded_rows = n; pm.padded_cols = 1;
        pm.mode = PackMode::FP32_RAW; pm.weight_scale = 1.0f;
        pm.data.resize(static_cast<size_t>(n) * sizeof(float));
        std::vector<float> ones(static_cast<size_t>(n), 1.0f);
        std::memcpy(pm.data.data(), ones.data(), pm.data.size());
        return pm;
    };
    for (int l = 0; l < 2; ++l) {
        std::string p = "model.layers." + std::to_string(l);
        auto add_t = [&](const std::string& suf, int r, int c, float sp, uint32_t s, bool down) {
            auto w = gen_ternary(r, c, sp, s);
            tensors.push_back(pack_auto(w.data(), r, c, 0.05f, p + suf, down, 0.55f));
        };
        add_t(".self_attn.q_proj.weight", H, H, 0.42f, 600u + l * 10u + 1u, false);
        add_t(".self_attn.k_proj.weight", KV, H, 0.65f, 600u + l * 10u + 2u, false);
        add_t(".self_attn.v_proj.weight", KV, H, 0.42f, 600u + l * 10u + 3u, false);
        add_t(".self_attn.o_proj.weight", H, H, 0.62f, 600u + l * 10u + 4u, false);
        add_t(".mlp.gate_proj.weight",    I, H, 0.42f, 600u + l * 10u + 5u, false);
        add_t(".mlp.up_proj.weight",      I, H, 0.42f, 600u + l * 10u + 6u, false);
        add_t(".mlp.down_proj.weight",    H, I, 0.45f, 600u + l * 10u + 7u, true);
        tensors.push_back(mk_norm(p + ".input_layernorm.weight", H));
        tensors.push_back(mk_norm(p + ".attn_sub_norm.weight", H));
        tensors.push_back(mk_norm(p + ".post_attention_layernorm.weight", H));
        tensors.push_back(mk_norm(p + ".ffn_sub_norm.weight", I));
    }
    tensors.push_back(mk_norm("model.norm.weight", H));

    const std::string model_path = "test_v11_model.nblx";
    save_nblx_file(model_path, tensors);

    BitNetModel model;
    model.load_nblx(model_path, 128, 2);
    assert(model.config().num_layers == 2);

    std::vector<int32_t> out1, out2;
    auto st1 = model.generate({1, 72, 105}, 8, true, 64, [&](int32_t t) { out1.push_back(t); return true; });
    auto st2 = model.generate({1, 72, 105}, 8, true, 64, [&](int32_t t) { out2.push_back(t); return true; });
    assert(out1.size() == 8 && out1 == out2);
    assert(st1.generated_tokens == 8 && st2.generated_tokens == 8);
    assert(st1.peak_rss_mb >= 0.0);
    std::remove(model_path.c_str());

    std::cout << "  PASS (BPE .ntok encode/decode + 2-layer BitNetModel deterministic 8-token decode verified)\n";
}


void test_v2_fused_batched_speculative_and_capi(ISA best_isa) {
    std::cout << "[TEST 8] v2.0 Fused QKV/GateUp + Vec-LUT Batched GEMM + Lossless Speculative Decode + C-ABI...\n";
    ThreadPool pool(4);

    // 8a. Verify linear_forward_fused3 & linear_forward_fused2 match unfused linear_forward bit-for-bit!
    auto wq_raw = gen_ternary(128, 256, 0.40f, 801);
    auto wk_raw = gen_ternary(64,  256, 0.65f, 802);
    auto wv_raw = gen_ternary(64,  256, 0.42f, 803);
    auto wq = pack_auto(wq_raw.data(), 128, 256, 0.05f, "q", false, 0.55f);
    auto wk = pack_auto(wk_raw.data(), 64,  256, 0.05f, "k", false, 0.55f);
    auto wv = pack_auto(wv_raw.data(), 64,  256, 0.05f, "v", false, 0.55f);

    std::mt19937 rng(888);
    std::normal_distribution<float> nd(0.0f, 0.5f);
    AlignedBuffer<float> x0(256), x1(256), x2(256), x3(256);
    for (int i = 0; i < 256; ++i) { x0[i] = nd(rng); x1[i] = nd(rng); x2[i] = nd(rng); x3[i] = nd(rng); }

    AlignedBuffer<float> yq_ref(128), yk_ref(64), yv_ref(64);
    AlignedBuffer<float> yq_f(128),   yk_f(64),   yv_f(64);
    linear_forward(wq, x0.data(), yq_ref.data(), best_isa, &pool);
    linear_forward(wk, x0.data(), yk_ref.data(), best_isa, &pool);
    linear_forward(wv, x0.data(), yv_ref.data(), best_isa, &pool);
    linear_forward_fused3(wq, yq_f.data(), wk, yk_f.data(), wv, yv_f.data(), x0.data(), best_isa, &pool);
    assert(std::memcmp(yq_ref.data(), yq_f.data(), 128 * sizeof(float)) == 0);
    assert(std::memcmp(yk_ref.data(), yk_f.data(),  64 * sizeof(float)) == 0);
    assert(std::memcmp(yv_ref.data(), yv_f.data(),  64 * sizeof(float)) == 0);

    // 8b. Verify Vec-LUT AND Mode 2 COL_MAJOR_RELU2_SKIP micro-batched linear_forward_batch (B=4) match single-token bit-for-bit!
    const float* xs[4] = {x0.data(), x1.data(), x2.data(), x3.data()};
    AlignedBuffer<float> yb0(128), yb1(128), yb2(128), yb3(128);
    float* ybs[4] = {yb0.data(), yb1.data(), yb2.data(), yb3.data()};
    linear_forward_batch(wq, xs, ybs, 4, best_isa, &pool);
    for (int b = 0; b < 4; ++b) {
        AlignedBuffer<float> yr(128);
        linear_forward(wq, xs[b], yr.data(), best_isa, &pool);
        assert(std::memcmp(yr.data(), ybs[b], 128 * sizeof(float)) == 0);
    }

    // Mode 2 COL_MAJOR_RELU2_SKIP batched test (sparse activations with zeros)
    auto wdown_raw = gen_ternary(128, 256, 0.45f, 804);
    auto wdown = pack_auto(wdown_raw.data(), 128, 256, 0.05f, "down", true, 0.55f);
    assert(wdown.mode == PackMode::COL_MAJOR_RELU2_SKIP);
    AlignedBuffer<float> sx0(256), sx1(256), sx2(256), sx3(256);
    for (int i = 0; i < 256; ++i) {
        sx0[i] = (i % 5 == 0) ? x0[i] : 0.0f;
        sx1[i] = (i % 4 == 0) ? x1[i] : 0.0f;
        sx2[i] = (i % 7 == 0) ? x2[i] : 0.0f;
        sx3[i] = (i % 3 == 0) ? x3[i] : 0.0f;
    }
    const float* sxs[4] = {sx0.data(), sx1.data(), sx2.data(), sx3.data()};
    linear_forward_batch(wdown, sxs, ybs, 4, best_isa, &pool);
    for (int b = 0; b < 4; ++b) {
        AlignedBuffer<float> yr(128);
        linear_forward(wdown, sxs[b], yr.data(), best_isa, &pool);
        assert(std::memcmp(yr.data(), ybs[b], 128 * sizeof(float)) == 0);
    }

    // 8c. Verify Lossless Speculative Decoding (speculate=4) produces EXACT same tokens as standard decode (speculate=0) + C-ABI!
    const int32_t H = 128, I = 320, KV = 64;
    std::vector<PackedMatrix> tensors;
    auto mk_norm = [](const std::string& name, int32_t n) {
        PackedMatrix pm;
        pm.name = name; pm.rows = n; pm.cols = 1; pm.padded_rows = n; pm.padded_cols = 1;
        pm.mode = PackMode::FP32_RAW; pm.weight_scale = 1.0f;
        pm.data.resize(static_cast<size_t>(n) * sizeof(float));
        std::vector<float> ones(static_cast<size_t>(n), 1.0f);
        std::memcpy(pm.data.data(), ones.data(), pm.data.size());
        return pm;
    };
    for (int l = 0; l < 2; ++l) {
        std::string p = "model.layers." + std::to_string(l);
        auto add_t = [&](const std::string& suf, int r, int c, float sp, uint32_t s, bool down) {
            auto w = gen_ternary(r, c, sp, s);
            tensors.push_back(pack_auto(w.data(), r, c, 0.05f, p + suf, down, 0.55f));
        };
        add_t(".self_attn.q_proj.weight", H, H, 0.42f, 700u + l * 10u + 1u, false);
        add_t(".self_attn.k_proj.weight", KV, H, 0.65f, 700u + l * 10u + 2u, false);
        add_t(".self_attn.v_proj.weight", KV, H, 0.42f, 700u + l * 10u + 3u, false);
        add_t(".self_attn.o_proj.weight", H, H, 0.62f, 700u + l * 10u + 4u, false);
        add_t(".mlp.gate_proj.weight",    I, H, 0.42f, 700u + l * 10u + 5u, false);
        add_t(".mlp.up_proj.weight",      I, H, 0.42f, 700u + l * 10u + 6u, false);
        add_t(".mlp.down_proj.weight",    H, I, 0.45f, 700u + l * 10u + 7u, true);
        tensors.push_back(mk_norm(p + ".input_layernorm.weight", H));
        tensors.push_back(mk_norm(p + ".attn_sub_norm.weight", H));
        tensors.push_back(mk_norm(p + ".post_attention_layernorm.weight", H));
        tensors.push_back(mk_norm(p + ".ffn_sub_norm.weight", I));
    }
    tensors.push_back(mk_norm("model.norm.weight", H));

    const std::string model_path = "test_v20_spec.nblx";
    save_nblx_file(model_path, tensors);

    BitNetModel m;
    m.load_nblx(model_path, 128, 2);
    std::vector<int32_t> prompt = {1, 65, 66, 67, 65, 66, 67, 65, 66};
    std::vector<int32_t> out_std, out_ng, out_ee, out_hyb;
    m.generate(prompt, 16, true, 64, [&](int32_t t) { out_std.push_back(t); return true; }, 0, SpeculateMode::OFF);
    auto st_ng  = m.generate(prompt, 16, true, 64, [&](int32_t t) { out_ng.push_back(t);  return true; }, 4, SpeculateMode::NGRAM);
    auto st_ee  = m.generate(prompt, 16, true, 64, [&](int32_t t) { out_ee.push_back(t);  return true; }, 4, SpeculateMode::EARLY_EXIT);
    auto st_spec = m.generate(prompt, 16, true, 64, [&](int32_t t) { out_hyb.push_back(t); return true; }, 4, SpeculateMode::HYBRID);
    assert(out_std.size() == 16 && out_std == out_ng && out_std == out_ee && out_std == out_hyb);
    std::vector<int32_t> out_rp, out_samp;
    m.generate(prompt, 16, true, 64, [&](int32_t t) { out_rp.push_back(t); return true; }, 0, SpeculateMode::OFF, 1.15f);
    m.generate(prompt, 16, true, 64, [&](int32_t t) { out_samp.push_back(t); return true; }, 0, SpeculateMode::OFF, 1.10f, 0.7f, 0.9f, 123u);
    assert(out_rp.size() == 16 && out_samp.size() == 16);
    auto acc_rep = m.verify_shortlist_accuracy(prompt, 8, 256);
    assert(acc_rep.steps == 8 && acc_rep.top1_matches == 8);
    (void)st_ng; (void)st_ee;

    // 8d. Dynamic Paged KV Cache growth + wrap-safe truncate test
    Hadamard3BitKVCache paged_kv(2, 64, 1024);
    assert(paged_kv.capacity() == 256);
    AlignedBuffer<float> tk(128), tv(128), rk(64), rv(64);
    for (int i = 0; i < 128; ++i) { tk[i] = 0.01f * static_cast<float>(i); tv[i] = -0.01f * static_cast<float>(i); }
    for (int t = 0; t < 300; ++t) paged_kv.append(tk.data(), tv.data());
    assert(paged_kv.seq_len() == 300 && paged_kv.capacity() >= 300);
    paged_kv.truncate(200);
    assert(paged_kv.seq_len() == 200);
    paged_kv.get_kv(199, 0, rk.data(), rv.data());

    // 8e. C-ABI round-trip test
    assert(std::strcmp(nibblx_version(), "3.0.0") == 0);
    nibblx_engine_t* eng = nibblx_engine_create(model_path.c_str(), nullptr, 128, 2);
    assert(eng != nullptr);
    char out_buf[256] = {};
    nibblx_gen_metrics_t met{};
    int32_t nbytes = nibblx_engine_generate(eng, "ABCABC", 8, 0, 64, 4, out_buf, sizeof(out_buf), &met);
    assert(nbytes >= 0 && met.generated_tokens > 0);
    nibblx_engine_destroy(eng);
    std::remove(model_path.c_str());

    std::cout << "  PASS (Fused3 + Batched B=4: 0-bit delta | Speculative K=4: 100% exact match ("
              << st_spec.spec_accepted << "/" << st_spec.spec_drafted << " accepted) | Mode2-Batch + Paged-KV + Hybrid-EE + AVX512-LM + Temp/TopP + AccAudit + C-ABI v3.0 OK!)\n";
}

} // namespace

int main() {
    auto cpu = detect_cpu_features();
    std::cout << "=== NIBBLX-Ternary v3.0 Unit Test Suite ===\n";
    std::cout << "Detected CPU: " << cpu.num_cores << " cores, Best ISA: " << isa_name(cpu.best_isa) << "\n\n";

    test_pack_unpack_and_gemv(cpu.best_isa);
    test_nblx_file_roundtrip(cpu.best_isa);
    test_hadamard_3bit_kv_cache();
    test_shortlist_lm_head(cpu.best_isa);
    test_end_to_end_bitnet_layer(cpu.best_isa);
    test_tokenizer_and_multilayer_model();
    test_v2_fused_batched_speculative_and_capi(cpu.best_isa);

    std::cout << "\nALL 8 UNIT TESTS PASSED 100%!\n";
    return 0;
}
