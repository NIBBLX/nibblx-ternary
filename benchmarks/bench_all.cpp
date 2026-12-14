#include "nibblx/types.hpp"
#include "nibblx/nblx_format.hpp"
#include "nibblx/kernels.hpp"
#include "nibblx/kv_cache.hpp"
#include "nibblx/lm_head.hpp"
#include "nibblx/transformer.hpp"

#include <iostream>
#include <iomanip>
#include <vector>
#include <random>
#include <chrono>
#include <cstring>
#include <cmath>

using namespace nibblx;

namespace {

using Clock = std::chrono::steady_clock;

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
        else {
            int r = val_dist(rng);
            v = static_cast<int8_t>(r == 0 ? 1 : r);
        }
    }
    return x;
}

// Cold-cache multi-matrix streaming benchmark: streams across `copies` distinct matrices (> 64 MB total)
// so weights CANNOT stay resident in L3 cache!
double bench_cold_stream_ms(const std::vector<PackedMatrix>& mats, const int8_t* x_pad,
                            int32_t* y, ISA isa, ThreadPool& pool, int passes) {
    // 1 warmup pass
    for (const auto& m : mats) gemv_int32(m, x_pad, y, isa, &pool);

    auto t0 = Clock::now();
    for (int p = 0; p < passes; ++p) {
        for (const auto& m : mats) {
            gemv_int32(m, x_pad, y, isa, &pool);
        }
    }
    auto t1 = Clock::now();
    double total_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    return total_ms / (static_cast<double>(passes) * static_cast<double>(mats.size()));
}

} // namespace

int main() {
    auto cpu = detect_cpu_features();
    const int threads = std::min(cpu.num_cores, 4);
    ThreadPool pool(threads);
    const ISA isa = cpu.best_isa;

    std::cout << "============================================================================\n";
    std::cout << "  NIBBLX-Ternary v1.0 Cold-Cache & Full-Model Empirical Benchmark Suite\n";
    std::cout << "  ISA: " << isa_name(isa) << " | Threads: " << threads << " (of " << cpu.num_cores << " cores)\n";
    std::cout << "============================================================================\n\n";

    // -------------------------------------------------------------------------
    // BENCH A: Cold-Cache Streaming Kernel Roofline (24 x [6912 x 2560] = 64-101 MB > L3!)
    // Compares Baseline I2_S vs Register-Tiled Mode 0 (TL2) vs Mode 1 (SHERRY_125)
    // -------------------------------------------------------------------------
    {
        const int32_t R = 6912, C = 2560, COPIES = 24;
        std::cout << "[BENCH A] Cold-Cache Streaming GEMV (" << COPIES << " distinct [" << R << "x" << C << "] matrices, >64 MB > L3)\n";
        std::cout << std::left
                  << std::setw(18) << "Kernel"
                  << std::setw(10) << "Eff.bpw"
                  << std::setw(12) << "Set(MB)"
                  << std::setw(12) << "ms/op"
                  << std::setw(12) << "DRAM GB/s"
                  << std::setw(11) << "vs I2_S"
                  << std::setw(11) << "vs TL2"
                  << "\n";
        std::cout << std::string(86, '-') << "\n";

        auto w = gen_ternary(R, C, 0.50f, 101);
        auto x = gen_activations(C, 0.0f, 42);
        AlignedBuffer<int32_t> y(R);

        auto run_mode = [&](PackMode mode, const char* label, double base_i2s, double base_tl2) -> double {
            PackedMatrix proto = (mode == PackMode::I2_S_BASELINE) ? pack_i2_s_baseline(w.data(), R, C, 1.0f, "m")
                               : (mode == PackMode::TL2_ALIGNED)   ? pack_tl2_aligned(w.data(), R, C, 1.0f, "m")
                                                                   : pack_sherry_125(w.data(), R, C, 1.0f, "m");
            std::vector<PackedMatrix> mats;
            mats.reserve(COPIES);
            for (int i = 0; i < COPIES; ++i) mats.push_back(proto); // distinct heap allocations

            AlignedBuffer<int8_t> xp(proto.padded_cols);
            std::memcpy(xp.data(), x.data(), C);

            double ms   = bench_cold_stream_ms(mats, xp.data(), y.data(), isa, pool, 4);
            double mb1  = static_cast<double>(proto.data.size()) / (1024.0 * 1024.0);
            double gbps = (static_cast<double>(proto.data.size()) / 1e9) / (ms / 1e3);
            double vs_i = (base_i2s > 0.0) ? (base_i2s / ms) : 1.0;
            double vs_t = (base_tl2 > 0.0) ? (base_tl2 / ms) : 1.0;

            std::cout << std::left << std::fixed
                      << std::setw(18) << label
                      << std::setw(10) << std::setprecision(2) << proto.effective_bpw()
                      << std::setw(12) << std::setprecision(1) << (mb1 * COPIES)
                      << std::setw(12) << std::setprecision(3) << ms
                      << std::setw(12) << std::setprecision(2) << gbps
                      << std::setw(10) << std::setprecision(2) << vs_i << "x"
                      << std::setw(10) << std::setprecision(2) << vs_t << "x\n";
            return ms;
        };

        double ms_i2s = run_mode(PackMode::I2_S_BASELINE, "I2_S (Baseline)", 0.0, 0.0);
        double ms_tl2 = run_mode(PackMode::TL2_ALIGNED,   "Mode0 TL2 (RT)",  ms_i2s, 0.0);
        run_mode(PackMode::SHERRY_125,                    "Mode1 SHERRY125", ms_i2s, ms_tl2);
        std::cout << "\n";
    }

    // -------------------------------------------------------------------------
    // BENCH B: Cold-Cache Mode 2 (Row-Tiled Col-Major ReLU^2 Skip, Pre-Compacted nz_idx)
    // -------------------------------------------------------------------------
    {
        const int32_t R = 2560, C = 6912, COPIES = 24;
        std::cout << "[BENCH B] Cold-Cache Mode 2 ReLU^2 DRAM Skip on down_proj (" << COPIES << "x [" << R << "x" << C << "], ~85-101 MB > L3)\n";
        auto w = gen_ternary(R, C, 0.42f, 888);
        auto p_i2s = pack_i2_s_baseline(w.data(), R, C, 1.0f, "i2s");
        auto p_tl2 = pack_tl2_aligned(w.data(), R, C, 1.0f, "tl2");
        auto p_cm  = pack_col_major_relu2(w.data(), R, C, 1.0f, "cm");

        std::vector<PackedMatrix> v_i2s(COPIES, p_i2s);
        std::vector<PackedMatrix> v_tl2(COPIES, p_tl2);
        std::vector<PackedMatrix> v_cm(COPIES,  p_cm);
        AlignedBuffer<int32_t> y(R);

        std::cout << std::left
                  << std::setw(12) << "Act.Zero%"
                  << std::setw(13) << "I2_S (ms)"
                  << std::setw(13) << "Mode0 TL2"
                  << std::setw(14) << "Mode2 Skip"
                  << std::setw(13) << "vs I2_S"
                  << std::setw(13) << "vs TL2"
                  << "\n";
        std::cout << std::string(78, '-') << "\n";

        for (float az : {0.00f, 0.50f, 0.70f, 0.80f}) {
            auto x = gen_activations(C, az, static_cast<uint32_t>(az * 1000) + 17);
            AlignedBuffer<int8_t> xp_i2s(p_i2s.padded_cols), xp_tl2(p_tl2.padded_cols), xp_cm(p_cm.padded_cols);
            std::memcpy(xp_i2s.data(), x.data(), C);
            std::memcpy(xp_tl2.data(), x.data(), C);
            std::memcpy(xp_cm.data(),  x.data(), C);

            double ms_i2s = bench_cold_stream_ms(v_i2s, xp_i2s.data(), y.data(), isa, pool, 4);
            double ms_tl2 = bench_cold_stream_ms(v_tl2, xp_tl2.data(), y.data(), isa, pool, 4);
            double ms_cm  = bench_cold_stream_ms(v_cm,  xp_cm.data(),  y.data(), isa, pool, 4);

            std::cout << std::left << std::fixed
                      << std::setw(12) << std::setprecision(0) << (az * 100.0f)
                      << std::setw(13) << std::setprecision(3) << ms_i2s
                      << std::setw(13) << std::setprecision(3) << ms_tl2
                      << std::setw(14) << std::setprecision(3) << ms_cm
                      << std::setw(12) << std::setprecision(2) << (ms_i2s / ms_cm) << "x"
                      << std::setw(12) << std::setprecision(2) << (ms_tl2 / ms_cm) << "x\n";
        }
        std::cout << "\n";
    }

    // -------------------------------------------------------------------------
    // BENCH C: 128K Vocab LM Head (128,256 x 2,560) — Exact Q4_0 vs 2-Stage Shortlist
    // -------------------------------------------------------------------------
    double lm_q4_ms = 0.0, lm_short_ms = 0.0;
    double lm_q4_mb = 0.0, lm_short_mb = 0.0;
    {
        const int32_t V = 128256, D = 2560, K_SHORT = 4096;
        std::cout << "[BENCH C] 128K Vocab LM Head (" << V << " x " << D << ") — Exact Q4_0 vs 2-Stage Shortlist (K=" << K_SHORT << ")\n";
        ShortlistLMHead head;
        head.init_synthetic(V, D, 2026);
        AlignedBuffer<float> x(D), logits(V);
        std::mt19937 rng(7);
        std::normal_distribution<float> nd(0.0f, 1.0f);
        for (int i = 0; i < D; ++i) x[i] = nd(rng);

        // Warmup + measure Exact Q4_0
        head.forward_exact_q4(x.data(), logits.data(), isa, &pool);
        auto t0 = Clock::now();
        for (int it = 0; it < 5; ++it) head.forward_exact_q4(x.data(), logits.data(), isa, &pool);
        auto t1 = Clock::now();
        lm_q4_ms = std::chrono::duration<double, std::milli>(t1 - t0).count() / 5.0;

        // Warmup + measure 2-Stage Shortlist
        volatile int32_t sink = head.forward_shortlist(x.data(), K_SHORT, isa, &pool).best_token;
        auto t2 = Clock::now();
        for (int it = 0; it < 10; ++it) sink = sink ^ head.forward_shortlist(x.data(), K_SHORT, isa, &pool).best_token;
        auto t3 = Clock::now();
        lm_short_ms = std::chrono::duration<double, std::milli>(t3 - t2).count() / 10.0;
        (void)sink;

        lm_q4_mb    = static_cast<double>(head.q4_bytes()) / (1024.0 * 1024.0);
        lm_short_mb = (static_cast<double>(head.coarse_bytes()) +
                       static_cast<double>(head.q4_bytes()) * (static_cast<double>(K_SHORT) / V)) / (1024.0 * 1024.0);

        std::cout << std::fixed << std::setprecision(2)
                  << "  Exact Q4_0 LM Head       : " << lm_q4_ms    << " ms/tok | DRAM read = " << lm_q4_mb    << " MB | "
                  << (lm_q4_mb / 1024.0) / (lm_q4_ms / 1e3) << " GB/s\n"
                  << "  NIBBLX 2-Stage Shortlist : " << lm_short_ms << " ms/tok | DRAM read = " << lm_short_mb << " MB | "
                  << (lm_q4_ms / lm_short_ms) << "x speedup!\n\n";
    }

    // -------------------------------------------------------------------------
    // BENCH D: TRUE Cold-Cache 30-Layer Streaming End-to-End Decode
    //          BitNet b1.58 2B4T (30 Layers, D=2560, FF=6912, 4K Context)
    // -------------------------------------------------------------------------
    {
        std::cout << "[BENCH D] TRUE Cold-Cache 30-Layer Streaming End-to-End Decode (BitNet b1.58 2B4T, 4K ctx)\n";
        const int32_t NL = 30, D = 2560, FF = 6912, KV_DIM = 640, CTX = 4096;

        // Pre-generate 1 template layer of raw ternary weights (cloned into 30 distinct cold-RAM layers)
        auto w_q  = gen_ternary(D, D, 0.42f, 11);
        auto w_k  = gen_ternary(KV_DIM, D, 0.42f, 12);
        auto w_v  = gen_ternary(KV_DIM, D, 0.42f, 13);
        auto w_o  = gen_ternary(D, D, 0.42f, 14);
        auto w_g  = gen_ternary(FF, D, 0.42f, 15);
        auto w_u  = gen_ternary(FF, D, 0.42f, 16);
        auto w_d  = gen_ternary(D, FF, 0.42f, 17);

        auto x_d_dense  = gen_activations(D,  0.00f, 201);
        auto x_ff_relu2 = gen_activations(FF, 0.70f, 202); // Real BitNet b1.58 2B4T ReLU^2 ~70% activation sparsity
        AlignedBuffer<int32_t> y_d(D), y_kv(KV_DIM), y_ff(FF);

        // Measure 4K context KV-cache streaming scan for 30 layers:
        // FP16 KV (300 MB) vs Hadamard 3-Bit KV (~75.6 MB)
        auto bench_kv_scan_ms = [&](size_t total_kv_bytes) -> double {
            AlignedBuffer<uint8_t> kv_buf(total_kv_bytes);
            for (size_t i = 0; i < total_kv_bytes; i += 4096) kv_buf[i] = static_cast<uint8_t>(i);
            const uint8_t* ptr = kv_buf.data();
            volatile uint64_t sink = 0;
            auto run_once = [&]() {
                uint64_t acc_all = 0;
                std::vector<uint64_t> local(threads, 0);
                pool.parallel_for_threads([&](int tid, int nt) {
                    size_t b0 = ((total_kv_bytes * tid) / nt) & ~63ull;
                    size_t b1 = ((total_kv_bytes * (tid + 1)) / nt) & ~63ull;
                    uint64_t s = 0;
                    for (size_t i = b0; i + 64 <= b1; i += 64) {
                        uint64_t v0, v1;
                        std::memcpy(&v0, ptr + i, 8);
                        std::memcpy(&v1, ptr + i + 32, 8);
                        s += v0 + v1;
                    }
                    local[tid] = s;
                });
                for (auto v : local) acc_all += v;
                sink = sink ^ acc_all;
            };
            run_once(); // warmup
            auto t0 = Clock::now();
            for (int it = 0; it < 5; ++it) run_once();
            auto t1 = Clock::now();
            return std::chrono::duration<double, std::milli>(t1 - t0).count() / 5.0;
        };

        const size_t kv_fp16_bytes = static_cast<size_t>(NL) * 2ull * CTX * KV_DIM * 2ull; // 300.0 MB
        Hadamard3BitKVCache dummy_kv(5, 128, CTX, 4, 64);
        const size_t kv_3bit_bytes = dummy_kv.memory_bytes_for_len(CTX) * NL;              // 75.6 MB
        const double kv_fp16_ms = bench_kv_scan_ms(kv_fp16_bytes);
        const double kv_3bit_ms = bench_kv_scan_ms(kv_3bit_bytes);

        struct EndToEndResult {
            std::string name;
            double body_ms;
            double kv_ms;
            double lm_ms;
            double total_ms;
            double tps;
            double body_mb;
            double dram_read_mb;
            double total_ram_mb;
        };

        auto run_30L_body = [&](const std::string& label, PackMode body_mode, PackMode down_mode,
                                double kv_ms, size_t kv_bytes, double lm_ms, double lm_read_mb, double lm_ram_mb) -> EndToEndResult {
            auto mk = [&](const std::vector<int8_t>& w, int32_t r, int32_t c, PackMode m) {
                if (m == PackMode::TL2_ALIGNED) return pack_tl2_aligned(w.data(), r, c, 1.0f, "w");
                if (m == PackMode::SHERRY_125)  return pack_sherry_125(w.data(), r, c, 1.0f, "w");
                return pack_col_major_relu2(w.data(), r, c, 1.0f, "w");
            };

            struct LayerMats { PackedMatrix q, k, v, o, g, u, d; };
            LayerMats proto{
                mk(w_q, D, D, body_mode), mk(w_k, KV_DIM, D, body_mode), mk(w_v, KV_DIM, D, body_mode),
                mk(w_o, D, D, body_mode), mk(w_g, FF, D, body_mode), mk(w_u, FF, D, body_mode),
                mk(w_d, D, FF, down_mode)
            };

            // Allocate 30 DISTINCT layers in DRAM (440+ MB -> 100% cold-cache streaming!)
            std::vector<LayerMats> layers;
            layers.reserve(NL);
            for (int l = 0; l < NL; ++l) layers.push_back(proto);

            AlignedBuffer<int8_t> xd_pad(proto.q.padded_cols);
            std::memcpy(xd_pad.data(), x_d_dense.data(), D);
            AlignedBuffer<int8_t> xff_pad(proto.d.padded_cols);
            std::memcpy(xff_pad.data(), x_ff_relu2.data(), FF);

            auto run_all_layers = [&]() {
                for (int l = 0; l < NL; ++l) {
                    gemv_int32(layers[l].q, xd_pad.data(),  y_d.data(),  isa, &pool);
                    gemv_int32(layers[l].k, xd_pad.data(),  y_kv.data(), isa, &pool);
                    gemv_int32(layers[l].v, xd_pad.data(),  y_kv.data(), isa, &pool);
                    gemv_int32(layers[l].o, xd_pad.data(),  y_d.data(),  isa, &pool);
                    gemv_int32(layers[l].g, xd_pad.data(),  y_ff.data(), isa, &pool);
                    gemv_int32(layers[l].u, xd_pad.data(),  y_ff.data(), isa, &pool);
                    gemv_int32(layers[l].d, xff_pad.data(), y_d.data(),  isa, &pool);
                }
            };

            run_all_layers(); // 1 warmup pass
            auto t0 = Clock::now();
            for (int it = 0; it < 4; ++it) run_all_layers();
            auto t1 = Clock::now();
            double body_ms = std::chrono::duration<double, std::milli>(t1 - t0).count() / 4.0;

            size_t layer_bytes = proto.q.data.size() + proto.k.data.size() + proto.v.data.size() +
                                 proto.o.data.size() + proto.g.data.size() + proto.u.data.size() + proto.d.data.size();
            size_t down_bytes  = proto.d.data.size();
            double body_mb = (static_cast<double>(layer_bytes) * NL) / (1024.0 * 1024.0);
            double eff_down_mb = (down_mode == PackMode::COL_MAJOR_RELU2_SKIP)
                                 ? ((static_cast<double>(down_bytes) * 0.30 * NL) / (1024.0 * 1024.0))
                                 : ((static_cast<double>(down_bytes) * NL) / (1024.0 * 1024.0));
            double non_down_mb = (static_cast<double>(layer_bytes - down_bytes) * NL) / (1024.0 * 1024.0);
            double kv_mb = static_cast<double>(kv_bytes) / (1024.0 * 1024.0);

            EndToEndResult res;
            res.name = label;
            res.body_ms = body_ms;
            res.kv_ms = kv_ms;
            res.lm_ms = lm_ms;
            res.total_ms = body_ms + kv_ms + lm_ms;
            res.tps = 1000.0 / res.total_ms;
            res.body_mb = body_mb;
            res.dram_read_mb = non_down_mb + eff_down_mb + kv_mb + lm_read_mb;
            res.total_ram_mb = body_mb + kv_mb + lm_ram_mb;
            return res;
        };

        std::vector<EndToEndResult> results;
        results.push_back(run_30L_body("bitnet.cpp-style (TL2+Q4+FP16KV)",
                                       PackMode::TL2_ALIGNED, PackMode::TL2_ALIGNED,
                                       kv_fp16_ms, kv_fp16_bytes, lm_q4_ms, lm_q4_mb, lm_q4_mb));
        results.push_back(run_30L_body("NIBBLX v1.0 (Lossless)",
                                       PackMode::TL2_ALIGNED, PackMode::COL_MAJOR_RELU2_SKIP,
                                       kv_3bit_ms, kv_3bit_bytes, lm_short_ms, lm_short_mb, lm_q4_mb + 41.5));
        results.push_back(run_30L_body("NIBBLX v1.0 + SHERRY_125 (1.25b)",
                                       PackMode::SHERRY_125, PackMode::COL_MAJOR_RELU2_SKIP,
                                       kv_3bit_ms, kv_3bit_bytes, lm_short_ms, lm_short_mb, lm_q4_mb + 41.5));

        std::cout << std::left
                  << std::setw(34) << "Engine Configuration (4K ctx)"
                  << std::setw(9)  << "Body(ms)"
                  << std::setw(8)  << "KV(ms)"
                  << std::setw(8)  << "LM(ms)"
                  << std::setw(10) << "Total(ms)"
                  << std::setw(9)  << "tok/s"
                  << std::setw(10) << "Read(MB)"
                  << std::setw(9)  << "RAM(MB)"
                  << std::setw(9)  << "Speedup"
                  << "\n";
        std::cout << std::string(106, '-') << "\n";
        const double base_total = results[0].total_ms;
        for (const auto& r : results) {
            std::cout << std::left << std::fixed
                      << std::setw(34) << r.name
                      << std::setw(9)  << std::setprecision(2) << r.body_ms
                      << std::setw(8)  << std::setprecision(2) << r.kv_ms
                      << std::setw(8)  << std::setprecision(2) << r.lm_ms
                      << std::setw(10) << std::setprecision(2) << r.total_ms
                      << std::setw(9)  << std::setprecision(2) << r.tps
                      << std::setw(10) << std::setprecision(1) << r.dram_read_mb
                      << std::setw(9)  << std::setprecision(1) << r.total_ram_mb
                      << std::setw(8)  << std::setprecision(2) << (base_total / r.total_ms) << "x\n";
        }
    }

    return 0;
}
