#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <numeric>
#include <sstream>
#include <string>
#include <vector>
#include "int8_calibrator.hpp"
#include "preprocess_kernel.cuh"
#include "trt_engine.hpp"

namespace fs = std::filesystem;

struct Stats {
    double mean{0}, stdv{0}, p50{0}, p95{0}, p99{0}, minv{0}, maxv{0};
};

Stats compute_stats(std::vector<double> v) {
    Stats s{};
    if (v.empty()) return s;
    std::sort(v.begin(), v.end());
    const size_t n = v.size();
    s.minv = v.front();
    s.maxv = v.back();
    s.mean = std::accumulate(v.begin(), v.end(), 0.0) / static_cast<double>(n);
    double sq = 0.0;
    for (double x : v) sq += (x - s.mean) * (x - s.mean);
    s.stdv = std::sqrt(sq / static_cast<double>(n));
    auto pct = [&](double p) {
        double idx = p * static_cast<double>(n - 1);
        size_t lo = static_cast<size_t>(std::floor(idx));
        size_t hi = static_cast<size_t>(std::ceil(idx));
        double w = idx - static_cast<double>(lo);
        return v[lo] * (1.0 - w) + v[hi] * w;
    };
    s.p50 = pct(0.50);
    s.p95 = pct(0.95);
    s.p99 = pct(0.99);
    return s;
}

struct CalibData {
    int n{0};
    std::vector<uint8_t> frames;
    std::vector<float> states;
};

struct Val10Data {
    int n{0};
    std::vector<uint8_t> frames;
    std::vector<float> states;
    std::vector<float> e_ref;
    std::vector<float> c_ref;
};

struct PlrCheckData {
    int ne{0}, nc{0};
    std::vector<uint8_t> e_frames;
    std::vector<float> e_states;
    std::vector<float> e_ref;
    std::vector<uint8_t> c_frames;
    std::vector<float> c_ref;
};

constexpr size_t FRAME_BYTES = 480ULL * 640ULL * 3ULL;

CalibData load_calib(const fs::path& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("Cannot open " + path.string());
    CalibData d;
    f.read(reinterpret_cast<char*>(&d.n), sizeof(int));
    d.frames.resize(static_cast<size_t>(d.n) * FRAME_BYTES);
    d.states.resize(static_cast<size_t>(d.n) * 2);
    f.read(reinterpret_cast<char*>(d.frames.data()), d.frames.size());
    f.read(reinterpret_cast<char*>(d.states.data()), d.states.size() * sizeof(float));
    return d;
}

Val10Data load_val10(const fs::path& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("Cannot open " + path.string());
    Val10Data d;
    f.read(reinterpret_cast<char*>(&d.n), sizeof(int));
    d.frames.resize(static_cast<size_t>(d.n) * FRAME_BYTES);
    d.states.resize(static_cast<size_t>(d.n) * 2);
    d.e_ref.resize(static_cast<size_t>(d.n) * 2);
    d.c_ref.resize(static_cast<size_t>(d.n));
    f.read(reinterpret_cast<char*>(d.frames.data()), d.frames.size());
    f.read(reinterpret_cast<char*>(d.states.data()), d.states.size() * sizeof(float));
    f.read(reinterpret_cast<char*>(d.e_ref.data()), d.e_ref.size() * sizeof(float));
    f.read(reinterpret_cast<char*>(d.c_ref.data()), d.c_ref.size() * sizeof(float));
    return d;
}

PlrCheckData load_plr_check(const fs::path& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("Cannot open " + path.string());
    PlrCheckData d;
    f.read(reinterpret_cast<char*>(&d.ne), sizeof(int));
    d.e_frames.resize(static_cast<size_t>(d.ne) * FRAME_BYTES);
    d.e_states.resize(static_cast<size_t>(d.ne) * 2);
    d.e_ref.resize(static_cast<size_t>(d.ne) * 2);
    f.read(reinterpret_cast<char*>(d.e_frames.data()), d.e_frames.size());
    f.read(reinterpret_cast<char*>(d.e_states.data()), d.e_states.size() * sizeof(float));
    f.read(reinterpret_cast<char*>(d.e_ref.data()), d.e_ref.size() * sizeof(float));

    f.read(reinterpret_cast<char*>(&d.nc), sizeof(int));
    d.c_frames.resize(static_cast<size_t>(d.nc) * FRAME_BYTES);
    d.c_ref.resize(static_cast<size_t>(d.nc));
    f.read(reinterpret_cast<char*>(d.c_frames.data()), d.c_frames.size());
    f.read(reinterpret_cast<char*>(d.c_ref.data()), d.c_ref.size() * sizeof(float));
    return d;
}

std::string stats_json(const Stats& s) {
    std::ostringstream oss;
    oss << std::fixed << std::setprecision(4)
        << "{\"mean\":" << s.mean << ",\"std\":" << s.stdv
        << ",\"p50\":" << s.p50 << ",\"p95\":" << s.p95
        << ",\"p99\":" << s.p99 << ",\"min\":" << s.minv << ",\"max\":" << s.maxv << "}";
    return oss.str();
}

struct BenchResult {
    std::string model;
    std::string precision;
    double build_time_s{0};
    double engine_mb{0};
    double device_mem_mb{0};
    double plr_check_max_err{0};
    double val10_max_err{0};
    double val10_mean_err{0};
    double val10_dx_max_err{0};
    double val10_dy_max_err{0};
    int val10_agree{0};
    int val10_total{0};
    Stats h2d_ms, pre_ms, trt_ms, d2h_ms, stream_e2e_ms, graph_e2e_ms;
};

BenchResult run_one(
    const std::string& model,
    const fs::path& onnx_path,
    const fs::path& engine_dir,
    const fs::path& calib_cache,
    bool has_state,
    int out_dim,
    PrecisionMode mode,
    const CalibData& cal,
    const PlrCheckData& chk,
    const Val10Data& val,
    bool force_rebuild) {
    const std::string pname = precision_name(mode);
    const fs::path eng_path = engine_dir / (model + "_" + pname + ".plan");

    std::unique_ptr<MicroManiInt8Calibrator> calib;
    if (mode == PrecisionMode::INT8 || mode == PrecisionMode::INT8_FP16HEAD) {
        calib = std::make_unique<MicroManiInt8Calibrator>(
            cal.frames.data(), has_state ? cal.states.data() : nullptr,
            cal.n, calib_cache.string(), make_micromani_roi_params());
    }

    EcTrtRunner runner(model, onnx_path.string(), eng_path.string(), has_state, out_dim, mode, calib.get(), force_rebuild);

    BenchResult res;
    res.model = model;
    res.precision = pname;
    res.build_time_s = runner.build_time_s();
    res.engine_mb = static_cast<double>(runner.engine_bytes()) / (1024.0 * 1024.0);
    res.device_mem_mb = static_cast<double>(runner.device_mem_bytes()) / (1024.0 * 1024.0);

    // 1. Accuracy on golden training-vs-deploy check pack
    float out_buf[2] = {0.f, 0.f};
    if (has_state) {
        double max_e = 0.0;
        for (int i = 0; i < chk.ne; ++i) {
            runner.infer_stream(
                chk.e_frames.data() + static_cast<size_t>(i) * FRAME_BYTES,
                chk.e_states.data() + static_cast<size_t>(i) * 2,
                out_buf, nullptr, true);
            double ex = std::abs(out_buf[0] - chk.e_ref[i * 2 + 0]);
            double ey = std::abs(out_buf[1] - chk.e_ref[i * 2 + 1]);
            max_e = std::max(max_e, std::max(ex, ey));
        }
        res.plr_check_max_err = max_e;
    } else {
        double max_e = 0.0;
        for (int i = 0; i < chk.nc; ++i) {
            runner.infer_stream(
                chk.c_frames.data() + static_cast<size_t>(i) * FRAME_BYTES,
                nullptr, out_buf, nullptr, true);
            max_e = std::max(max_e, static_cast<double>(std::abs(out_buf[0] - chk.c_ref[i])));
        }
        res.plr_check_max_err = max_e;
    }

    // 2. Accuracy on held-out val10 (50 real frames)
    res.val10_total = val.n;
    double sum_err = 0.0, max_err = 0.0, max_dx = 0.0, max_dy = 0.0;
    int agree = 0;
    for (int i = 0; i < val.n; ++i) {
        runner.infer_stream(
            val.frames.data() + static_cast<size_t>(i) * FRAME_BYTES,
            has_state ? (val.states.data() + static_cast<size_t>(i) * 2) : nullptr,
            out_buf, nullptr, true);
        if (has_state) {
            double dx = std::abs(out_buf[0] - val.e_ref[i * 2 + 0]);
            double dy = std::abs(out_buf[1] - val.e_ref[i * 2 + 1]);
            double e = std::max(dx, dy);
            max_dx = std::max(max_dx, dx);
            max_dy = std::max(max_dy, dy);
            max_err = std::max(max_err, e);
            sum_err += 0.5 * (dx + dy);
        } else {
            double e = std::abs(out_buf[0] - val.c_ref[i]);
            max_err = std::max(max_err, e);
            sum_err += e;
            bool pred_empty = out_buf[0] >= 0.5f;
            bool ref_empty = val.c_ref[i] >= 0.5f;
            if (pred_empty == ref_empty) ++agree;
        }
    }
    res.val10_max_err = max_err;
    res.val10_mean_err = sum_err / static_cast<double>(val.n);
    res.val10_dx_max_err = max_dx;
    res.val10_dy_max_err = max_dy;
    res.val10_agree = agree;

    // 3. Benchmark async stream (enqueueV3) with pinned staging: 50 warmup + 500 measured
    constexpr int WARMUP = 50;
    constexpr int ITERS = 500;
    std::vector<double> v_h2d, v_pre, v_trt, v_d2h, v_e2e, v_graph;
    v_h2d.reserve(ITERS);
    v_pre.reserve(ITERS);
    v_trt.reserve(ITERS);
    v_d2h.reserve(ITERS);
    v_e2e.reserve(ITERS);
    v_graph.reserve(ITERS);

    for (int it = 0; it < WARMUP + ITERS; ++it) {
        int idx = it % val.n;
        std::memcpy(runner.pinned_frame_ptr(), val.frames.data() + static_cast<size_t>(idx) * FRAME_BYTES, FRAME_BYTES);
        if (has_state) {
            std::memcpy(runner.pinned_state_ptr(), val.states.data() + static_cast<size_t>(idx) * 2, 2 * sizeof(float));
        }
        StageTimingsMs tm{};
        runner.infer_stream(runner.pinned_frame_ptr(), has_state ? runner.pinned_state_ptr() : nullptr, out_buf, &tm, false);
        if (it >= WARMUP) {
            v_h2d.push_back(tm.h2d_ms);
            v_pre.push_back(tm.preprocess_ms);
            v_trt.push_back(tm.trt_ms);
            v_d2h.push_back(tm.d2h_ms);
            v_e2e.push_back(tm.e2e_ms);
        }
    }

    // 4. Benchmark CUDA Graph (H2D + fused kernel + TRT enqueueV3 + D2H in 1 launch)
    for (int it = 0; it < WARMUP + ITERS; ++it) {
        int idx = it % val.n;
        std::memcpy(runner.pinned_frame_ptr(), val.frames.data() + static_cast<size_t>(idx) * FRAME_BYTES, FRAME_BYTES);
        if (has_state) {
            std::memcpy(runner.pinned_state_ptr(), val.states.data() + static_cast<size_t>(idx) * 2, 2 * sizeof(float));
        }
        double ms = runner.infer_graph(out_buf);
        if (it >= WARMUP) v_graph.push_back(ms);
    }

    res.h2d_ms = compute_stats(v_h2d);
    res.pre_ms = compute_stats(v_pre);
    res.trt_ms = compute_stats(v_trt);
    res.d2h_ms = compute_stats(v_d2h);
    res.stream_e2e_ms = compute_stats(v_e2e);
    res.graph_e2e_ms = compute_stats(v_graph);

    std::printf(
        "[%s | %-13s] eng=%.1fMB dev=%.1fMB | plr_err=%.5f val_max=%.5f val_mean=%.5f%s | "
        "Stream P50=%.3fms (H2D=%.3f pre=%.3f trt=%.3f D2H=%.3f) P99=%.3fms | Graph P50=%.3fms P99=%.3fms\n",
        model.c_str(), pname.c_str(), res.engine_mb, res.device_mem_mb,
        res.plr_check_max_err, res.val10_max_err, res.val10_mean_err,
        has_state ? "mm" : (std::string(" agree=") + std::to_string(res.val10_agree) + "/" + std::to_string(res.val10_total)).c_str(),
        res.stream_e2e_ms.p50, res.h2d_ms.p50, res.pre_ms.p50, res.trt_ms.p50, res.d2h_ms.p50,
        res.stream_e2e_ms.p99, res.graph_e2e_ms.p50, res.graph_e2e_ms.p99);
    std::fflush(stdout);
    return res;
}

int main(int argc, char** argv) {
    try {
        bool force_rebuild = false;
        fs::path art_dir = "./artifacts";
        fs::path out_json = "./benchmarks/phase1_cpp_ec.json";
        for (int i = 1; i < argc; ++i) {
            if (std::strcmp(argv[i], "--rebuild") == 0) {
                force_rebuild = true;
            } else if (std::strcmp(argv[i], "--artifacts-dir") == 0 && i + 1 < argc) {
                art_dir = argv[++i];
            } else if (std::strcmp(argv[i], "--output") == 0 && i + 1 < argc) {
                out_json = argv[++i];
            } else if (std::strcmp(argv[i], "-h") == 0 || std::strcmp(argv[i], "--help") == 0) {
                std::printf("Usage: %s [--artifacts-dir DIR] [--output JSON] [--rebuild]\n", argv[0]);
                return 0;
            }
        }

        cudaDeviceProp prop{};
        CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
        std::printf("C++17 TensorRT %d.%d.%d Benchmark | GPU: %s (SM %d.%d) | CUDA Runtime: %d\n",
                    NV_TENSORRT_MAJOR, NV_TENSORRT_MINOR, NV_TENSORRT_PATCH,
                    prop.name, prop.major, prop.minor, CUDART_VERSION);

        const fs::path eng_dir = art_dir / "engines";
        fs::create_directories(eng_dir);
        if (!out_json.parent_path().empty()) fs::create_directories(out_json.parent_path());

        auto cal = load_calib(art_dir / "ec_calib_200.bin");
        auto chk = load_plr_check(art_dir / "ec_plr_check.bin");
        auto val = load_val10(art_dir / "ec_val10_50.bin");
        std::printf("Loaded datasets: calib=%d, plr_check=(E:%d, C:%d), val10=%d\n", cal.n, chk.ne, chk.nc, val.n);

        std::vector<BenchResult> results;
        const fs::path onnx_e = art_dir / "eye_img_state.onnx";
        const fs::path onnx_c = art_dir / "confirm_full.onnx";
        const fs::path cal_e = eng_dir / "eye_int8.calib";
        const fs::path cal_c = eng_dir / "confirm_int8.calib";

        for (PrecisionMode m : {PrecisionMode::FP32, PrecisionMode::FP16, PrecisionMode::INT8, PrecisionMode::INT8_FP16HEAD}) {
            results.push_back(run_one("E", onnx_e, eng_dir, cal_e, true, 2, m, cal, chk, val, force_rebuild));
        }
        for (PrecisionMode m : {PrecisionMode::FP32, PrecisionMode::FP16, PrecisionMode::INT8}) {
            results.push_back(run_one("C", onnx_c, eng_dir, cal_c, false, 1, m, cal, chk, val, force_rebuild));
        }

        std::ofstream jf(out_json);
        jf << std::fixed << std::setprecision(6);
        jf << "{\n";
        jf << "  \"gpu\": \"" << prop.name << "\",\n";
        jf << "  \"tensorrt\": \"" << NV_TENSORRT_MAJOR << "." << NV_TENSORRT_MINOR << "." << NV_TENSORRT_PATCH << "\",\n";
        jf << "  \"cuda_runtime\": " << CUDART_VERSION << ",\n";
        jf << "  \"warmup\": 50,\n  \"iters\": 500,\n";
        jf << "  \"results\": [\n";
        for (size_t i = 0; i < results.size(); ++i) {
            const auto& r = results[i];
            jf << "    {\n"
               << "      \"model\": \"" << r.model << "\",\n"
               << "      \"precision\": \"" << r.precision << "\",\n"
               << "      \"build_time_s\": " << r.build_time_s << ",\n"
               << "      \"engine_mb\": " << r.engine_mb << ",\n"
               << "      \"device_mem_mb\": " << r.device_mem_mb << ",\n"
               << "      \"plr_check_max_err\": " << r.plr_check_max_err << ",\n"
               << "      \"val10_max_err\": " << r.val10_max_err << ",\n"
               << "      \"val10_mean_err\": " << r.val10_mean_err << ",\n"
               << "      \"val10_dx_max_err\": " << r.val10_dx_max_err << ",\n"
               << "      \"val10_dy_max_err\": " << r.val10_dy_max_err << ",\n"
               << "      \"val10_agree\": " << r.val10_agree << ",\n"
               << "      \"val10_total\": " << r.val10_total << ",\n"
               << "      \"h2d_ms\": " << stats_json(r.h2d_ms) << ",\n"
               << "      \"fused_preprocess_ms\": " << stats_json(r.pre_ms) << ",\n"
               << "      \"trt_enqueuev3_ms\": " << stats_json(r.trt_ms) << ",\n"
               << "      \"d2h_ms\": " << stats_json(r.d2h_ms) << ",\n"
               << "      \"stream_e2e_ms\": " << stats_json(r.stream_e2e_ms) << ",\n"
               << "      \"graph_e2e_ms\": " << stats_json(r.graph_e2e_ms) << "\n"
               << "    }" << (i + 1 < results.size() ? "," : "") << "\n";
        }
        jf << "  ]\n}\n";
        std::printf("Saved C++17 TRT benchmark report -> %s\n", out_json.string().c_str());
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "FATAL: %s\n", e.what());
        return 1;
    }
}
