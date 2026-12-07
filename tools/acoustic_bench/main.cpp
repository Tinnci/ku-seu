#include "kuseu/ane/ane_runtime.hpp"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

namespace {

std::string read_text(const std::filesystem::path& p) {
    std::ifstream in(p, std::ios::binary);
    std::ostringstream ss;
    ss << in.rdbuf();
    return ss.str();
}

std::vector<uint8_t> read_bytes(const std::filesystem::path& p) {
    std::ifstream in(p, std::ios::binary | std::ios::ate);
    const auto sz = in.tellg();
    std::vector<uint8_t> buf(static_cast<size_t>(sz));
    in.seekg(0, std::ios::beg);
    in.read(reinterpret_cast<char*>(buf.data()), sz);
    return buf;
}

int parse_int(const std::string& json, const std::string& key, int def) {
    auto pos = json.find("\"" + key + "\"");
    if (pos == std::string::npos) return def;
    pos = json.find(':', pos);
    if (pos == std::string::npos) return def;
    return std::atoi(json.c_str() + pos + 1);
}

} // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "Usage: %s <compiled_acoustic_dir> [steps=20]\n", argv[0]);
        return 1;
    }

    namespace fs = std::filesystem;
    const fs::path dir(argv[1]);
    const int steps = (argc > 2) ? std::atoi(argv[2]) : 20;

    std::printf("=== ku-seu ANE Acoustic Denoiser (LynxNet2-6L-768ch) Benchmark ===\n");

    auto& rt = kuseu::ane::AneRuntime::instance();
    if (!rt.init()) {
        std::fprintf(stderr, "ERROR: Failed to init ANE runtime\n");
        return 1;
    }

    const std::string mil = read_text(dir / "model.mil");
    const std::string manifest = read_text(dir / "manifest.json");
    const int frames = parse_int(manifest, "frames", 256);

    auto wblob = read_bytes(dir / "weights/weight.bin");
    std::printf("Loaded MIL (%zu bytes), FP16 weight.bin (%.2f MB), frames=%d (%.2f s audio)\n",
                mil.size(), static_cast<double>(wblob.size()) / 1e6,
                frames, static_cast<double>(frames * 512) / 44100.0);

    const size_t x_bytes = static_cast<size_t>(128) * frames * sizeof(float);
    const size_t c_bytes = static_cast<size_t>(768) * frames * sizeof(float);

    auto kernel = rt.compile(
        mil,
        {kuseu::ane::WeightEntry{"@model_path/weights/weight.bin", std::move(wblob)}},
        {x_bytes, c_bytes},
        {x_bytes});
    if (!kernel) {
        std::fprintf(stderr, "ERROR: ANE compilation of LynxNet2 acoustic denoiser failed\n");
        return 2;
    }

    std::printf("ANE Compile: %.1f ms | Load: %.1f ms\n",
                kernel->stats().compile_ms, kernel->stats().load_ms);

    std::vector<float> x(static_cast<size_t>(128) * frames, 0.0f);
    std::vector<float> cond(static_cast<size_t>(768) * frames, 0.05f);
    std::vector<float> vel(static_cast<size_t>(128) * frames, 0.0f);

    // Optional numerical verification against FP32 reference
    if (argc > 3) {
        const fs::path rdir(argv[3]);
        auto read_f = [](const fs::path& p) {
            auto b = read_bytes(p);
            std::vector<float> f(b.size() / sizeof(float));
            std::memcpy(f.data(), b.data(), f.size() * sizeof(float));
            return f;
        };
        auto xr = read_f(rdir / "x_in.bin");
        auto cr = read_f(rdir / "cond_in.bin");
        auto vr = read_f(rdir / "vel_ref.bin");
        if (xr.size() == x.size() && cr.size() == cond.size() && vr.size() == vel.size()) {
            kernel->write_input(0, xr.data(), x_bytes);
            kernel->write_input(1, cr.data(), c_bytes);
            if (kernel->eval()) {
                kernel->read_output(0, vel.data(), x_bytes);
                double dot = 0.0, na = 0.0, nb = 0.0, mse = 0.0, maxd = 0.0;
                for (size_t i = 0; i < vel.size(); ++i) {
                    const double a = vel[i], b = vr[i], d = std::fabs(a - b);
                    dot += a * b; na += a * a; nb += b * b; mse += d * d;
                    if (d > maxd) maxd = d;
                }
                std::printf("Accuracy vs FP32 ref: cosine_sim=%.6f | RMSE=%.6f | max_abs_diff=%.6f\n",
                            dot / (std::sqrt(na * nb) + 1e-12), std::sqrt(mse / vel.size()), maxd);
            }
        }
    }

    kernel->write_input(1, cond.data(), c_bytes);

    // Warmup
    for (int i = 0; i < 3; ++i) {
        kernel->write_input(0, x.data(), x_bytes);
        if (!kernel->eval()) return 3;
    }

    // Run full N-step Euler diffusion loop: x <- x + dt * velocity(x, cond)
    const float dt = 1.0f / static_cast<float>(steps);
    const auto t0 = std::chrono::steady_clock::now();
    for (int s = 0; s < steps; ++s) {
        kernel->write_input(0, x.data(), x_bytes);
        if (!kernel->eval()) return 3;
        kernel->read_output(0, vel.data(), x_bytes);
        for (size_t i = 0; i < x.size(); ++i) {
            x[i] += dt * vel[i];
        }
    }
    const auto t1 = std::chrono::steady_clock::now();
    const double total_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    const double per_step_ms = total_ms / steps;
    const double audio_sec = static_cast<double>(frames * 512) / 44100.0;

    // 6 layers * (2 * 768 * 1536 + 768 * 768) + 2 * 128 * 768 MACs/frame * 2 FLOPs/MAC
    const double flops_per_step = 2.0 * frames * (6.0 * (2.0 * 768.0 * 1536.0 + 768.0 * 768.0 + 768.0 * 31.0) + 2.0 * 128.0 * 768.0);
    const double tflops = (flops_per_step / 1e9) / per_step_ms;

    std::printf("\n============================================================\n");
    std::printf("REAL CHIAKI LYNXNET2-6L ACOUSTIC DENOISER ON APPLE M6 ANE:\n");
    std::printf("  Phrase length : %.2f s (%d mel frames)\n", audio_sec, frames);
    std::printf("  1 Denoise Step: %.3f ms  (%.2f TFLOPS achieved)\n", per_step_ms, tflops);
    std::printf("  %2d-Step Total : %.2f ms  (%.1fx real-time!)\n",
                steps, total_ms, (audio_sec * 1000.0) / total_ms);
    std::printf("============================================================\n");
    return 0;
}
