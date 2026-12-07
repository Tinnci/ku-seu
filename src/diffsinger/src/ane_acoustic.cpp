#include "kuseu/diffsinger/ane_acoustic.hpp"

#include <chrono>
#include <cstdlib>
#include <fstream>
#include <random>
#include <sstream>

namespace kuseu::diffsinger {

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

bool AneAcousticEngine::load(const std::filesystem::path& compiled_acoustic_dir) {
    auto& rt = ane::AneRuntime::instance();
    if (!rt.init()) return false;

    const std::string mil = read_text(compiled_acoustic_dir / "model.mil");
    const std::string manifest = read_text(compiled_acoustic_dir / "manifest.json");
    if (mil.empty() || manifest.empty()) return false;

    frames_ = parse_int(manifest, "frames", 256);
    auto wblob = read_bytes(compiled_acoustic_dir / "weights/weight.bin");
    if (wblob.empty()) return false;

    const size_t x_bytes = static_cast<size_t>(128) * frames_ * sizeof(float);
    const size_t c_bytes = static_cast<size_t>(768) * frames_ * sizeof(float);

    kernel_ = rt.compile(
        mil,
        {ane::WeightEntry{"@model_path/weights/weight.bin", std::move(wblob)}},
        {x_bytes, c_bytes},
        {x_bytes});
    return kernel_ != nullptr;
}

std::vector<float> AneAcousticEngine::sample_mel(
    const float* cond_channel_first,
    int steps,
    uint32_t seed,
    DiffusionStats* out_stats) {
    if (!kernel_ || !cond_channel_first || steps <= 0) return {};

    const size_t x_count = static_cast<size_t>(128) * frames_;
    const size_t x_bytes = x_count * sizeof(float);
    const size_t c_bytes = static_cast<size_t>(768) * frames_ * sizeof(float);

    std::mt19937 rng(seed);
    std::normal_distribution<float> norm(0.0f, 1.0f);
    std::vector<float> x(x_count);
    for (float& v : x) v = norm(rng);
    std::vector<float> vel(x_count, 0.0f);

    kernel_->write_input(1, cond_channel_first, c_bytes);

    const float dt = 1.0f / static_cast<float>(steps);
    const auto t0 = std::chrono::steady_clock::now();
    for (int s = 0; s < steps; ++s) {
        kernel_->write_input(0, x.data(), x_bytes);
        if (!kernel_->eval()) return {};
        kernel_->read_output(0, vel.data(), x_bytes);
        for (size_t i = 0; i < x_count; ++i) {
            x[i] += dt * vel[i];
        }
    }
    const double total_ms = std::chrono::duration<double, std::milli>(
                                std::chrono::steady_clock::now() - t0).count();

    if (out_stats) {
        out_stats->total_ms = total_ms;
        out_stats->per_step_ms = total_ms / steps;
        out_stats->steps = steps;
        out_stats->frames = frames_;
    }

    // Transpose [128, frames_] -> row-major [frames_, 128] for AneVocoder
    std::vector<float> mel_rm(x_count);
    for (int f = 0; f < frames_; ++f) {
        for (int c = 0; c < 128; ++c) {
            mel_rm[static_cast<size_t>(f) * 128 + c] = x[static_cast<size_t>(c) * frames_ + f];
        }
    }
    return mel_rm;
}

} // namespace kuseu::diffsinger
