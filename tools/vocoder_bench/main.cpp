#include "kuseu/ane/ane_runtime.hpp"

#include <chrono>
#include <cmath>
#include <cstdio>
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

// Tiny manifest.json parser for frames / samples / weights list
struct Manifest {
    int frames = 64;
    int samples = 32768;
    std::vector<std::pair<std::string, std::string>> weights;
};

Manifest parse_manifest(const std::string& json) {
    Manifest m;
    auto find_int = [&](const std::string& key, int def) {
        auto pos = json.find("\"" + key + "\"");
        if (pos == std::string::npos) return def;
        pos = json.find(':', pos);
        if (pos == std::string::npos) return def;
        return std::atoi(json.c_str() + pos + 1);
    };
    m.frames = find_int("frames", 64);
    m.samples = find_int("samples", m.frames * 512);

    size_t pos = 0;
    while ((pos = json.find("\"mil_path\"", pos)) != std::string::npos) {
        auto q1 = json.find('"', pos + 10);
        auto q2 = json.find('"', q1 + 1);
        std::string mil_path = json.substr(q1 + 1, q2 - q1 - 1);

        auto fpos = json.find("\"file\"", q2);
        auto fq1 = json.find('"', fpos + 6);
        auto fq2 = json.find('"', fq1 + 1);
        std::string file = json.substr(fq1 + 1, fq2 - fq1 - 1);
        m.weights.emplace_back(std::move(mil_path), std::move(file));
        pos = fq2 + 1;
    }
    return m;
}

} // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "Usage: %s <compiled_mil_dir> [iters]\n", argv[0]);
        return 1;
    }

    namespace fs = std::filesystem;
    const fs::path dir(argv[1]);
    const int iters = (argc > 2) ? std::atoi(argv[2]) : 20;

    std::printf("=== ku-seu ANE Real Vocoder Benchmark (%s) ===\n", dir.c_str());

    auto& rt = kuseu::ane::AneRuntime::instance();
    if (!rt.init()) {
        std::fprintf(stderr, "ERROR: Failed to init ANE runtime\n");
        return 1;
    }

    const std::string mil = read_text(dir / "model.mil");
    const Manifest manifest = parse_manifest(read_text(dir / "manifest.json"));
    std::printf("Loaded MIL (%zu bytes), %zu FP16 weight blobs, frames=%d, samples=%d (%.2f s audio @ 44.1kHz)\n",
                mil.size(), manifest.weights.size(), manifest.frames, manifest.samples,
                static_cast<double>(manifest.samples) / 44100.0);

    std::vector<kuseu::ane::WeightEntry> weights;
    weights.reserve(manifest.weights.size());
    for (const auto& [mil_path, rel_file] : manifest.weights) {
        weights.push_back(kuseu::ane::WeightEntry{mil_path, read_bytes(dir / rel_file)});
    }

    const size_t mel_bytes = static_cast<size_t>(128) * manifest.frames * sizeof(float);
    const size_t har_bytes = static_cast<size_t>(manifest.samples) * sizeof(float);
    const size_t wav_bytes = static_cast<size_t>(manifest.samples) * sizeof(float);

    std::printf("Compiling full NSF-HiFiGAN generator on Apple Neural Engine...\n");
    auto kernel = rt.compile(mil, weights, {mel_bytes, har_bytes}, {wav_bytes});
    if (!kernel) {
        std::fprintf(stderr, "ERROR: ANE compilation of NSF-HiFiGAN vocoder failed\n");
        return 2;
    }

    std::printf("ANE Compile: %.1f ms | Load: %.1f ms\n",
                kernel->stats().compile_ms, kernel->stats().load_ms);

    // Synthetic test excitation: flat log-mel + 220 Hz sine harmonic source
    std::vector<float> mel(128 * manifest.frames, -4.0f);
    std::vector<float> har(manifest.samples, 0.0f);
    for (int i = 0; i < manifest.samples; ++i) {
        har[i] = 0.1f * std::sin(2.0f * 3.14159265f * 220.0f * static_cast<float>(i) / 44100.0f);
    }
    std::vector<float> wav(manifest.samples, 0.0f);

    kernel->write_input(0, mel.data(), mel_bytes);
    kernel->write_input(1, har.data(), har_bytes);

    // Warmup
    for (int i = 0; i < 5; ++i) {
        if (!kernel->eval()) return 3;
    }

    const auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < iters; ++i) {
        if (!kernel->eval()) return 3;
    }
    const auto t1 = std::chrono::steady_clock::now();
    const double avg_ms = std::chrono::duration<double, std::milli>(t1 - t0).count() / iters;
    const double audio_ms = (static_cast<double>(manifest.samples) / 44100.0) * 1000.0;
    const double rtf = avg_ms / audio_ms;

    kernel->read_output(0, wav.data(), wav_bytes);

    double rms = 0.0;
    float peak = 0.0f;
    for (float s : wav) {
        rms += static_cast<double>(s) * s;
        float a = std::fabs(s);
        if (a > peak) peak = a;
    }
    rms = std::sqrt(rms / wav.size());

    std::printf("\n============================================================\n");
    std::printf("REAL CHIAKI NSF-HiFiGAN VOCODER ON APPLE M6 ANE:\n");
    std::printf("  Audio length : %.2f ms (%d samples @ 44.1 kHz)\n", audio_ms, manifest.samples);
    std::printf("  ANE Eval     : %.3f ms / phrase  (%.1fx real-time, RTF=%.5f)\n", avg_ms, 1.0 / rtf, rtf);
    std::printf("  Output PCM   : peak=%.4f, rms=%.4f\n", peak, rms);
    std::printf("============================================================\n");
    return 0;
}
