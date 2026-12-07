#include "kuseu/ane/ane_runtime.hpp"
#include "kuseu/dsp/nsf_source.hpp"
#include "kuseu/dsp/wav_writer.hpp"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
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

std::vector<float> read_floats(const std::filesystem::path& p) {
    auto b = read_bytes(p);
    std::vector<float> f(b.size() / sizeof(float));
    std::memcpy(f.data(), b.data(), f.size() * sizeof(float));
    return f;
}

struct Manifest {
    int frames = 32;
    int samples = 16384;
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
    m.frames = find_int("frames", 32);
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
        std::fprintf(stderr, "Usage: %s <compiled_mil_dir> [iters] [--ref <ref_dir>] [--wav <out.wav>]\n", argv[0]);
        return 1;
    }

    namespace fs = std::filesystem;
    const fs::path dir(argv[1]);
    int iters = 20;
    fs::path ref_dir;
    fs::path wav_out;

    for (int i = 2; i < argc; ++i) {
        if (std::strcmp(argv[i], "--ref") == 0 && i + 1 < argc) {
            ref_dir = argv[++i];
        } else if (std::strcmp(argv[i], "--wav") == 0 && i + 1 < argc) {
            wav_out = argv[++i];
        } else {
            iters = std::atoi(argv[i]);
        }
    }

    std::printf("=== ku-seu ANE Real Vocoder Benchmark (%s) ===\n", dir.c_str());

    auto& rt = kuseu::ane::AneRuntime::instance();
    if (!rt.init()) {
        std::fprintf(stderr, "ERROR: Failed to init ANE runtime\n");
        return 1;
    }

    const std::string mil = read_text(dir / "model.mil");
    const Manifest manifest = parse_manifest(read_text(dir / "manifest.json"));
    std::printf("Loaded MIL (%zu bytes), %zu FP16 weight blobs, frames=%d, samples=%d (%.2f s @ 44.1kHz)\n",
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

    auto kernel = rt.compile(mil, weights, {mel_bytes, har_bytes}, {wav_bytes});
    if (!kernel) {
        std::fprintf(stderr, "ERROR: ANE compilation of NSF-HiFiGAN vocoder failed\n");
        return 2;
    }
    std::printf("ANE Compile: %.1f ms | Load: %.1f ms\n",
                kernel->stats().compile_ms, kernel->stats().load_ms);

    std::vector<float> mel;
    std::vector<float> har;
    std::vector<float> ref_wav;
    double nsf_ms = 0.0;

    if (!ref_dir.empty() && fs::exists(ref_dir / "ref_mel.bin")) {
        mel = read_floats(ref_dir / "ref_mel.bin");
        har = read_floats(ref_dir / "ref_har.bin");
        if (fs::exists(ref_dir / "ref_wav.bin")) {
            ref_wav = read_floats(ref_dir / "ref_wav.bin");
        }
        std::printf("Loaded ORT reference tensors from %s (mel=%zu, har=%zu, ref_wav=%zu)\n",
                    ref_dir.c_str(), mel.size(), har.size(), ref_wav.size());
    } else {
        mel.assign(static_cast<size_t>(128) * manifest.frames, -4.0f);
        std::vector<float> f0(static_cast<size_t>(manifest.frames), 277.18f); // D-flat4 ("Our Time" tonic!)
        kuseu::dsp::NsfSourceConfig nsf_cfg{};
        const auto tn0 = std::chrono::steady_clock::now();
        har = kuseu::dsp::synthesize_nsf_source(f0.data(), manifest.frames, nsf_cfg);
        nsf_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tn0).count();
        std::printf("Synthesized NSF harmonic source via Accelerate/vDSP in %.3f ms\n", nsf_ms);
    }

    std::vector<float> wav(static_cast<size_t>(manifest.samples), 0.0f);
    kernel->write_input(0, mel.data(), mel_bytes);
    kernel->write_input(1, har.data(), har_bytes);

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
        peak = std::max(peak, std::fabs(s));
    }
    rms = std::sqrt(rms / wav.size());

    std::printf("\n============================================================\n");
    std::printf("REAL CHIAKI NSF-HiFiGAN VOCODER ON APPLE M6 ANE:\n");
    std::printf("  Audio length : %.2f ms (%d samples @ 44.1 kHz)\n", audio_ms, manifest.samples);
    std::printf("  ANE Eval     : %.3f ms / phrase  (%.1fx real-time, RTF=%.5f)\n", avg_ms, 1.0 / rtf, rtf);
    std::printf("  Output PCM   : peak=%.4f, rms=%.4f\n", peak, rms);

    if (ref_wav.size() == wav.size()) {
        double dot = 0.0, na = 0.0, nb = 0.0, mse = 0.0, max_diff = 0.0;
        for (size_t i = 0; i < wav.size(); ++i) {
            const double a = wav[i];
            const double b = ref_wav[i];
            dot += a * b;
            na += a * a;
            nb += b * b;
            const double d = std::fabs(a - b);
            mse += d * d;
            if (d > max_diff) max_diff = d;
        }
        const double cos_sim = dot / (std::sqrt(na * nb) + 1e-12);
        const double rmse = std::sqrt(mse / wav.size());
        std::printf("  vs ORT FP32  : cosine_sim=%.6f | RMSE=%.6f | max_abs_diff=%.6f\n",
                    cos_sim, rmse, max_diff);
    }

    if (!wav_out.empty()) {
        if (kuseu::dsp::write_wav_pcm16(wav_out, wav.data(), wav.size(), 44100)) {
            std::printf("  WAV Written  : %s (%zu samples @ 44.1 kHz 16-bit PCM)\n",
                        wav_out.c_str(), wav.size());
        } else {
            std::fprintf(stderr, "ERROR: Failed to write WAV to %s\n", wav_out.c_str());
            return 4;
        }
    }
    std::printf("============================================================\n");
    return 0;
}
