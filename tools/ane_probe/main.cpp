#include "kuseu/ane/ane_runtime.hpp"
#include "kuseu/diffsinger/voicebank.hpp"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <random>
#include <vector>

namespace {

bool run_conv1x1_bench(int ch_in, int ch_out, int frames, int iters) {
    using namespace kuseu::ane;
    auto& rt = AneRuntime::instance();

    std::mt19937 rng(42);
    std::uniform_real_distribution<float> dist(-0.25f, 0.25f);

    std::vector<float> weights_f32(static_cast<size_t>(ch_out) * ch_in);
    for (float& w : weights_f32) w = dist(rng);

    auto blob = AneRuntime::build_fp16_weight_blob(weights_f32.data(), ch_out, ch_in);
    std::string mil = AneRuntime::generate_conv1x1_mil(ch_in, ch_out, frames);

    const size_t in_bytes = static_cast<size_t>(ch_in) * frames * sizeof(float);
    const size_t out_bytes = static_cast<size_t>(ch_out) * frames * sizeof(float);

    auto kernel = rt.compile(
        mil,
        {WeightEntry{"@model_path/weights/weight.bin", std::move(blob)}},
        {in_bytes},
        {out_bytes});

    if (!kernel) {
        std::fprintf(stderr, "FAILED to compile ANE kernel [%d -> %d, frames=%d]\n", ch_in, ch_out, frames);
        return false;
    }

    std::vector<float> input(static_cast<size_t>(ch_in) * frames, 0.125f);
    std::vector<float> output(static_cast<size_t>(ch_out) * frames, 0.0f);
    kernel->write_input(0, input.data(), in_bytes);

    // Warmup
    for (int i = 0; i < 10; ++i) {
        if (!kernel->eval()) return false;
    }

    const auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < iters; ++i) {
        if (!kernel->eval()) return false;
    }
    const auto t1 = std::chrono::steady_clock::now();
    const double total_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    const double avg_ms = total_ms / iters;

    kernel->read_output(0, output.data(), out_bytes);

    // Quick numerical sanity check against CPU reference for element [0, 0]
    double ref0 = 0.0;
    for (int c = 0; c < ch_in; ++c) {
        ref0 += static_cast<double>(weights_f32[c]) * 0.125;
    }
    const double err0 = std::fabs(static_cast<double>(output[0]) - ref0);

    const double gflops = 2.0 * static_cast<double>(ch_in) * ch_out * frames / 1e9;
    const double tflops = gflops / avg_ms;

    std::printf("  [ANE MIL] Conv1x1 [1,%d,1,%d] -> [1,%d,1,%d] | compile: %6.1f ms | load: %5.1f ms | eval: %.4f ms (%.2f TFLOPS) | err0=%.5f\n",
                ch_in, frames, ch_out, frames,
                kernel->stats().compile_ms, kernel->stats().load_ms,
                avg_ms, tflops, err0);
    return true;
}

} // namespace

int main(int argc, char** argv) {
    std::printf("=== ku-seu ANE Hardware Probe (Direct _ANEInMemoryModel / MIL 1.3) ===\n");

    auto& rt = kuseu::ane::AneRuntime::instance();
    if (!rt.init()) {
        std::fprintf(stderr, "ERROR: Could not initialize private AppleNeuralEngine.framework\n");
        return 1;
    }
    std::printf("AppleNeuralEngine.framework initialized successfully.\n\n");

    // Benchmark DiffSinger-representative shapes:
    // - hidden_size = 384 (Chiaki acoustic/variance transformer/WaveNet channels)
    // - 64 frames  ≈ 0.74 s at 44.1kHz / hop 512
    // - 256 frames ≈ 2.97 s (typical vocal phrase)
    // - 512 frames ≈ 5.94 s (long Broadway phrase)
    std::printf("Running DiffSinger-shaped FP16 ANE MIL benchmarks (100 iters each):\n");
    bool ok = true;
    ok &= run_conv1x1_bench(384, 384, 64, 100);
    ok &= run_conv1x1_bench(384, 384, 256, 100);
    ok &= run_conv1x1_bench(384, 512, 256, 100);
    ok &= run_conv1x1_bench(512, 128, 512, 100);

    if (argc > 1) {
        std::printf("\nInspecting OpenUtau DiffSinger Voicebank: %s\n", argv[1]);
        auto vb = kuseu::diffsinger::load_voicebank(argv[1]);
        if (!vb) {
            std::fprintf(stderr, "  Could not load voicebank (missing dsconfig.yaml)\n");
            return 2;
        }
        std::printf("  Name:         %s (%s)\n", vb->name.c_str(), vb->singer_type.c_str());
        std::printf("  Phonemizer:   %s\n", vb->default_phonemizer.c_str());
        std::printf("  Acoustic:     %s\n", vb->acoustic_model.c_str());
        std::printf("  Vocoder:      %s (%s)\n", vb->vocoder.name.c_str(), vb->vocoder.model_path.c_str());
        std::printf("  Specs:        hidden=%d, sr=%d, hop=%d, mel=%d, langs=%d\n",
                    vb->hidden_size, vb->sample_rate, vb->hop_size, vb->num_mel_bins, vb->num_lang);
        std::printf("  Dictionaries: %zu languages loaded\n", vb->dictionaries.size());
    }

    return ok ? 0 : 1;
}
