#include "kuseu/diffsinger/ane_vocoder.hpp"
#include "kuseu/dsp/wav_writer.hpp"

#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <vector>

namespace {

std::vector<float> read_f32(const std::filesystem::path& p) {
    std::ifstream in(p, std::ios::binary | std::ios::ate);
    if (!in) return {};
    const auto sz = in.tellg();
    std::vector<float> v(static_cast<size_t>(sz) / sizeof(float));
    in.seekg(0, std::ios::beg);
    in.read(reinterpret_cast<char*>(v.data()), static_cast<std::streamsize>(v.size() * sizeof(float)));
    return v;
}

} // namespace

int main(int argc, char** argv) {
    if (argc < 5) {
        std::fprintf(stderr, "Usage: %s <compiled_vocoder_dir> <mel.bin> <f0.bin> <out.wav>\n", argv[0]);
        return 1;
    }

    const std::filesystem::path voc_dir(argv[1]);
    const std::filesystem::path mel_path(argv[2]);
    const std::filesystem::path f0_path(argv[3]);
    const std::filesystem::path wav_path(argv[4]);

    auto mel = read_f32(mel_path);
    auto f0 = read_f32(f0_path);
    if (mel.empty() || f0.empty() || mel.size() != f0.size() * 128) {
        std::fprintf(stderr, "ERROR: Invalid mel (%zu floats) or f0 (%zu floats)\n", mel.size(), f0.size());
        return 2;
    }
    const int num_frames = static_cast<int>(f0.size());

    kuseu::diffsinger::AneVocoder vocoder;
    if (!vocoder.load(voc_dir)) {
        std::fprintf(stderr, "ERROR: Failed to load ANE vocoder from %s\n", voc_dir.c_str());
        return 3;
    }

    kuseu::diffsinger::AneVocoder::SynthStats stats{};
    auto pcm = vocoder.synthesize(mel.data(), f0.data(), num_frames, &stats);
    if (pcm.empty()) {
        std::fprintf(stderr, "ERROR: ANE synthesis returned empty PCM\n");
        return 4;
    }

    if (!kuseu::dsp::write_wav_pcm16(wav_path, pcm.data(), pcm.size(), 44100)) {
        std::fprintf(stderr, "ERROR: Failed to write WAV to %s\n", wav_path.c_str());
        return 5;
    }

    const double audio_sec = static_cast<double>(pcm.size()) / 44100.0;
    const double total_ms = stats.nsf_ms + stats.ane_ms;
    std::printf("=== ku-seu Overlap-Add ANE Vocoder Synthesis Complete ===\n");
    std::printf("  Input Frames  : %d (%.2f s @ 44.1 kHz, %d ANE chunks)\n", num_frames, audio_sec, stats.chunks);
    std::printf("  NSF Source    : %.2f ms (Accelerate/vDSP)\n", stats.nsf_ms);
    std::printf("  ANE Vocoder   : %.2f ms (%.1fx real-time)\n", stats.ane_ms, (audio_sec * 1000.0) / stats.ane_ms);
    std::printf("  Total E2E     : %.2f ms (%.1fx real-time)\n", total_ms, (audio_sec * 1000.0) / total_ms);
    std::printf("  Output WAV    : %s (%zu samples)\n", wav_path.c_str(), pcm.size());
    return 0;
}
