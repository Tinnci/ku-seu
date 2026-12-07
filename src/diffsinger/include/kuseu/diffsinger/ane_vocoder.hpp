#pragma once

#include "kuseu/ane/ane_runtime.hpp"
#include "kuseu/dsp/nsf_source.hpp"

#include <filesystem>
#include <memory>
#include <vector>

namespace kuseu::diffsinger {

// Arbitrary-length, overlap-add Apple Neural Engine NSF-HiFiGAN Vocoder.
// Takes full-phrase mel [num_frames, 128] (row-major) + f0 [num_frames],
// synthesizes exact NSF harmonic source via Accelerate/vDSP, and runs
// chunked ANE MIL 1.3 inference with raised-cosine overlap-add crossfading.
class AneVocoder {
public:
    bool load(const std::filesystem::path& compiled_mil_dir);
    bool is_loaded() const noexcept { return kernel_ != nullptr; }

    struct SynthStats {
        double nsf_ms = 0.0;
        double ane_ms = 0.0;
        int chunks = 0;
        int output_samples = 0;
    };

    // mel_row_major: [num_frames, 128] float32 (OpenUtau / DiffSinger acoustic output layout)
    // f0_frames:     [num_frames] float32 (Hz; 0 for unvoiced)
    // Returns mono 44.1 kHz PCM [num_frames * hop_size].
    std::vector<float> synthesize(
        const float* mel_row_major,
        const float* f0_frames,
        int num_frames,
        SynthStats* out_stats = nullptr);

    int chunk_frames() const noexcept { return chunk_frames_; }
    int hop_size() const noexcept { return hop_size_; }

private:
    std::unique_ptr<ane::AneKernel> kernel_;
    dsp::NsfSourceConfig nsf_cfg_{};
    int chunk_frames_ = 32;
    int hop_size_ = 512;
    int overlap_frames_ = 8; // 8 frames (92.8 ms) crossfade overlap
};

} // namespace kuseu::diffsinger
