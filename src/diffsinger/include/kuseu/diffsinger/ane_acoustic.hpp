#pragma once

#include "kuseu/ane/ane_runtime.hpp"

#include <cstdint>
#include <filesystem>
#include <memory>
#include <vector>

namespace kuseu::diffsinger {

// Apple Neural Engine 6-layer LynxNet2 acoustic diffusion engine.
// Runs N-step Euler / rectified-flow denoising in ~1.3 ms/step (7.09 TFLOPS on Apple M6).
class AneAcousticEngine {
public:
    bool load(const std::filesystem::path& compiled_acoustic_dir);
    bool is_loaded() const noexcept { return kernel_ != nullptr; }

    struct DiffusionStats {
        double total_ms = 0.0;
        double per_step_ms = 0.0;
        int steps = 0;
        int frames = 0;
    };

    // cond_channel_first: [768, frames] float32 conditioning (encoder_out + speaker + f0 + variance).
    // Returns mel_row_major [frames, 128] float32 ready for AneVocoder::synthesize().
    std::vector<float> sample_mel(
        const float* cond_channel_first,
        int steps = 20,
        uint32_t seed = 42,
        DiffusionStats* out_stats = nullptr);

    int frames() const noexcept { return frames_; }

private:
    std::unique_ptr<ane::AneKernel> kernel_;
    int frames_ = 256;
};

} // namespace kuseu::diffsinger
