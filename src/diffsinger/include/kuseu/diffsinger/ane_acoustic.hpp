#pragma once

#include "kuseu/ane/ane_runtime.hpp"

#include <cstdint>
#include <filesystem>
#include <memory>
#include <vector>

namespace kuseu::diffsinger {

// Apple Neural Engine 6-layer LynxNet2 acoustic diffusion engine.
// Loads compiled ANE MIL 1.3 denoiser + exact diffusion_embedding weights (time_embed.bin).
// Runs N-step Euler rectified-flow denoising in ~1.25 ms/step (7.09 TFLOPS on Apple M6)
// with arbitrary-length chunked overlap-add and exact mel denormalization.
class AneAcousticEngine {
public:
    bool load(const std::filesystem::path& compiled_acoustic_dir);
    bool is_loaded() const noexcept { return kernel_ != nullptr; }
    bool has_time_embed() const noexcept { return !te_freqs_.empty(); }

    struct DiffusionStats {
        double total_ms = 0.0;
        double per_step_ms = 0.0;
        int steps = 0;
        int frames = 0;
        int chunks = 0;
    };

    // Single-chunk fixed-size [768, frames_] sampling (used by benchmark & unit tests).
    std::vector<float> sample_mel(
        const float* cond_channel_first,
        int steps = 20,
        uint32_t seed = 42,
        DiffusionStats* out_stats = nullptr);

    // Full arbitrary-length diffusion from acoustic frontend outputs:
    //   cond_cf : [768, num_frames] channel-first float32
    //   x_init  : [128, num_frames] channel-first float32 (shallow diffusion start; may be nullptr -> Gaussian noise)
    //   depth   : [0..1] diffusion depth (1.0 = full diffusion from t=0..1)
    // Returns denormalized mel_row_major [num_frames, 128] ready for AneVocoder!
    std::vector<float> sample_mel_arbitrary(
        const float* cond_cf,
        const float* x_init_cf,
        int num_frames,
        int steps = 20,
        float depth = 1.0f,
        uint32_t seed = 42,
        DiffusionStats* out_stats = nullptr);

    int frames() const noexcept { return frames_; }

private:
    void compute_time_embed(float t_norm, float* out_768) const;

    std::unique_ptr<ane::AneKernel> kernel_;
    int frames_ = 256;
    int overlap_frames_ = 32;

    // Exact diffusion_embedding & mel denorm parameters from time_embed.bin
    float t_scale_ = 1000.0f;
    float mel_scale_ = 6.0f;
    float mel_bias_ = -6.0f;
    std::vector<float> te_freqs_; // [384]
    std::vector<float> te_w1_;    // [3072, 768]
    std::vector<float> te_b1_;    // [3072]
    std::vector<float> te_w3_;    // [768, 3072]
    std::vector<float> te_b3_;    // [768]
};

} // namespace kuseu::diffsinger
