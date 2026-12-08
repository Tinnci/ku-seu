#pragma once

#include "kuseu/ane/ane_runtime.hpp"

#include <cstdint>
#include <filesystem>
#include <memory>
#include <vector>

namespace kuseu::diffsinger {

enum class OdeSolver {
    Euler = 0,            // 1st-order Rectified Flow Euler (~1.3 ms/step on M6 ANE)
    Midpoint = 1,         // 2nd-order Runge-Kutta Midpoint ODE (high fidelity at 4-8 steps)
    Consistency1Step = 2, // Experimental 1-step Consistency / Rectified Flow jump (~1.3 ms total!)
    Consistency2Step = 3, // Experimental 2-step Heun predictor-corrector (~2.6 ms total!)
};

enum class RenderQuality {
    UltraFast = 0, // 2-step Consistency/Heun (~2.6 ms acoustic, experimental real-time!)
    LQ = 1,        // 6-step Rectified Flow Euler (~7.8 ms acoustic, live Auto-Render)
    MQ = 2,        // 8-step Rectified Flow Midpoint (balanced preview)
    HQ = 3,        // 20-step full diffusion/flow (studio export quality)
};

// Apple Neural Engine 6-layer LynxNet2 acoustic diffusion / rectified-flow engine.
// Loads compiled ANE MIL 1.3 denoiser + exact diffusion_embedding weights (time_embed.bin).
// Runs N-step Euler, Midpoint RK2, or 1-2 step Consistency/Heun ODE integration
// in ~1.25 ms/step (7.09 TFLOPS on Apple M6) with arbitrary-length overlap-add.
class AneAcousticEngine {
public:
    static int default_steps_for_quality(RenderQuality q) noexcept {
        switch (q) {
            case RenderQuality::UltraFast: return 2;
            case RenderQuality::LQ: return 6;
            case RenderQuality::MQ: return 8;
            case RenderQuality::HQ: return 20;
        }
        return 20;
    }

    static OdeSolver default_solver_for_quality(RenderQuality q) noexcept {
        if (q == RenderQuality::UltraFast) return OdeSolver::Consistency2Step;
        if (q == RenderQuality::MQ) return OdeSolver::Midpoint;
        return OdeSolver::Euler;
    }

    bool load(const std::filesystem::path& compiled_acoustic_dir);
    bool is_loaded() const noexcept { return kernel_ != nullptr; }
    bool has_time_embed() const noexcept { return !te_freqs_.empty(); }

    struct DiffusionStats {
        double total_ms = 0.0;
        double per_step_ms = 0.0;
        int steps = 0;
        int frames = 0;
        int chunks = 0;
        OdeSolver solver = OdeSolver::Euler;
    };

    // Single-chunk fixed-size [768, frames_] sampling (used by benchmark & unit tests).
    std::vector<float> sample_mel(
        const float* cond_channel_first,
        int steps = 20,
        uint32_t seed = 42,
        DiffusionStats* out_stats = nullptr);

    // Full arbitrary-length diffusion / rectified-flow sampling from acoustic frontend outputs:
    //   cond_cf : [768, num_frames] channel-first float32
    //   x_init  : [128, num_frames] channel-first float32 (shallow diffusion start; may be nullptr -> Gaussian noise)
    //   depth   : [0..1] diffusion depth (1.0 = full diffusion from t=0..1)
    //   solver  : Euler (1st-order) or Midpoint (2nd-order RK2 ODE)
    // Returns denormalized mel_row_major [num_frames, 128] ready for AneVocoder!
    std::vector<float> sample_mel_arbitrary(
        const float* cond_cf,
        const float* x_init_cf,
        int num_frames,
        int steps = 20,
        float depth = 1.0f,
        uint32_t seed = 42,
        DiffusionStats* out_stats = nullptr,
        OdeSolver solver = OdeSolver::Euler);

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
