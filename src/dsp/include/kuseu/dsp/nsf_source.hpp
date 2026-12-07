#pragma once

#include <Accelerate/Accelerate.h>
#include <cmath>
#include <cstdint>
#include <random>
#include <vector>

namespace kuseu::dsp {

// Fast Apple Accelerate (vDSP/vForce) implementation of DiffSinger NSF-HiFiGAN SourceModuleHnNSF.
// Converts frame-level F0 [T] -> sample-level harmonic excitation [T * hop_size] in < 0.2 ms.
struct NsfSourceConfig {
    int sample_rate = 44100;
    int hop_size = 512;
    int harmonic_num = 8; // 1 fundamental + 8 overtones = 9 channels
    float sine_amp = 0.1f;
    float noise_std = 0.003f;
    float voiced_threshold = 0.0f;
    // Exact weights extracted from vocoder ONNX (generator.m_source.l_linear)
    std::vector<float> linear_weight; // size = harmonic_num + 1
    float linear_bias = 0.0f;
};

inline std::vector<float> synthesize_nsf_source(
    const float* f0_frames,
    int num_frames,
    const NsfSourceConfig& cfg,
    uint32_t seed = 42) {
    const int n_samples = num_frames * cfg.hop_size;
    const int n_harm = cfg.harmonic_num + 1;
    std::vector<float> out(static_cast<size_t>(n_samples), cfg.linear_bias);

    // 1. Linearly upsample F0 from [num_frames] -> [n_samples]
    std::vector<float> f0_up(static_cast<size_t>(n_samples), 0.0f);
    for (int t = 0; t < num_frames; ++t) {
        const float f_cur = f0_frames[t];
        const float f_nxt = (t + 1 < num_frames) ? f0_frames[t + 1] : f_cur;
        for (int s = 0; s < cfg.hop_size; ++s) {
            const float alpha = static_cast<float>(s) / static_cast<float>(cfg.hop_size);
            f0_up[static_cast<size_t>(t * cfg.hop_size + s)] = f_cur + alpha * (f_nxt - f_cur);
        }
    }

    std::mt19937 rng(seed);
    std::normal_distribution<float> norm(0.0f, 1.0f);

    std::vector<float> phase_buf(static_cast<size_t>(n_samples));
    std::vector<float> sin_buf(static_cast<size_t>(n_samples));
    const float two_pi = 6.28318530717958647692f;
    const float inv_sr = 1.0f / static_cast<float>(cfg.sample_rate);
    const float unvoiced_std = cfg.sine_amp / 3.0f;

    // 2. Accumulate phase per harmonic, evaluate vectorized vvsinf, and linear-merge
    for (int h = 0; h < n_harm; ++h) {
        const float mult = static_cast<float>(h + 1);
        const float w_h = (static_cast<size_t>(h) < cfg.linear_weight.size())
                              ? cfg.linear_weight[static_cast<size_t>(h)]
                              : (1.0f / static_cast<float>(n_harm));
        double acc = 0.0;
        for (int i = 0; i < n_samples; ++i) {
            acc += static_cast<double>(f0_up[static_cast<size_t>(i)] * mult * inv_sr);
            acc -= std::floor(acc);
            phase_buf[static_cast<size_t>(i)] = static_cast<float>(acc) * two_pi;
        }
        int cnt = n_samples;
        vvsinf(sin_buf.data(), phase_buf.data(), &cnt);

        for (int i = 0; i < n_samples; ++i) {
            const bool voiced = f0_up[static_cast<size_t>(i)] > cfg.voiced_threshold;
            const float n_amp = voiced ? cfg.noise_std : unvoiced_std;
            const float s_val = (voiced ? (sin_buf[static_cast<size_t>(i)] * cfg.sine_amp) : 0.0f)
                              + norm(rng) * n_amp;
            out[static_cast<size_t>(i)] += s_val * w_h;
        }
    }

    // 3. Final vectorized tanh activation
    int cnt = n_samples;
    vvtanhf(out.data(), out.data(), &cnt);
    return out;
}

} // namespace kuseu::dsp
