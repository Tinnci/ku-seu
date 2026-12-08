#pragma once

#include <Accelerate/Accelerate.h>
#include <algorithm>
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
    float max_f0_hz = 2490.0f; // Supports PC-NSF-HiFiGAN extended soprano range up to D#7 (2489 Hz)
    bool mini_nsf = true;      // PC-NSF-HiFiGAN MiniNSF mode (anti-aliased harmonic cutoff ON by default)
    // Exact weights extracted from vocoder ONNX (generator.m_source.l_linear)
    std::vector<float> linear_weight; // size = harmonic_num + 1
    float linear_bias = 0.0f;
};

inline std::vector<float> synthesize_nsf_source(
    const float* f0_frames,
    int num_frames,
    const NsfSourceConfig& cfg,
    uint32_t seed = 42) {
    if (num_frames <= 0 || cfg.hop_size <= 0) return {};
    const int n_samples = num_frames * cfg.hop_size;
    const int n_harm = cfg.harmonic_num + 1;
    std::vector<float> out(static_cast<size_t>(n_samples), cfg.linear_bias);

    // 1. UV-safe F0 upsampling: only linearly interpolate when BOTH frames are voiced!
    //    Across unvoiced/voiced boundaries (0 Hz <-> voiced), step cleanly so we NEVER
    //    generate metallic 0->F0 chirp sweeps across all 9 harmonics!
    std::vector<float> f0_up(static_cast<size_t>(n_samples), 0.0f);
    for (int t = 0; t < num_frames; ++t) {
        const float f_cur = f0_frames[t];
        const float f_nxt = (t + 1 < num_frames) ? f0_frames[t + 1] : f_cur;
        const bool both_voiced = (f_cur > cfg.voiced_threshold) && (f_nxt > cfg.voiced_threshold);
        for (int s = 0; s < cfg.hop_size; ++s) {
            if (both_voiced) {
                const float alpha = static_cast<float>(s) / static_cast<float>(cfg.hop_size);
                f0_up[static_cast<size_t>(t * cfg.hop_size + s)] = f_cur + alpha * (f_nxt - f_cur);
            } else {
                f0_up[static_cast<size_t>(t * cfg.hop_size + s)] = f_cur;
            }
        }
    }

    // 1b. Build 32-sample raised-cosine V/UV amplitude envelope so harmonics and noise floor
    //     ramp smoothly (0->1 on UV->V onset, 1->0 on V->UV offset) with zero step clicks.
    constexpr int kFadeSamples = 32;
    constexpr float kPi = 3.14159265358979323846f;
    std::vector<float> voiced_env(static_cast<size_t>(n_samples), 0.0f);
    for (int i = 0; i < n_samples;) {
        if (f0_up[static_cast<size_t>(i)] <= cfg.voiced_threshold) {
            ++i;
            continue;
        }
        const int run_start = i;
        while (i < n_samples && f0_up[static_cast<size_t>(i)] > cfg.voiced_threshold) {
            voiced_env[static_cast<size_t>(i)] = 1.0f;
            ++i;
        }
        const int run_end = i;
        const int run_len = run_end - run_start;
        const bool has_onset = (run_start > 0);
        const bool has_offset = (run_end < n_samples);

        int ramp_in = 0;
        int ramp_out = 0;
        if (has_onset && has_offset) {
            ramp_in = std::min(kFadeSamples, run_len / 2);
            ramp_out = std::min(kFadeSamples, run_len - ramp_in);
        } else if (has_onset) {
            ramp_in = std::min(kFadeSamples, run_len);
        } else if (has_offset) {
            ramp_out = std::min(kFadeSamples, run_len);
        }

        for (int k = 0; k < ramp_in; ++k) {
            const float t = static_cast<float>(k) / static_cast<float>(ramp_in);
            voiced_env[static_cast<size_t>(run_start + k)] = 0.5f * (1.0f - std::cos(kPi * t));
        }
        for (int k = 0; k < ramp_out; ++k) {
            const float t = static_cast<float>(k + 1) / static_cast<float>(ramp_out);
            voiced_env[static_cast<size_t>(run_end - ramp_out + k)] = 0.5f * (1.0f + std::cos(kPi * t));
        }
    }

    std::mt19937 rng(seed);
    std::normal_distribution<float> norm(0.0f, 1.0f);
    std::uniform_real_distribution<double> uni01(0.0, 1.0);

    std::vector<float> phase_buf(static_cast<size_t>(n_samples));
    std::vector<float> sin_buf(static_cast<size_t>(n_samples));
    const float two_pi = 6.28318530717958647692f;
    const float inv_sr = 1.0f / static_cast<float>(cfg.sample_rate);
    const float unvoiced_std = cfg.sine_amp / 3.0f;
    const float nyq_lo = static_cast<float>(cfg.sample_rate) * 0.44f;
    const float nyq_hi = static_cast<float>(cfg.sample_rate) * 0.48f;
    const float inv_nyq_span = 1.0f / std::max(1.0f, nyq_hi - nyq_lo);

    // 2. Accumulate phase per harmonic with random initial phase for h >= 1 (matches OpenUtau SineGen,
    //    breaking coherent sawtooth/buzzing impulse trains that cause metallic vocal timbre!)
    for (int h = 0; h < n_harm; ++h) {
        const float mult = static_cast<float>(h + 1);
        const float w_h = (static_cast<size_t>(h) < cfg.linear_weight.size())
                              ? cfg.linear_weight[static_cast<size_t>(h)]
                              : (1.0f / static_cast<float>(n_harm));
        double acc = (h == 0) ? 0.0 : uni01(rng);
        for (int i = 0; i < n_samples; ++i) {
            const float f0_i = std::min(f0_up[static_cast<size_t>(i)], cfg.max_f0_hz);
            acc += static_cast<double>(f0_i * mult * inv_sr);
            acc -= std::floor(acc);
            phase_buf[static_cast<size_t>(i)] = static_cast<float>(acc) * two_pi;
        }
        int cnt = n_samples;
        vvsinf(sin_buf.data(), phase_buf.data(), &cnt);

        for (int i = 0; i < n_samples; ++i) {
            const float f0_i = std::min(f0_up[static_cast<size_t>(i)], cfg.max_f0_hz);
            const float env = voiced_env[static_cast<size_t>(i)];
            // Smooth raised-cosine Nyquist taper between 0.44*sr and 0.48*sr prevents metallic
            // harmonic on/off modulation during high-pitch vibrato/portamento.
            float nyq_gain = 1.0f;
            if (cfg.mini_nsf) {
                const float harm_hz = f0_i * mult;
                if (harm_hz >= nyq_hi) {
                    nyq_gain = 0.0f;
                } else if (harm_hz > nyq_lo) {
                    const float t = (harm_hz - nyq_lo) * inv_nyq_span;
                    nyq_gain = 0.5f * (1.0f + std::cos(kPi * t));
                }
            }
            const float n_amp = unvoiced_std + env * (cfg.noise_std - unvoiced_std);
            const float s_val = sin_buf[static_cast<size_t>(i)] * (cfg.sine_amp * env * nyq_gain)
                              + norm(rng) * n_amp;
            out[static_cast<size_t>(i)] += s_val * w_h;
        }
    }

    // 3. Final vectorized tanh activation
    int cnt = n_samples;
    vvtanhf(out.data(), out.data(), &cnt);
    return out;
}

// Formant-preserving mel-frequency warping (PC-NSF-HiFiGAN style):
// Shifts vocal tract formants by `semitones` without changing F0 pitch.
inline void warp_mel_formants(float* mel_rm, int num_frames, int n_mels, float semitones) {
    if (!mel_rm || num_frames <= 0 || n_mels <= 1 || std::fabs(semitones) < 1e-3f) return;
    const float scale = std::pow(2.0f, -semitones / 12.0f);
    std::vector<float> tmp(static_cast<size_t>(n_mels));
    for (int f = 0; f < num_frames; ++f) {
        float* row = mel_rm + static_cast<size_t>(f) * n_mels;
        for (int m = 0; m < n_mels; ++m) {
            const float src = std::clamp(static_cast<float>(m) * scale, 0.0f, static_cast<float>(n_mels - 1));
            const int i0 = static_cast<int>(src);
            const int i1 = std::min(n_mels - 1, i0 + 1);
            const float frac = src - static_cast<float>(i0);
            tmp[static_cast<size_t>(m)] = row[i0] + frac * (row[i1] - row[i0]);
        }
        std::copy(tmp.begin(), tmp.end(), row);
    }
}

} // namespace kuseu::dsp
