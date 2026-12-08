#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <string>
#include <vector>

namespace kuseu::dsp {

enum class LoudnessStandard {
    Off = 0,       // Measure only (no gain/limiting applied)
    VocalStem = 1, // DAW vocal stem: -16.0 LUFS, <= -1.0 dBTP (default)
    EbuR128 = 2,   // EBU R128 (Europe/Intl broadcast): -23.0 LUFS, <= -1.0 dBTP
    AtscA85 = 3,   // ATSC A/85 (North America CALM Act): -24.0 LKFS, <= -2.0 dBTP
    Gyt262 = 4,    // GY/T 262-2012 (China broadcast): -24.0 LKFS, <= -2.0 dBTP
    Streaming = 5, // AES TD1008 / Streaming master: -14.0 LUFS, <= -1.0 dBTP
};

struct LoudnessSpec {
    const char* name = "vocal_stem";
    double target_lufs = -16.0;
    double max_true_peak_dbtp = -1.0;
    double tolerance_lu = 1.0;
};

inline LoudnessSpec loudness_spec(LoudnessStandard std) noexcept {
    switch (std) {
        case LoudnessStandard::Off:       return {"off", -16.0, 0.0, 99.0};
        case LoudnessStandard::VocalStem: return {"vocal_stem", -16.0, -1.0, 1.0};
        case LoudnessStandard::EbuR128:   return {"ebu_r128", -23.0, -1.0, 0.5};
        case LoudnessStandard::AtscA85:   return {"atsc_a85", -24.0, -2.0, 1.0};
        case LoudnessStandard::Gyt262:    return {"gyt_262", -24.0, -2.0, 1.0};
        case LoudnessStandard::Streaming: return {"streaming", -14.0, -1.0, 1.0};
    }
    return {"vocal_stem", -16.0, -1.0, 1.0};
}

inline LoudnessStandard parse_loudness_standard(const std::string& s) noexcept {
    if (s == "off") return LoudnessStandard::Off;
    if (s == "ebu_r128" || s == "r128") return LoudnessStandard::EbuR128;
    if (s == "atsc_a85" || s == "a85") return LoudnessStandard::AtscA85;
    if (s == "gyt_262" || s == "gyt262") return LoudnessStandard::Gyt262;
    if (s == "streaming") return LoudnessStandard::Streaming;
    return LoudnessStandard::VocalStem;
}

struct AudioQualityReport {
    double integrated_lufs = -70.0;
    double true_peak_dbtp = -120.0;
    double sample_peak_dbfs = -120.0;
    double lra_lu = 0.0;
    double dc_offset = 0.0;
    int nan_count = 0;
    int clip_count = 0;
    int click_count = 0;
    bool compliant = true;
};

// Detects severe discontinuous click/pop / Overlap-Add seam glitches via 1st-order derivative spikes.
inline int detect_click_pop_spikes(const float* pcm, size_t n, float diff_threshold = 0.65f) noexcept {
    if (!pcm || n < 2) return 0;
    int spikes = 0;
    for (size_t i = 1; i < n; ++i) {
        if (std::isfinite(pcm[i]) && std::isfinite(pcm[i - 1])) {
            if (std::fabs(pcm[i] - pcm[i - 1]) > diff_threshold) {
                spikes++;
            }
        }
    }
    return spikes;
}

namespace detail {

struct Biquad {
    double b0 = 1.0, b1 = 0.0, b2 = 0.0;
    double a1 = 0.0, a2 = 0.0;
    double z1 = 0.0, z2 = 0.0;

    inline double process(double x) noexcept {
        const double y = b0 * x + z1;
        z1 = b1 * x - a1 * y + z2;
        z2 = b2 * x - a2 * y;
        return y;
    }
};

// Exact bilinear-transform ITU-R BS.1770-4 K-Weighting filters for any sample rate (44.1 / 48 / 96 kHz).
inline void make_bs1770_k_weighting(double sr, Biquad& stage1_shelf, Biquad& stage2_hp) noexcept {
    constexpr double kPi = 3.14159265358979323846;

    // Stage 1: Acoustic head-effect high-shelf (+3.99984385 dB @ 1681.97445 Hz, Q = 0.70717524)
    {
        const double db = 3.999843853973347;
        const double f0 = 1681.974450955533;
        const double Q = 0.7071752369554196;
        const double K = std::tan(kPi * f0 / sr);
        const double Vh = std::pow(10.0, db / 20.0);
        const double Vb = std::pow(Vh, 0.4996667741545416);
        const double a0 = 1.0 + K / Q + K * K;
        stage1_shelf.b0 = (Vh + Vb * K / Q + K * K) / a0;
        stage1_shelf.b1 = 2.0 * (K * K - Vh) / a0;
        stage1_shelf.b2 = (Vh - Vb * K / Q + K * K) / a0;
        stage1_shelf.a1 = 2.0 * (K * K - 1.0) / a0;
        stage1_shelf.a2 = (1.0 - K / Q + K * K) / a0;
    }

    // Stage 2: RLB high-pass filter (f0 = 38.13547 Hz, Q = 0.50032704)
    {
        const double f0 = 38.13547087602444;
        const double Q = 0.5003270373238773;
        const double K = std::tan(kPi * f0 / sr);
        const double a0 = 1.0 + K / Q + K * K;
        stage2_hp.b0 = 1.0 / a0;
        stage2_hp.b1 = -2.0 / a0;
        stage2_hp.b2 = 1.0 / a0;
        stage2_hp.a1 = 2.0 * (K * K - 1.0) / a0;
        stage2_hp.a2 = (1.0 - K / Q + K * K) / a0;
    }
}

// 4x oversampled cubic Catmull-Rom inter-sample true peak estimator (ITU-R BS.1770-4 Annex 2 approximation).
inline double measure_true_peak_linear(const float* pcm, size_t n) noexcept {
    if (!pcm || n == 0) return 0.0;
    double peak = 0.0;
    for (size_t i = 0; i < n; ++i) {
        const double y1 = static_cast<double>(pcm[i]);
        peak = std::max(peak, std::fabs(y1));
        if (i >= 1 && i + 2 < n) {
            const double y0 = static_cast<double>(pcm[i - 1]);
            const double y2 = static_cast<double>(pcm[i + 1]);
            const double y3 = static_cast<double>(pcm[i + 2]);
            // Evaluate at fractional phases t = 0.25, 0.50, 0.75
            for (int k = 1; k <= 3; ++k) {
                const double t = 0.25 * static_cast<double>(k);
                const double t2 = t * t;
                const double t3 = t2 * t;
                const double v = 0.5 * ((2.0 * y1) +
                                        (-y0 + y2) * t +
                                        (2.0 * y0 - 5.0 * y1 + 4.0 * y2 - y3) * t2 +
                                        (-y0 + 3.0 * y1 - 3.0 * y2 + y3) * t3);
                peak = std::max(peak, std::fabs(v));
            }
        }
    }
    return peak;
}

} // namespace detail

// Full ITU-R BS.1770-4 / EBU R128 mono audio quality & loudness analyzer.
inline AudioQualityReport analyze_broadcast_audio(
    const float* pcm,
    size_t n,
    int sample_rate = 44100,
    LoudnessStandard standard = LoudnessStandard::VocalStem) {
    AudioQualityReport r{};
    if (!pcm || n == 0 || sample_rate <= 0) {
        r.compliant = false;
        return r;
    }

    double sum = 0.0;
    double spk = 0.0;
    for (size_t i = 0; i < n; ++i) {
        const float s = pcm[i];
        if (!std::isfinite(s)) {
            r.nan_count++;
            continue;
        }
        sum += static_cast<double>(s);
        const double a = std::fabs(static_cast<double>(s));
        spk = std::max(spk, a);
        if (a >= 0.9999) r.clip_count++;
    }
    r.dc_offset = sum / static_cast<double>(n);
    r.click_count = detect_click_pop_spikes(pcm, n);
    r.sample_peak_dbfs = (spk > 1e-9) ? (20.0 * std::log10(spk)) : -120.0;
    const double tpk = detail::measure_true_peak_linear(pcm, n);
    r.true_peak_dbtp = (tpk > 1e-9) ? (20.0 * std::log10(tpk)) : -120.0;

    // K-Weighting filtering
    detail::Biquad s1, s2;
    detail::make_bs1770_k_weighting(static_cast<double>(sample_rate), s1, s2);
    std::vector<double> kw_sq(n, 0.0);
    for (size_t i = 0; i < n; ++i) {
        const double x = std::isfinite(pcm[i]) ? static_cast<double>(pcm[i]) : 0.0;
        const double y = s2.process(s1.process(x));
        kw_sq[i] = y * y;
    }

    // 400 ms gating blocks with 75% overlap (100 ms step)
    const size_t block_len = std::max<size_t>(1, static_cast<size_t>(std::llround(0.400 * sample_rate)));
    const size_t hop_len = std::max<size_t>(1, static_cast<size_t>(std::llround(0.100 * sample_rate)));
    std::vector<double> block_ms;
    if (n < block_len) {
        double acc = 0.0;
        for (double v : kw_sq) acc += v;
        block_ms.push_back(acc / static_cast<double>(n));
    } else {
        for (size_t start = 0; start + block_len <= n; start += hop_len) {
            double acc = 0.0;
            for (size_t i = 0; i < block_len; ++i) acc += kw_sq[start + i];
            block_ms.push_back(acc / static_cast<double>(block_len));
        }
    }

    // Pass 1: Absolute gate (-70.0 LKFS)
    constexpr double kAbsGateLin = 1.17246e-7; // 10^((-70 + 0.691) / 10)
    double sum_abs = 0.0;
    size_t cnt_abs = 0;
    for (double z : block_ms) {
        if (z > kAbsGateLin) {
            sum_abs += z;
            cnt_abs++;
        }
    }
    if (cnt_abs > 0) {
        const double mean_abs = sum_abs / static_cast<double>(cnt_abs);
        const double rel_thresh = mean_abs * 0.1; // -10.0 LU relative gate
        double sum_rel = 0.0;
        size_t cnt_rel = 0;
        for (double z : block_ms) {
            if (z > rel_thresh && z > kAbsGateLin) {
                sum_rel += z;
                cnt_rel++;
            }
        }
        const double final_ms = (cnt_rel > 0) ? (sum_rel / static_cast<double>(cnt_rel)) : mean_abs;
        r.integrated_lufs = (final_ms > 1e-12) ? (-0.691 + 10.0 * std::log10(final_ms)) : -70.0;
    } else {
        r.integrated_lufs = -70.0;
    }

    // EBU Tech 3342 Loudness Range (LRA) over 3.0 s short-term blocks when duration >= 3 s
    const size_t st_len = static_cast<size_t>(std::llround(3.0 * sample_rate));
    if (n >= st_len) {
        std::vector<double> st_lufs;
        for (size_t start = 0; start + st_len <= n; start += hop_len) {
            double acc = 0.0;
            for (size_t i = 0; i < st_len; ++i) acc += kw_sq[start + i];
            const double ms = acc / static_cast<double>(st_len);
            if (ms > kAbsGateLin) {
                st_lufs.push_back(-0.691 + 10.0 * std::log10(ms));
            }
        }
        if (st_lufs.size() >= 2) {
            std::sort(st_lufs.begin(), st_lufs.end());
            const double p10 = st_lufs[static_cast<size_t>(st_lufs.size() * 0.10)];
            const double p95 = st_lufs[std::min(st_lufs.size() - 1, static_cast<size_t>(st_lufs.size() * 0.95))];
            r.lra_lu = std::max(0.0, p95 - p10);
        }
    }

    const auto spec = loudness_spec(standard);
    r.compliant = (r.nan_count == 0) &&
                  (r.click_count == 0) &&
                  (std::fabs(r.dc_offset) < 1e-2) &&
                  (standard == LoudnessStandard::Off ||
                   (r.true_peak_dbtp <= spec.max_true_peak_dbtp + 0.15 &&
                    std::fabs(r.integrated_lufs - spec.target_lufs) <= spec.tolerance_lu + 0.5));
    return r;
}

// Removes DC offset, sanitizes NaN/Inf, normalizes to target BS.1770-4 LUFS,
// and applies a smooth True-Peak brickwall soft limiter to guarantee <= max_true_peak_dbtp.
inline AudioQualityReport normalize_and_limit_broadcast(
    std::vector<float>& pcm,
    int sample_rate,
    LoudnessStandard standard) {
    if (pcm.empty() || sample_rate <= 0) return {};

    // 1. Sanitize NaN/Inf & remove DC offset
    double mean = 0.0;
    for (float& s : pcm) {
        if (!std::isfinite(s)) s = 0.0f;
        mean += static_cast<double>(s);
    }
    mean /= static_cast<double>(pcm.size());
    for (float& s : pcm) s = static_cast<float>(static_cast<double>(s) - mean);

    if (standard == LoudnessStandard::Off) {
        return analyze_broadcast_audio(pcm.data(), pcm.size(), sample_rate, standard);
    }

    const auto spec = loudness_spec(standard);
    const auto pre = analyze_broadcast_audio(pcm.data(), pcm.size(), sample_rate, standard);

    // 2. Apply LUFS target gain (skip if silence)
    if (pre.integrated_lufs > -60.0) {
        const double gain_db = std::clamp(spec.target_lufs - pre.integrated_lufs, -24.0, 24.0);
        const float gain_lin = static_cast<float>(std::pow(10.0, gain_db / 20.0));
        for (float& s : pcm) s *= gain_lin;
    }

    // 3. Smooth True-Peak Brickwall Soft Limiter (ceiling = spec.max_true_peak_dbtp)
    // Leaves headroom margin (-0.12 dB) so 4x oversampled inter-sample peaks stay strictly <= ceiling!
    const double ceil_lin = std::pow(10.0, (spec.max_true_peak_dbtp - 0.12) / 20.0);
    const double knee = ceil_lin * 0.82;
    const double span = std::max(1e-6, ceil_lin - knee);
    for (float& s : pcm) {
        const double x = static_cast<double>(s);
        const double ax = std::fabs(x);
        if (ax > knee) {
            const double y = knee + span * std::tanh((ax - knee) / span);
            s = static_cast<float>(x >= 0.0 ? y : -y);
        }
    }

    // 4. Final true-peak trim if any inter-sample overshoot remains
    const double final_tp = detail::measure_true_peak_linear(pcm.data(), pcm.size());
    const double strict_ceil = std::pow(10.0, spec.max_true_peak_dbtp / 20.0);
    if (final_tp > strict_ceil && final_tp > 1e-6) {
        const float trim = static_cast<float>((strict_ceil * 0.995) / final_tp);
        for (float& s : pcm) s *= trim;
    }

    return analyze_broadcast_audio(pcm.data(), pcm.size(), sample_rate, standard);
}

} // namespace kuseu::dsp
