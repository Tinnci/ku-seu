#include "kuseu/diffsinger/vocal_import.hpp"
#include "kuseu/diffsinger/hifisampler.hpp"

#include <algorithm>
#include <cmath>
#include <numeric>

namespace kuseu::diffsinger {

std::vector<float> VocalImporter::extract_f0_yin(
    const float* pcm,
    size_t num_samples,
    int sample_rate,
    int hop_size,
    float min_hz,
    float max_hz) {
    if (!pcm || num_samples < 1024 || sample_rate <= 0 || hop_size <= 0) return {};

    const int tau_min = std::max(2, static_cast<int>(sample_rate / std::max(50.0f, max_hz)));
    const int tau_max = std::min(1024, static_cast<int>(sample_rate / std::max(30.0f, min_hz)));
    const int win = tau_max * 2;
    const int n_frames = std::max(1, static_cast<int>((num_samples + hop_size - 1) / hop_size));

    std::vector<float> f0(static_cast<size_t>(n_frames), 0.0f);
    std::vector<float> diff(static_cast<size_t>(tau_max + 1), 0.0f);
    std::vector<float> cmnd(static_cast<size_t>(tau_max + 1), 1.0f);

    for (int f = 0; f < n_frames; ++f) {
        const size_t start = static_cast<size_t>(f) * hop_size;
        if (start + static_cast<size_t>(win) > num_samples) break;

        // Energy gate
        float energy = 0.0f;
        for (int i = 0; i < tau_max; ++i) {
            const float s = pcm[start + static_cast<size_t>(i)];
            energy += s * s;
        }
        const float rms = std::sqrt(energy / static_cast<float>(tau_max));
        if (rms < 0.012f) continue;

        // Difference function & cumulative mean normalized difference (YIN)
        diff[0] = 0.0f;
        cmnd[0] = 1.0f;
        float running = 0.0f;
        for (int tau = 1; tau <= tau_max; ++tau) {
            float d = 0.0f;
            for (int j = 0; j < tau_max; ++j) {
                const float delta = pcm[start + static_cast<size_t>(j)] -
                                    pcm[start + static_cast<size_t>(j + tau)];
                d += delta * delta;
            }
            diff[static_cast<size_t>(tau)] = d;
            running += d;
            cmnd[static_cast<size_t>(tau)] = (running > 1e-9f) ? (d * static_cast<float>(tau) / running) : 1.0f;
        }

        // First local minimum below YIN threshold (0.18)
        int best_tau = -1;
        for (int tau = tau_min; tau < tau_max; ++tau) {
            if (cmnd[static_cast<size_t>(tau)] < 0.18f) {
                while (tau + 1 < tau_max && cmnd[static_cast<size_t>(tau + 1)] < cmnd[static_cast<size_t>(tau)]) {
                    ++tau;
                }
                best_tau = tau;
                break;
            }
        }
        if (best_tau > tau_min && best_tau < tau_max) {
            // Parabolic interpolation for sub-sample F0 accuracy
            const float s0 = cmnd[static_cast<size_t>(best_tau - 1)];
            const float s1 = cmnd[static_cast<size_t>(best_tau)];
            const float s2 = cmnd[static_cast<size_t>(best_tau + 1)];
            const float denom = 2.0f * (2.0f * s1 - s2 - s0);
            const float shift = (std::fabs(denom) > 1e-6f) ? ((s0 - s2) / denom) : 0.0f;
            const float refined_tau = static_cast<float>(best_tau) + std::clamp(shift, -0.5f, 0.5f);
            f0[static_cast<size_t>(f)] = static_cast<float>(sample_rate) / refined_tau;
        }
    }
    return f0;
}

VocalImportResult VocalImporter::transcribe_dry_vocal(
    const std::filesystem::path& wav_path,
    double bpm,
    const std::string& default_lang) {
    VocalImportResult res;
    std::vector<float> pcm;
    int sr = 44100;
    if (!AneHiFiSampler::read_wav_mono(wav_path, pcm, sr) || pcm.empty()) return res;

    constexpr int hop = 512;
    res.duration_sec = static_cast<double>(pcm.size()) / static_cast<double>(sr);
    res.f0_contour_hz = extract_f0_yin(pcm.data(), pcm.size(), sr, hop);
    if (res.f0_contour_hz.empty()) return res;

    const double sec_per_frame = static_cast<double>(hop) / static_cast<double>(sr);
    const double ticks_per_sec = (std::max(20.0, bpm) / 60.0) * 480.0;

    // Segment contiguous voiced frames with stable MIDI pitch into UstxNotes
    int seg_start = -1;
    std::vector<float> seg_midis;
    int next_id = 0;

    auto flush_segment = [&](int seg_end) {
        if (seg_start < 0 || seg_midis.size() < 4) {
            seg_start = -1;
            seg_midis.clear();
            return;
        }
        std::vector<float> sorted = seg_midis;
        std::sort(sorted.begin(), sorted.end());
        const float med_midi = sorted[sorted.size() / 2];

        // Estimate vibrato depth from pitch deviation around median
        float var = 0.0f;
        for (float m : seg_midis) var += (m - med_midi) * (m - med_midi);
        const float std_st = std::sqrt(var / static_cast<float>(seg_midis.size()));

        UstxNote n;
        n.id = next_id++;
        n.position_ticks = static_cast<int64_t>(std::llround(seg_start * sec_per_frame * ticks_per_sec));
        n.duration_ticks = std::max<int64_t>(120, static_cast<int64_t>(
            std::llround((seg_end - seg_start) * sec_per_frame * ticks_per_sec)));
        n.midi_note = std::clamp(static_cast<int>(std::lround(med_midi)), 36, 96);
        n.lyric = "la";
        n.lang = default_lang;
        n.vibrato_depth = std::clamp(std_st * 1.2f, 0.05f, 0.80f);
        res.notes.push_back(std::move(n));
        seg_start = -1;
        seg_midis.clear();
    };

    for (size_t i = 0; i < res.f0_contour_hz.size(); ++i) {
        const float hz = res.f0_contour_hz[i];
        if (hz > 50.0f) {
            res.voiced_frames++;
            const float mf = 69.0f + 12.0f * std::log2(hz / 440.0f);
            if (seg_start < 0) {
                seg_start = static_cast<int>(i);
                seg_midis.push_back(mf);
            } else {
                const float cur_mean = std::accumulate(seg_midis.begin(), seg_midis.end(), 0.0f) /
                                       static_cast<float>(seg_midis.size());
                if (std::fabs(mf - cur_mean) > 0.85f) {
                    flush_segment(static_cast<int>(i));
                    seg_start = static_cast<int>(i);
                    seg_midis.push_back(mf);
                } else {
                    seg_midis.push_back(mf);
                }
            }
        } else {
            flush_segment(static_cast<int>(i));
        }
    }
    flush_segment(static_cast<int>(res.f0_contour_hz.size()));
    return res;
}

std::vector<float> VocalImporter::extract_timbre_embedding(
    const std::filesystem::path& ref_wav_path,
    size_t embed_dim) {
    std::vector<float> pcm;
    int sr = 44100;
    if (!AneHiFiSampler::read_wav_mono(ref_wav_path, pcm, sr) || pcm.empty() || embed_dim == 0) {
        return {};
    }

    // Use up to first 6 seconds of reference dry vocal (SPSinger 5s short-prompt paradigm)
    const size_t max_samples = std::min(pcm.size(), static_cast<size_t>(sr) * 6);
    auto mel = AneHiFiSampler::extract_log_mel_128(pcm.data(), max_samples, sr, 2048, 512, 128);
    const size_t n_frames = mel.size() / 128;
    if (n_frames == 0) return {};

    // Compute global mean (first 128 dims) + local temporal variance (next 128 dims)
    std::vector<float> mean(128, 0.0f), var(128, 0.0f);
    for (size_t f = 0; f < n_frames; ++f) {
        for (size_t m = 0; m < 128; ++m) mean[m] += mel[f * 128 + m];
    }
    for (size_t m = 0; m < 128; ++m) mean[m] /= static_cast<float>(n_frames);
    for (size_t f = 0; f < n_frames; ++f) {
        for (size_t m = 0; m < 128; ++m) {
            const float d = mel[f * 128 + m] - mean[m];
            var[m] += d * d;
        }
    }
    for (size_t m = 0; m < 128; ++m) var[m] = std::sqrt(var[m] / static_cast<float>(n_frames));

    std::vector<float> emb(embed_dim, 0.0f);
    for (size_t i = 0; i < embed_dim; ++i) {
        emb[i] = (i < 128) ? (mean[i] * 0.1f) : (var[i % 128] * 0.25f);
    }
    // L2 normalize to match DiffSinger speaker embedding manifold scale
    float norm_sq = 0.0f;
    for (float v : emb) norm_sq += v * v;
    const float inv_n = 1.0f / std::max(1e-6f, std::sqrt(norm_sq));
    for (float& v : emb) v *= inv_n;
    return emb;
}

} // namespace kuseu::diffsinger
