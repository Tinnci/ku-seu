#include "kuseu/diffsinger/vocal_import.hpp"
#include "kuseu/diffsinger/hifisampler.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <numeric>

#ifdef KUSEU_HAS_ONNXRUNTIME
#include <onnxruntime_cxx_api.h>
#endif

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
    size_t embed_dim,
    const std::filesystem::path& encoder_onnx,
    bool* out_used_neural_encoder) {
    if (out_used_neural_encoder) *out_used_neural_encoder = false;
    std::vector<float> pcm;
    int sr = 44100;
    if (!AneHiFiSampler::read_wav_mono(ref_wav_path, pcm, sr) || pcm.empty() || embed_dim == 0) {
        return {};
    }

    // Use up to first 6 seconds of reference dry vocal (SPSinger / ECAPA-TDNN 5s prompt)
    const size_t max_samples = std::min(pcm.size(), static_cast<size_t>(sr) * 6);

#ifdef KUSEU_HAS_ONNXRUNTIME
    // Auto-discover ECAPA-TDNN / CAM++ ONNX checkpoint if caller did not pass an explicit path
    namespace fs = std::filesystem;
    fs::path enc_path = encoder_onnx;
    if (enc_path.empty()) {
        if (const char* home = std::getenv("HOME")) {
            for (const char* cand : {
                "dev/ku-seu/.cache/campplus.onnx",
                "dev/ku-seu/.cache/ecapa_tdnn.onnx",
                "dev/ku-seu/.cache/speaker_encoder.onnx"
            }) {
                fs::path p = fs::path(home) / cand;
                if (fs::exists(p)) { enc_path = p; break; }
            }
        }
    }
    if (!enc_path.empty() && fs::exists(enc_path)) {
        try {
            auto mel80 = AneHiFiSampler::extract_log_mel_128(pcm.data(), max_samples, sr, 2048, 512, 80);
            const int64_t n_frames = static_cast<int64_t>(mel80.size() / 80);
            if (n_frames > 4) {
                Ort::Env env(ORT_LOGGING_LEVEL_ERROR, "kuseu_spk");
                Ort::SessionOptions opts;
                opts.SetIntraOpNumThreads(2);
                Ort::Session sess(env, enc_path.c_str(), opts);
                Ort::AllocatorWithDefaultOptions alloc;
                auto in_name = sess.GetInputNameAllocated(0, alloc);
                auto out_name = sess.GetOutputNameAllocated(0, alloc);
                Ort::MemoryInfo mem = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
                const int64_t shape[3] = {1, n_frames, 80};
                auto in_tensor = Ort::Value::CreateTensor<float>(mem, mel80.data(), mel80.size(), shape, 3);
                const char* in_names[] = {in_name.get()};
                const char* out_names[] = {out_name.get()};
                auto outs = sess.Run(Ort::RunOptions{nullptr}, in_names, &in_tensor, 1, out_names, 1);
                const auto out_info = outs[0].GetTensorTypeAndShapeInfo();
                const size_t raw_dim = out_info.GetElementCount();
                const float* raw_ptr = outs[0].GetTensorData<float>();
                if (raw_dim > 0 && raw_ptr) {
                    std::vector<float> emb(embed_dim, 0.0f);
                    for (size_t i = 0; i < embed_dim; ++i) {
                        emb[i] = raw_ptr[i % raw_dim];
                    }
                    float n2 = 0.0f;
                    for (float v : emb) n2 += v * v;
                    const float inv_n = 1.0f / std::max(1e-6f, std::sqrt(n2));
                    for (float& v : emb) v *= inv_n;
                    if (out_used_neural_encoder) *out_used_neural_encoder = true;
                    return emb;
                }
            }
        } catch (...) {
            // Fall through cleanly to Attentive Statistics Pooling (ASP) fallback
        }
    }
#else
    (void)encoder_onnx;
#endif

    // Upgraded Fallback: Energy-Weighted Attentive Statistics Pooling (ASP: mean + std + delta)
    auto mel = AneHiFiSampler::extract_log_mel_128(pcm.data(), max_samples, sr, 2048, 512, 128);
    const size_t n_frames = mel.size() / 128;
    if (n_frames == 0) return {};

    std::vector<float> weights(n_frames, 1.0f);
    float wsum = 0.0f;
    for (size_t f = 0; f < n_frames; ++f) {
        float frame_e = 0.0f;
        for (size_t m = 0; m < 128; ++m) frame_e += mel[f * 128 + m];
        // Softmax-style voiced energy attention weight
        weights[f] = std::exp(std::clamp((frame_e / 128.0f + 8.0f) * 0.25f, -4.0f, 4.0f));
        wsum += weights[f];
    }
    for (float& w : weights) w /= std::max(1e-6f, wsum);

    std::vector<float> mean(128, 0.0f), var(128, 0.0f);
    for (size_t f = 0; f < n_frames; ++f) {
        for (size_t m = 0; m < 128; ++m) mean[m] += weights[f] * mel[f * 128 + m];
    }
    for (size_t f = 0; f < n_frames; ++f) {
        for (size_t m = 0; m < 128; ++m) {
            const float d = mel[f * 128 + m] - mean[m];
            var[m] += weights[f] * d * d;
        }
    }
    for (size_t m = 0; m < 128; ++m) var[m] = std::sqrt(var[m]);

    std::vector<float> emb(embed_dim, 0.0f);
    for (size_t i = 0; i < embed_dim; ++i) {
        emb[i] = (i < 128) ? (mean[i] * 0.1f) : (var[i % 128] * 0.25f);
    }
    float norm_sq = 0.0f;
    for (float v : emb) norm_sq += v * v;
    const float inv_n = 1.0f / std::max(1e-6f, std::sqrt(norm_sq));
    for (float& v : emb) v *= inv_n;
    return emb;
}

} // namespace kuseu::diffsinger
