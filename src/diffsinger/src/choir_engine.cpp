#include "kuseu/diffsinger/choir_engine.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>

namespace kuseu::diffsinger {

std::vector<ChoirVoiceSpec> AneChoirEngine::preset_voices(const std::string& preset_name) {
    if (preset_name == "satb_4") {
        return {
            {"Soprano",  0, +4.0f,  0.0f, -0.18f, +0.10f, -0.45f, 1.00f, ""},
            {"Alto",    -5, -5.0f, +9.0f, +0.08f, -0.05f, +0.45f, 0.90f, ""},
            {"Tenor",   -8, +6.0f, -8.0f, +0.28f, +0.05f, -0.75f, 0.85f, ""},
            {"Bass",   -12, -6.0f, +14.0f,+0.45f, +0.12f, +0.75f, 0.88f, ""},
        };
    }
    if (preset_name == "broadway_6") {
        return {
            {"Lead C",    0,  0.0f,   0.0f,  0.00f, +0.18f,  0.00f, 1.00f, ""},
            {"Double L",  0, -7.0f, -10.0f, -0.08f, +0.08f, -0.55f, 0.72f, ""},
            {"Double R",  0, +7.0f, +11.0f, +0.08f, +0.05f, +0.55f, 0.72f, ""},
            {"3rd Up L", +4, +5.0f, -14.0f, -0.14f,  0.00f, -0.80f, 0.65f, ""},
            {"5th Dn R", -5, -6.0f, +15.0f, +0.18f, -0.05f, +0.80f, 0.65f, ""},
            {"Oct Dn C",-12, +4.0f,  +8.0f, +0.35f, +0.10f,  0.00f, 0.60f, ""},
        };
    }
    if (preset_name == "cinematic_8") {
        return {
            {"Sop 1 L",  0, -5.0f,  -8.0f, -0.22f,  0.05f, -0.85f, 0.85f, ""},
            {"Sop 2 R",  0, +5.0f,  +9.0f, -0.15f,  0.00f, +0.85f, 0.85f, ""},
            {"Alt 1 L", -4, -7.0f, -14.0f,  0.05f, -0.08f, -0.60f, 0.80f, ""},
            {"Alt 2 R", -4, +6.0f, +12.0f,  0.10f, -0.05f, +0.60f, 0.80f, ""},
            {"Ten 1 L", -7, -6.0f, -11.0f,  0.26f,  0.04f, -0.35f, 0.78f, ""},
            {"Ten 2 R", -7, +8.0f, +16.0f,  0.32f,  0.06f, +0.35f, 0.78f, ""},
            {"Bas 1 L",-12, -5.0f,  -6.0f,  0.46f,  0.12f, -0.20f, 0.82f, ""},
            {"Bas 2 R",-12, +6.0f, +18.0f,  0.52f,  0.10f, +0.20f, 0.82f, ""},
        };
    }
    // Default: unison_4 lush ensemble stack
    return {
        {"Voice 1 L", 0, -8.0f, -12.0f, -0.12f, +0.06f, -0.70f, 0.90f, ""},
        {"Voice 2 C", 0,  0.0f,   0.0f,  0.00f, +0.10f, -0.15f, 1.00f, ""},
        {"Voice 3 C", 0, +4.0f,  +7.0f, +0.08f,  0.00f, +0.15f, 0.95f, ""},
        {"Voice 4 R", 0, +9.0f, +15.0f, +0.16f, -0.05f, +0.70f, 0.90f, ""},
    };
}

ChoirRenderResult AneChoirEngine::render_choir(
    FullDiffSingerEngine& engine,
    const std::vector<UstxNote>& base_notes,
    const GlobalSynthParams& base_params,
    const std::vector<ChoirVoiceSpec>& voices) {
    ChoirRenderResult out;
    if (base_notes.empty() || voices.empty() || !engine.is_loaded()) return out;

    const auto t0 = std::chrono::steady_clock::now();
    constexpr int sr = 44100;
    const float norm_scale = 1.0f / std::sqrt(static_cast<float>(voices.size()));

    int64_t min_start = INT64_MAX;
    int64_t max_end = 0;
    struct RenderedPart {
        std::shared_ptr<const dsp::RenderedPhrase> ph;
        float pan = 0.0f;
        float gain = 1.0f;
    };
    std::vector<RenderedPart> parts;
    parts.reserve(voices.size());

    for (const auto& v : voices) {
        std::vector<UstxNote> vnotes = base_notes;
        const int64_t shift_ticks = static_cast<int64_t>(
            std::llround((v.timing_offset_ms / 1000.0) * (base_params.bpm / 60.0) * 480.0));
        for (auto& n : vnotes) {
            n.position_ticks = std::max<int64_t>(0, n.position_ticks + shift_ticks);
            n.midi_note = std::clamp(n.midi_note + v.harmony_semitones, 36, 96);
            n.pitch_offset += v.detune_cents / 100.0f;
        }
        GlobalSynthParams vp = base_params;
        vp.gender_offset = std::clamp(base_params.gender_offset + v.gender_offset, -1.0f, 1.0f);
        vp.tension_offset = std::clamp(base_params.tension_offset + v.tension_offset, -1.0f, 1.0f);
        vp.loudness_standard = dsp::LoudnessStandard::Off; // Normalize once on final choir mix!
        if (!v.voice_color.empty()) vp.voice_color_a = v.voice_color;

        auto ph = engine.synthesize_notes(std::move(vnotes), vp, nullptr);
        if (!ph || ph->mono_pcm.empty()) continue;
        min_start = std::min(min_start, ph->start_sample);
        max_end = std::max(max_end, ph->start_sample + static_cast<int64_t>(ph->mono_pcm.size()));
        parts.push_back({std::move(ph), std::clamp(v.pan, -1.0f, 1.0f), v.gain * norm_scale});
    }

    if (parts.empty() || max_end <= min_start) return out;
    const size_t total_len = static_cast<size_t>(max_end - min_start);
    out.stereo_l.assign(total_len, 0.0f);
    out.stereo_r.assign(total_len, 0.0f);
    std::vector<float> mono(total_len, 0.0f);

    constexpr float kHalfPi = 1.5707963267948966f;
    for (const auto& p : parts) {
        const float angle = (p.pan + 1.0f) * 0.5f * kHalfPi;
        const float gL = std::cos(angle) * p.gain;
        const float gR = std::sin(angle) * p.gain;
        const size_t off = static_cast<size_t>(p.ph->start_sample - min_start);
        for (size_t i = 0; i < p.ph->mono_pcm.size(); ++i) {
            const float s = p.ph->mono_pcm[i];
            out.stereo_l[off + i] += s * gL;
            out.stereo_r[off + i] += s * gR;
            mono[off + i] += s * p.gain;
        }
    }

    out.audio_quality = dsp::normalize_and_limit_broadcast(mono, sr, base_params.loudness_standard);
    dsp::normalize_and_limit_broadcast(out.stereo_l, sr, base_params.loudness_standard);
    dsp::normalize_and_limit_broadcast(out.stereo_r, sr, base_params.loudness_standard);

    auto mix = std::make_shared<dsp::RenderedPhrase>();
    mix->start_sample = min_start;
    mix->start_sec = static_cast<double>(min_start) / static_cast<double>(sr);
    mix->sample_rate = sr;
    mix->mono_pcm = std::move(mono);

    out.mono_mix = std::move(mix);
    out.voices_rendered = static_cast<int>(parts.size());
    out.total_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    return out;
}

} // namespace kuseu::diffsinger
