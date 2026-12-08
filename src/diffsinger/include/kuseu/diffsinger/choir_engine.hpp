#pragma once

#include "kuseu/diffsinger/full_engine.hpp"
#include "kuseu/dsp/broadcast_loudness.hpp"
#include "kuseu/dsp/phrase_buffer.hpp"

#include <memory>
#include <string>
#include <vector>

namespace kuseu::diffsinger {

struct ChoirVoiceSpec {
    std::string name;
    int harmony_semitones = 0;   // e.g. 0, -3, -5, -12, +4, +7
    float detune_cents = 0.0f;   // natural human micro-detune (±4..12 cents)
    float timing_offset_ms = 0.0f; // natural onset humanization (±6..20 ms)
    float gender_offset = 0.0f;  // formant/timbre differentiation
    float tension_offset = 0.0f;
    float pan = 0.0f;            // [-1.0 Left .. +1.0 Right]
    float gain = 1.0f;
    std::string voice_color;
};

struct ChoirRenderResult {
    std::shared_ptr<const dsp::RenderedPhrase> mono_mix;
    std::vector<float> stereo_l;
    std::vector<float> stereo_r;
    int voices_rendered = 0;
    double total_ms = 0.0;
    dsp::AudioQualityReport audio_quality{};
};

// Multi-Voice ANE Choir Engine (SynthV 2 Choir paradigm):
// Leverages Apple M6 ANE 131x RT throughput to synthesize 4-8 differentiated vocal parts
// with natural micro-detuning, onset spread, Voice Color variation & stereo constant-power panning.
class AneChoirEngine {
public:
    static std::vector<ChoirVoiceSpec> preset_voices(const std::string& preset_name);

    static ChoirRenderResult render_choir(
        FullDiffSingerEngine& engine,
        const std::vector<UstxNote>& base_notes,
        const GlobalSynthParams& base_params,
        const std::vector<ChoirVoiceSpec>& voices);
};

} // namespace kuseu::diffsinger
