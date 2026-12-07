#pragma once

#include "kuseu/diffsinger/ane_vocoder.hpp"
#include "kuseu/diffsinger/ustx.hpp"
#include "kuseu/diffsinger/voicebank.hpp"
#include "kuseu/dsp/phrase_buffer.hpp"

#include <filesystem>
#include <memory>
#include <string>
#include <vector>

namespace kuseu::diffsinger {

struct GlobalSynthParams {
    double bpm = 135.0;
    int diffusion_steps = 20;
    float depth = 1.0f;
    float tension_offset = 0.0f;
    float breathiness_offset = 0.0f;
    float gender_offset = 0.0f;
    float velocity_scale = 1.0f;
    float pitch_shift_semitones = 0.0f;
};

struct FullSynthStats {
    double phonemize_ms = 0.0;
    double acoustic_ms = 0.0;
    double nsf_ms = 0.0;
    double ane_vocoder_ms = 0.0;
    double total_ms = 0.0;
    int num_frames = 0;
    int num_samples = 0;
    int num_phonemes = 0;
};

// Full OpenUtau-parity in-process C++20 DiffSinger Synthesizer:
// Multilingual Phonemizer (+ overrides & timing) -> Acoustic Diffusion (ORT C++)
// -> Accelerate NSF Harmonic Source -> Apple M6 ANE Overlap-Add Vocoder (131x RT).
class FullDiffSingerEngine {
public:
    FullDiffSingerEngine();
    ~FullDiffSingerEngine();
    FullDiffSingerEngine(const FullDiffSingerEngine&) = delete;
    FullDiffSingerEngine& operator=(const FullDiffSingerEngine&) = delete;

    bool load(const std::filesystem::path& voicebank_dir,
              const std::filesystem::path& compiled_ane_vocoder_dir);

    bool is_loaded() const noexcept;

    const VoicebankConfig& voicebank() const noexcept { return vb_; }
    const DictionaryPhonemizer& phonemizer() const noexcept { return phonemizer_; }
    DictionaryPhonemizer& phonemizer() noexcept { return phonemizer_; }

    // Synthesizes a list of UstxNotes (respecting per-note phoneme overrides, timing ratios,
    // pitch bends, vibrato, tension, breathiness, gender, velocity) into a 44.1 kHz RenderedPhrase.
    std::shared_ptr<const dsp::RenderedPhrase> synthesize_notes(
        std::vector<UstxNote> notes,
        const GlobalSynthParams& params,
        FullSynthStats* out_stats = nullptr);

private:
    struct OrtImpl;
    std::unique_ptr<OrtImpl> ort_;
    VoicebankConfig vb_{};
    DictionaryPhonemizer phonemizer_;
    AneVocoder ane_vocoder_;
    std::vector<float> spk_embed_;
};

} // namespace kuseu::diffsinger
