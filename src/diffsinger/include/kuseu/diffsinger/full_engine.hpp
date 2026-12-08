#pragma once

#include "kuseu/diffsinger/ane_acoustic.hpp"
#include "kuseu/diffsinger/ane_vocoder.hpp"
#include "kuseu/diffsinger/ustx.hpp"
#include "kuseu/diffsinger/voicebank.hpp"
#include "kuseu/dsp/broadcast_loudness.hpp"
#include "kuseu/dsp/phrase_buffer.hpp"

#include <cstdint>
#include <filesystem>
#include <list>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace kuseu::diffsinger {

struct GlobalSynthParams {
    double bpm = 135.0;
    dsp::TempoMap tempo_map{135.0};
    bool has_tempo_map = false;
    RenderQuality quality = RenderQuality::HQ;
    OdeSolver solver = OdeSolver::Midpoint;
    int diffusion_steps = 20;
    float depth = 1.0f;
    float tension_offset = 0.0f;
    float breathiness_offset = 0.0f;
    float gender_offset = 0.0f;
    float velocity_scale = 1.0f;
    float pitch_shift_semitones = 0.0f;
    float growl_offset = 0.0f;
    float falsetto_offset = 0.0f;
    float voicing_scale = 1.0f;
    float formant_shift_semitones = 0.0f;
    // P0-2: Voice Color continuous speaker-embedding morphing
    std::string voice_color_a;
    std::string voice_color_b;
    float voice_color_mix = 0.0f;      // [0..1] 0=color_a, 1=color_b
    dsp::LoudnessStandard loudness_standard = dsp::LoudnessStandard::VocalStem;
    bool use_ane_acoustic = true;      // P2-A: use 7.09 TFLOPS ANE LynxNet2 diffusion/flow
    bool use_neural_predictors = true; // P2-B: use dsdur/dspitch/dsvariance when present
};

struct FullSynthStats {
    double phonemize_ms = 0.0;
    double frontend_ms = 0.0;
    double acoustic_ms = 0.0;
    double nsf_ms = 0.0;
    double ane_vocoder_ms = 0.0;
    double total_ms = 0.0;
    int num_frames = 0;
    int num_samples = 0;
    int num_phonemes = 0;
    bool used_ane_acoustic = false;
    bool has_dur_predictor = false;
    bool has_pitch_predictor = false;
    bool has_variance_predictor = false;
    bool pred_cache_hit = false;
    dsp::AudioQualityReport audio_quality{};
};

// Full OpenUtau-parity in-process C++20 DiffSinger Synthesizer:
// Multilingual Phonemizer (+ overrides & timing) -> Optional dsdur/dspitch/dsvariance
// -> Acoustic Frontend + Apple M6 ANE 20-step LynxNet2 Diffusion (7.09 TFLOPS)
// -> Accelerate NSF Harmonic Source -> Apple M6 ANE Overlap-Add Vocoder (131x RT).
class FullDiffSingerEngine {
public:
    FullDiffSingerEngine();
    ~FullDiffSingerEngine();
    FullDiffSingerEngine(const FullDiffSingerEngine&) = delete;
    FullDiffSingerEngine& operator=(const FullDiffSingerEngine&) = delete;

    bool load(const std::filesystem::path& voicebank_dir,
              const std::filesystem::path& compiled_ane_vocoder_dir,
              const std::filesystem::path& compiled_ane_acoustic_dir = {});

    bool is_loaded() const noexcept;
    bool has_ane_acoustic() const noexcept { return ane_acoustic_.is_loaded(); }

    const VoicebankConfig& voicebank() const noexcept { return vb_; }
    const DictionaryPhonemizer& phonemizer() const noexcept { return phonemizer_; }
    DictionaryPhonemizer& phonemizer() noexcept { return phonemizer_; }
    AneVocoder& ane_vocoder() noexcept { return ane_vocoder_; }

    // P0-2: Voice Color catalog & P2: zero-shot custom speaker embedding injection
    std::vector<std::string> voice_colors() const;
    void set_custom_speaker_embed(const std::string& name, std::vector<float> emb);

    // Synthesizes a list of UstxNotes (respecting per-note phoneme overrides, timing ratios,
    // pitch bends, vibrato, tension, breathiness, gender, velocity, growl/falsetto/voicing,
    // and Voice Color frame-level embedding morphing) into a 44.1 kHz RenderedPhrase.
    std::shared_ptr<const dsp::RenderedPhrase> synthesize_notes(
        std::vector<UstxNote> notes,
        const GlobalSynthParams& params,
        FullSynthStats* out_stats = nullptr);

private:
    struct PredictorCacheEntry {
        bool has_dur = false;
        bool has_pitch = false;
        bool has_var = false;
        std::vector<float> dur_pred;     // Raw dsdur ph_dur_pred per phoneme token
        std::vector<float> pitch_delta;  // Clamped dspitch MIDI delta per frame
        std::vector<float> breath_pred;  // Raw dsvariance breathiness_pred (dB) per frame
        std::vector<float> tension_pred; // Raw dsvariance tension_pred per frame
    };

    static constexpr size_t kMaxPredCacheEntries = 64;

    struct OrtImpl;
    std::unique_ptr<OrtImpl> ort_;
    VoicebankConfig vb_{};
    DictionaryPhonemizer phonemizer_;
    AneAcousticEngine ane_acoustic_;
    AneVocoder ane_vocoder_;
    std::vector<float> spk_embed_;
    std::unordered_map<std::string, std::vector<float>> voice_color_embeds_;
    mutable std::mutex pred_cache_mutex_;
    std::list<std::pair<uint64_t, PredictorCacheEntry>> pred_cache_lru_;
    std::unordered_map<uint64_t, std::list<std::pair<uint64_t, PredictorCacheEntry>>::iterator> pred_cache_index_;
};

} // namespace kuseu::diffsinger
