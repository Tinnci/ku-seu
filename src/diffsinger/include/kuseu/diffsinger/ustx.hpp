#pragma once

#include "kuseu/diffsinger/voicebank.hpp"

#include <cstdint>
#include <filesystem>
#include <optional>
#include <string>
#include <unordered_map>
#include <vector>

namespace kuseu::diffsinger {

struct PhonemeSlot {
    std::string symbol;        // e.g. "en/s", "en/ah", "SP", "AP"
    float duration_ratio = 0.0f; // normalized sum = 1.0 across note's phonemes (0 = auto)
    float offset_ms = 0.0f;    // consonant pre-utterance / timing shift
    bool is_vowel = false;
};

enum class VocalDelivery {
    Sing = 0,   // Standard pitched singing (exact MIDI + vibrato)
    Rap = 1,    // Rhythmic rap cadence (tight consonants, natural declension F0)
    Spoken = 2, // Natural musical-theater spoken line (free speech prosody, no vibrato)
};

struct UstxNote {
    int id = 0;
    int64_t position_ticks = 0; // 480 ticks per beat
    int64_t duration_ticks = 480;
    int midi_note = 60;
    std::string lyric;
    std::string lang = "en";
    std::string voice_color;
    VocalDelivery delivery = VocalDelivery::Sing;

    // OpenUtau-parity phoneme configuration
    bool has_phoneme_override = false;
    std::vector<PhonemeSlot> phonemes;

    // Vocal expression per-note parameters
    float pitch_offset = 0.0f;   // semitones
    float vibrato_depth = 0.25f; // semitones
    float vibrato_rate_hz = 5.5f;
    float tension = 0.0f;        // [-1, +1]
    float breathiness = 0.0f;    // [-1, +1]
    float velocity = 1.0f;       // [0.5, 2.0]
    float gender = 0.0f;         // [-1, +1]

    // P1-2: Advanced vocal texture dimensions (aligned with HiFiSampler & TCSinger 2)
    float growl = 0.0f;          // [0, 1] subharmonic vocal fry / rock growl (HG)
    float falsetto = 0.0f;       // [0, 1] head-voice / falsetto register blend
    float voicing = 1.0f;        // [0, 1] voiced vs unvoiced/whisper ratio (Hv)
    float formant_shift = 0.0f;  // [-12, +12] semitones formant-preserving shift (PC-NSF-HiFiGAN)
};

struct UstxProject {
    std::string name = "Untitled";
    double bpm = 120.0;
    std::string singer = "Chiaki";
    std::string default_lang = "en";
    std::vector<UstxNote> notes;
};

// Load and save OpenUtau-compatible .ustx projects.
std::optional<UstxProject> load_ustx(const std::filesystem::path& ustx_path);
bool save_ustx(const UstxProject& proj, const std::filesystem::path& ustx_path);

struct PhonemeValidationResult {
    bool valid = true;
    std::vector<PhonemeSlot> resolved;
    std::vector<std::string> invalid_symbols;
};

// OpenUtau-parity multilingual DiffSinger phonemizer with '+' syllable continuation,
// explicit phoneme overrides, timing ratio control, and strict phonemes.json validation.
class DictionaryPhonemizer {
public:
    // Load single language dictionary + phonemes.json
    bool load(const std::filesystem::path& dict_txt,
              const std::filesystem::path& phonemes_json,
              const std::string& lang_prefix = "en/");

    // Load all language dictionaries & languages.json from a VoicebankConfig
    bool load_from_voicebank(const VoicebankConfig& vb);

    // Lookup a single word in the given language ("en", "ja", "zh", etc.)
    std::vector<std::string> lookup_word(const std::string& word, const std::string& lang = "en") const;

    // Parse & validate explicit phoneme string (e.g. "s ah m" or "en/s en/ah en/m" or "[en/s en/ah]")
    PhonemeValidationResult parse_and_validate_phonemes(
        const std::string& phoneme_spec,
        const std::string& default_lang = "en") const;

    // Resolve phonemes for an entire note sequence (handles '+' multi-syllable continuation
    // and respects existing has_phoneme_override entries).
    void phonemize_notes(std::vector<UstxNote>& notes, const std::string& default_lang = "en") const;

    // Apply default vowel-weighted duration ratios (vowels get 70%, consonants share 30%)
    static void assign_default_ratios(std::vector<PhonemeSlot>& slots);

    // Apply named vocal articulation preset ("belting", "legato", "staccato", "breathy", "operatic", "whisper")
    static bool apply_articulation_preset(UstxNote& note, const std::string& preset);

    int phoneme_id(const std::string& phoneme) const;
    int language_id(const std::string& lang) const;
    bool is_valid_phoneme(const std::string& phoneme) const;
    static bool is_vowel(const std::string& phoneme);

    size_t vocab_size() const noexcept;
    std::vector<std::string> supported_languages() const;

private:
    // lang_code ("en", "ja", ...) -> (normalized_word -> list of prefixed phonemes)
    std::unordered_map<std::string, std::unordered_map<std::string, std::vector<std::string>>> dicts_;
    std::unordered_map<std::string, int> phoneme_ids_;
    std::unordered_map<std::string, int> lang_ids_;
    std::string default_lang_ = "en";
};

} // namespace kuseu::diffsinger
