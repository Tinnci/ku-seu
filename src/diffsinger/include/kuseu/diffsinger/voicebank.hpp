#pragma once

#include <filesystem>
#include <optional>
#include <string>
#include <unordered_map>

namespace kuseu::diffsinger {

struct VocoderSpec {
    std::string name;
    std::filesystem::path model_path;
    int sample_rate = 44100;
    int hop_size = 512;
    int win_size = 2048;
    int fft_size = 2048;
    int num_mel_bins = 128;
    float mel_fmin = 40.0f;
    float mel_fmax = 16000.0f;
    std::string mel_base = "e";
    std::string mel_scale = "slaney";
    bool pitch_controllable = true;
};

struct VoicebankConfig {
    std::string name;
    std::string singer_type;
    std::string default_phonemizer;
    std::filesystem::path root_dir;

    std::filesystem::path acoustic_model;
    std::filesystem::path dur_model;
    std::filesystem::path pitch_model;
    std::filesystem::path variance_model;
    std::filesystem::path phonemes_json;
    std::filesystem::path languages_json;

    int hidden_size = 384;
    float max_depth = 1.0f;
    int sample_rate = 44100;
    int hop_size = 512;
    int num_mel_bins = 128;
    int num_lang = 1;
    bool use_lang_id = false;
    bool use_breathiness_embed = false;
    bool use_tension_embed = false;
    bool use_continuous_acceleration = false;

    VocoderSpec vocoder;
    std::unordered_map<std::string, std::filesystem::path> dictionaries;
};

// Loads an OpenUtau-compatible DiffSinger voicebank folder (e.g. ~/Library/OpenUtau/Singers/Chiaki).
std::optional<VoicebankConfig> load_voicebank(const std::filesystem::path& voicebank_dir);

} // namespace kuseu::diffsinger
