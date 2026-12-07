#pragma once

#include <filesystem>
#include <optional>
#include <string>
#include <unordered_map>
#include <vector>

namespace kuseu::diffsinger {

struct UstxNote {
    int64_t position_ticks = 0; // 480 ticks per beat
    int64_t duration_ticks = 480;
    int midi_note = 60;
    std::string lyric;
};

struct UstxProject {
    std::string name;
    double bpm = 120.0;
    std::string singer;
    std::vector<UstxNote> notes;
};

// Lightweight native C++20 parser for OpenUtau .ustx projects.
std::optional<UstxProject> load_ustx(const std::filesystem::path& ustx_path);

// OpenUtau DiffSinger dictionary phonemizer (loads dictionary-en.txt + phonemes.json).
class DictionaryPhonemizer {
public:
    bool load(const std::filesystem::path& dict_txt,
              const std::filesystem::path& phonemes_json,
              const std::string& lang_prefix = "en/");

    // Maps an English word/syllable to DiffSinger phoneme names (e.g. "time" -> ["en/t", "en/ay", "en/m"]).
    std::vector<std::string> lookup_word(const std::string& word) const;

    // Converts a phoneme name (e.g. "en/ah", "SP", "AP") to its integer token ID.
    int phoneme_id(const std::string& phoneme) const;

    size_t vocab_size() const noexcept { return dict_.size(); }

private:
    std::unordered_map<std::string, std::vector<std::string>> dict_;
    std::unordered_map<std::string, int> phoneme_ids_;
    std::string lang_prefix_ = "en/";
};

} // namespace kuseu::diffsinger
