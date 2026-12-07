#include "kuseu/diffsinger/ustx.hpp"

#include <algorithm>
#include <cctype>
#include <fstream>
#include <sstream>

namespace kuseu::diffsinger {

namespace {

std::string trim(std::string s) {
    auto not_sp = [](unsigned char c) { return !std::isspace(c); };
    s.erase(s.begin(), std::find_if(s.begin(), s.end(), not_sp));
    s.erase(std::find_if(s.rbegin(), s.rend(), not_sp).base(), s.end());
    if (s.size() >= 2 && ((s.front() == '"' && s.back() == '"') ||
                          (s.front() == '\'' && s.back() == '\''))) {
        s = s.substr(1, s.size() - 2);
    }
    return s;
}

std::string normalize_word(const std::string& w) {
    std::string out;
    for (unsigned char c : w) {
        if (std::isalpha(c) || c == '\'') {
            out.push_back(static_cast<char>(std::tolower(c)));
        }
    }
    return out;
}

} // namespace

std::optional<UstxProject> load_ustx(const std::filesystem::path& ustx_path) {
    std::ifstream in(ustx_path);
    if (!in) return std::nullopt;

    UstxProject proj;
    std::string line;
    bool in_notes = false;
    bool has_note = false;
    UstxNote cur{};

    while (std::getline(in, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        std::string t = trim(line);
        if (t.empty() || t[0] == '#') continue;

        if (t.rfind("name:", 0) == 0 && proj.name.empty()) {
            proj.name = trim(t.substr(5));
        } else if (t.rfind("bpm:", 0) == 0) {
            try { proj.bpm = std::stod(trim(t.substr(4))); } catch (...) {}
        } else if (t.rfind("singer:", 0) == 0 && proj.singer.empty()) {
            proj.singer = trim(t.substr(7));
        } else if (t == "notes:") {
            in_notes = true;
        } else if (in_notes) {
            if (t.rfind("- position:", 0) == 0) {
                if (has_note) proj.notes.push_back(cur);
                cur = UstxNote{};
                has_note = true;
                try { cur.position_ticks = std::stoll(trim(t.substr(11))); } catch (...) {}
            } else if (has_note && t.rfind("duration:", 0) == 0) {
                try { cur.duration_ticks = std::stoll(trim(t.substr(9))); } catch (...) {}
            } else if (has_note && t.rfind("tone:", 0) == 0) {
                try { cur.midi_note = std::stoi(trim(t.substr(5))); } catch (...) {}
            } else if (has_note && t.rfind("lyric:", 0) == 0) {
                cur.lyric = trim(t.substr(6));
            } else if (!line.empty() && line[0] != ' ' && line[0] != '-' && t.find(':') != std::string::npos) {
                in_notes = false;
            }
        }
    }
    if (has_note) proj.notes.push_back(cur);
    return proj;
}

bool DictionaryPhonemizer::load(const std::filesystem::path& dict_txt,
                                const std::filesystem::path& phonemes_json,
                                const std::string& lang_prefix) {
    lang_prefix_ = lang_prefix;
    dict_.clear();
    phoneme_ids_.clear();

    // 1. Parse phonemes.json (flat {"phoneme": id} map)
    {
        std::ifstream in(phonemes_json);
        if (!in) return false;
        std::ostringstream ss;
        ss << in.rdbuf();
        const std::string json = ss.str();
        size_t pos = 0;
        while ((pos = json.find('"', pos)) != std::string::npos) {
            auto q2 = json.find('"', pos + 1);
            if (q2 == std::string::npos) break;
            std::string key = json.substr(pos + 1, q2 - pos - 1);
            auto colon = json.find(':', q2 + 1);
            if (colon == std::string::npos) break;
            int id = std::atoi(json.c_str() + colon + 1);
            phoneme_ids_[key] = id;
            pos = colon + 1;
        }
    }

    // 2. Parse dictionary-en.txt (format: "word\tph1 ph2 ph3")
    {
        std::ifstream in(dict_txt);
        if (!in) return false;
        std::string line;
        while (std::getline(in, line)) {
            if (!line.empty() && line.back() == '\r') line.pop_back();
            auto tab = line.find('\t');
            if (tab == std::string::npos) continue;
            std::string word = normalize_word(line.substr(0, tab));
            if (word.empty()) continue;
            std::istringstream iss(line.substr(tab + 1));
            std::vector<std::string> phs;
            std::string p;
            while (iss >> p) {
                if (p.find('/') == std::string::npos && p != "SP" && p != "AP") {
                    phs.push_back(lang_prefix_ + p);
                } else {
                    phs.push_back(p);
                }
            }
            if (!phs.empty() && dict_.find(word) == dict_.end()) {
                dict_[word] = std::move(phs);
            }
        }
    }
    return !dict_.empty() && !phoneme_ids_.empty();
}

std::vector<std::string> DictionaryPhonemizer::lookup_word(const std::string& word) const {
    const std::string norm = normalize_word(word);
    if (auto it = dict_.find(norm); it != dict_.end()) {
        return it->second;
    }
    // Fallback vowel for unrecognized fragments
    return {lang_prefix_ + "ah"};
}

int DictionaryPhonemizer::phoneme_id(const std::string& phoneme) const {
    if (auto it = phoneme_ids_.find(phoneme); it != phoneme_ids_.end()) {
        return it->second;
    }
    auto sp = phoneme_ids_.find("SP");
    return (sp != phoneme_ids_.end()) ? sp->second : 0;
}

} // namespace kuseu::diffsinger
