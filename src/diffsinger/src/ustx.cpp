#include "kuseu/diffsinger/ustx.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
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
        if (std::isalpha(c) || c == '\'' || c >= 0x80) {
            out.push_back(c < 0x80 ? static_cast<char>(std::tolower(c)) : static_cast<char>(c));
        }
    }
    return out;
}

std::unordered_map<std::string, int> parse_flat_json_int_map(const std::filesystem::path& path) {
    std::unordered_map<std::string, int> out;
    std::ifstream in(path);
    if (!in) return out;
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
        out[key] = id;
        pos = colon + 1;
    }
    return out;
}

std::vector<std::vector<std::string>> split_into_syllables(const std::vector<std::string>& phs, int target_count) {
    if (target_count <= 1 || phs.empty()) {
        return {phs};
    }
    // Find vowel nuclei positions
    std::vector<size_t> vowels;
    for (size_t i = 0; i < phs.size(); ++i) {
        if (DictionaryPhonemizer::is_vowel(phs[i])) {
            vowels.push_back(i);
        }
    }
    if (vowels.size() <= 1) {
        // Not enough vowels to split naturally: put phonemes on first note, hold vowel on continuations
        std::vector<std::vector<std::string>> out(static_cast<size_t>(target_count));
        out[0] = phs;
        std::string hold = vowels.empty() ? phs.back() : phs[vowels.back()];
        for (int k = 1; k < target_count; ++k) out[static_cast<size_t>(k)] = {hold};
        return out;
    }

    std::vector<std::vector<std::string>> syllables;
    size_t start = 0;
    const size_t n_splits = std::min(static_cast<size_t>(target_count), vowels.size());
    for (size_t s = 0; s < n_splits; ++s) {
        size_t end = phs.size();
        if (s + 1 < n_splits) {
            // Cut right before the onset consonant of the next vowel (standard maximal onset principle)
            size_t cur_v = vowels[s];
            size_t nxt_v = vowels[s + 1];
            if (nxt_v - cur_v <= 1) {
                end = nxt_v;
            } else {
                end = nxt_v - 1; // keep 1 onset consonant with next syllable
            }
        }
        syllables.emplace_back(phs.begin() + static_cast<ptrdiff_t>(start),
                               phs.begin() + static_cast<ptrdiff_t>(end));
        start = end;
    }
    // If more '+' notes than syllables, sustain the final vowel
    while (static_cast<int>(syllables.size()) < target_count) {
        syllables.push_back({phs[vowels.back()]});
    }
    return syllables;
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
    int next_id = 0;

    while (std::getline(in, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        std::string t = trim(line);
        if (t.empty() || t[0] == '#') continue;

        if (t.rfind("name:", 0) == 0 && proj.name == "Untitled") {
            proj.name = trim(t.substr(5));
        } else if (t.rfind("bpm:", 0) == 0) {
            try { proj.bpm = std::stod(trim(t.substr(4))); } catch (...) {}
        } else if (t.rfind("singer:", 0) == 0 && proj.singer == "Chiaki") {
            proj.singer = trim(t.substr(7));
        } else if (t == "notes:") {
            in_notes = true;
        } else if (in_notes) {
            if (t.rfind("- position:", 0) == 0) {
                if (has_note) proj.notes.push_back(cur);
                cur = UstxNote{};
                cur.id = next_id++;
                has_note = true;
                try { cur.position_ticks = std::stoll(trim(t.substr(11))); } catch (...) {}
            } else if (has_note && t.rfind("duration:", 0) == 0) {
                try { cur.duration_ticks = std::stoll(trim(t.substr(9))); } catch (...) {}
            } else if (has_note && t.rfind("tone:", 0) == 0) {
                try { cur.midi_note = std::stoi(trim(t.substr(5))); } catch (...) {}
            } else if (has_note && t.rfind("lyric:", 0) == 0) {
                cur.lyric = trim(t.substr(6));
            } else if (has_note && t.rfind("phoneme_override:", 0) == 0) {
                std::istringstream iss(trim(t.substr(17)));
                std::string p;
                cur.phonemes.clear();
                while (iss >> p) {
                    cur.phonemes.push_back(PhonemeSlot{p, 0.0f, 0.0f, DictionaryPhonemizer::is_vowel(p)});
                }
                if (!cur.phonemes.empty()) {
                    DictionaryPhonemizer::assign_default_ratios(cur.phonemes);
                    cur.has_phoneme_override = true;
                }
            } else if (!line.empty() && line[0] != ' ' && line[0] != '-' && t.find(':') != std::string::npos) {
                in_notes = false;
            }
        }
    }
    if (has_note) proj.notes.push_back(cur);
    return proj;
}

bool save_ustx(const UstxProject& proj, const std::filesystem::path& ustx_path) {
    std::ofstream out(ustx_path);
    if (!out) return false;

    out << "name: " << proj.name << "\n"
        << "comment: Exported by ku-seu (ANE Native VST3)\n"
        << "output_dir: Vocal\n"
        << "cache_dir: UCache\n"
        << "ustx_version: \"0.10\"\n"
        << "bpm: " << proj.bpm << "\n"
        << "beat_per_bar: 4\n"
        << "beat_unit: 4\n"
        << "tracks:\n"
        << "- singer: " << proj.singer << "\n"
        << "  phonemizer: OpenUtau.Core.DiffSinger.DiffSingerARPAPlusEnglishPhonemizer\n"
        << "  renderer_settings:\n"
        << "    renderer: DIFFSINGER\n"
        << "  track_name: ku-seu Lead Vocal\n"
        << "  mute: false\n"
        << "  solo: false\n"
        << "  volume: 0\n"
        << "  pan: 0\n"
        << "voice_parts:\n"
        << "- name: " << proj.name << "\n"
        << "  track_no: 0\n"
        << "  position: 0\n"
        << "  notes:\n";

    for (const auto& n : proj.notes) {
        out << "  - position: " << n.position_ticks << "\n"
            << "    duration: " << n.duration_ticks << "\n"
            << "    tone: " << n.midi_note << "\n"
            << "    lyric: \"" << n.lyric << "\"\n";
        if (n.has_phoneme_override && !n.phonemes.empty()) {
            out << "    phoneme_override: \"";
            for (size_t i = 0; i < n.phonemes.size(); ++i) {
                if (i > 0) out << " ";
                out << n.phonemes[i].symbol;
            }
            out << "\"\n";
        }
        out << "    phoneme_overrides:\n";
        for (size_t i = 0; i < n.phonemes.size(); ++i) {
            if (n.has_phoneme_override) {
                out << "    - index: " << i << "\n"
                    << "      phoneme: " << n.phonemes[i].symbol << "\n"
                    << "      offset: " << n.phonemes[i].offset_ms << "\n";
            }
        }
    }
    return out.good();
}

bool DictionaryPhonemizer::is_vowel(const std::string& phoneme) {
    static const char* kVowels[] = {
        "aa","ae","ah","ao","aw","ay","eh","er","ey","ih","iy","ow","oy","uh","uw","ax",
        "a","e","i","o","u","v","ai","ei","ou","ia","ie","ua","ue","uo","an","en","in","on","un"
    };
    auto sl = phoneme.find('/');
    std::string core = (sl != std::string::npos) ? phoneme.substr(sl + 1) : phoneme;
    for (const char* v : kVowels) {
        if (core == v) return true;
    }
    return false;
}

void DictionaryPhonemizer::assign_default_ratios(std::vector<PhonemeSlot>& slots) {
    if (slots.empty()) return;
    int n_v = 0, n_c = 0;
    for (auto& s : slots) {
        s.is_vowel = is_vowel(s.symbol);
        if (s.is_vowel) n_v++; else n_c++;
    }
    if (n_v == 0 || n_c == 0) {
        float eq = 1.0f / static_cast<float>(slots.size());
        for (auto& s : slots) s.duration_ratio = eq;
    } else {
        float v_share = 0.72f / static_cast<float>(n_v);
        float c_share = 0.28f / static_cast<float>(n_c);
        for (auto& s : slots) s.duration_ratio = s.is_vowel ? v_share : c_share;
    }
}

bool DictionaryPhonemizer::apply_articulation_preset(UstxNote& note, const std::string& preset) {
    if (preset == "belting") {
        note.tension = 0.72f;
        note.breathiness = -0.25f;
        note.velocity = 1.15f;
        note.vibrato_depth = 0.35f;
        note.vibrato_rate_hz = 5.8f;
        return true;
    }
    if (preset == "legato") {
        note.tension = 0.10f;
        note.breathiness = 0.15f;
        note.velocity = 0.90f;
        note.vibrato_depth = 0.28f;
        note.vibrato_rate_hz = 5.2f;
        return true;
    }
    if (preset == "staccato") {
        note.tension = 0.25f;
        note.breathiness = 0.05f;
        note.velocity = 1.35f;
        note.vibrato_depth = 0.0f;
        return true;
    }
    if (preset == "breathy" || preset == "whisper") {
        note.tension = -0.45f;
        note.breathiness = (preset == "whisper") ? 0.90f : 0.65f;
        note.velocity = 0.85f;
        note.vibrato_depth = 0.15f;
        return true;
    }
    if (preset == "operatic") {
        note.tension = 0.45f;
        note.breathiness = -0.15f;
        note.gender = -0.12f;
        note.vibrato_depth = 0.55f;
        note.vibrato_rate_hz = 6.1f;
        return true;
    }
    return false;
}

bool DictionaryPhonemizer::load(const std::filesystem::path& dict_txt,
                                const std::filesystem::path& phonemes_json,
                                const std::string& lang_prefix) {
    if (phoneme_ids_.empty()) {
        phoneme_ids_ = parse_flat_json_int_map(phonemes_json);
    }
    if (phoneme_ids_.empty()) return false;

    std::string lang = lang_prefix;
    if (!lang.empty() && lang.back() == '/') lang.pop_back();
    if (lang.empty()) lang = "en";
    default_lang_ = lang;

    std::ifstream in(dict_txt);
    if (!in) return false;

    auto& dict = dicts_[lang];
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
                phs.push_back(lang + "/" + p);
            } else {
                phs.push_back(p);
            }
        }
        if (!phs.empty() && dict.find(word) == dict.end()) {
            dict[word] = std::move(phs);
        }
    }
    return !dict.empty();
}

bool DictionaryPhonemizer::load_from_voicebank(const VoicebankConfig& vb) {
    phoneme_ids_ = parse_flat_json_int_map(vb.phonemes_json);
    if (!vb.languages_json.empty()) {
        lang_ids_ = parse_flat_json_int_map(vb.languages_json);
    }
    if (phoneme_ids_.empty()) return false;

    bool any = false;
    for (const auto& [lang, dpath] : vb.dictionaries) {
        if (std::filesystem::exists(dpath)) {
            any |= load(dpath, vb.phonemes_json, lang + "/");
        }
    }
    default_lang_ = dicts_.count("en") ? "en" : (dicts_.empty() ? "en" : dicts_.begin()->first);
    return any;
}

std::vector<std::string> DictionaryPhonemizer::lookup_word(const std::string& word, const std::string& lang) const {
    const std::string norm = normalize_word(word);
    auto dit = dicts_.find(lang);
    if (dit == dicts_.end()) dit = dicts_.find(default_lang_);
    if (dit != dicts_.end()) {
        if (auto wit = dit->second.find(norm); wit != dit->second.end()) {
            return wit->second;
        }
    }
    // Check if the user passed an explicit phoneme directly (e.g. "SP", "AP", "en/ah")
    if (is_valid_phoneme(word)) return {word};
    if (is_valid_phoneme(lang + "/" + norm)) return {lang + "/" + norm};
    return {lang + "/ah"};
}

PhonemeValidationResult DictionaryPhonemizer::parse_and_validate_phonemes(
    const std::string& phoneme_spec,
    const std::string& default_lang) const {
    PhonemeValidationResult res;
    std::string cleaned = phoneme_spec;
    for (char& c : cleaned) {
        if (c == '[' || c == ']' || c == ',' || c == ';') c = ' ';
    }
    std::istringstream iss(cleaned);
    std::string tok;
    while (iss >> tok) {
        std::string resolved = tok;
        if (!is_valid_phoneme(resolved)) {
            std::string prefixed = default_lang + "/" + tok;
            if (is_valid_phoneme(prefixed)) {
                resolved = prefixed;
            } else {
                res.valid = false;
                res.invalid_symbols.push_back(tok);
                continue;
            }
        }
        res.resolved.push_back(PhonemeSlot{resolved, 0.0f, 0.0f, is_vowel(resolved)});
    }
    if (res.resolved.empty()) res.valid = false;
    assign_default_ratios(res.resolved);
    return res;
}

void DictionaryPhonemizer::phonemize_notes(std::vector<UstxNote>& notes, const std::string& default_lang) const {
    for (size_t i = 0; i < notes.size();) {
        if (notes[i].has_phoneme_override && !notes[i].phonemes.empty()) {
            i++;
            continue;
        }
        const std::string lang = notes[i].lang.empty() ? default_lang : notes[i].lang;
        const std::string& lyr = notes[i].lyric;

        // Check explicit bracketed phoneme override in lyric: "[en/s en/ah m]"
        if (lyr.size() >= 2 && lyr.front() == '[' && lyr.back() == ']') {
            auto vr = parse_and_validate_phonemes(lyr, lang);
            if (!vr.resolved.empty()) {
                notes[i].phonemes = std::move(vr.resolved);
                notes[i].has_phoneme_override = true;
                i++;
                continue;
            }
        }

        // Count consecutive '+' continuation notes (OpenUtau multi-syllable syntax)
        size_t span = 1;
        while (i + span < notes.size() &&
               !notes[i + span].has_phoneme_override &&
               (notes[i + span].lyric == "+" || notes[i + span].lyric == "+~" || notes[i + span].lyric == "-")) {
            span++;
        }

        auto full_phs = lookup_word(lyr, lang);
        auto syls = split_into_syllables(full_phs, static_cast<int>(span));
        for (size_t k = 0; k < span; ++k) {
            notes[i + k].phonemes.clear();
            for (const auto& ph : syls[k]) {
                notes[i + k].phonemes.push_back(PhonemeSlot{ph, 0.0f, 0.0f, is_vowel(ph)});
            }
            assign_default_ratios(notes[i + k].phonemes);
        }
        i += span;
    }
}

int DictionaryPhonemizer::phoneme_id(const std::string& phoneme) const {
    if (auto it = phoneme_ids_.find(phoneme); it != phoneme_ids_.end()) return it->second;
    auto sp = phoneme_ids_.find("SP");
    return (sp != phoneme_ids_.end()) ? sp->second : 0;
}

int DictionaryPhonemizer::language_id(const std::string& lang) const {
    if (auto it = lang_ids_.find(lang); it != lang_ids_.end()) return it->second;
    return 0;
}

bool DictionaryPhonemizer::is_valid_phoneme(const std::string& phoneme) const {
    return phoneme_ids_.find(phoneme) != phoneme_ids_.end();
}

size_t DictionaryPhonemizer::vocab_size() const noexcept {
    size_t total = 0;
    for (const auto& [_, d] : dicts_) total += d.size();
    return total;
}

std::vector<std::string> DictionaryPhonemizer::supported_languages() const {
    std::vector<std::string> langs;
    for (const auto& [k, _] : dicts_) langs.push_back(k);
    std::sort(langs.begin(), langs.end());
    return langs;
}

} // namespace kuseu::diffsinger
