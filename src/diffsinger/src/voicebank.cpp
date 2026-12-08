#include "kuseu/diffsinger/voicebank.hpp"

#include <algorithm>
#include <fstream>
#include <sstream>

namespace kuseu::diffsinger {

namespace {

std::string trim(std::string s) {
    auto not_space = [](unsigned char c) { return !std::isspace(c); };
    s.erase(s.begin(), std::find_if(s.begin(), s.end(), not_space));
    s.erase(std::find_if(s.rbegin(), s.rend(), not_space).base(), s.end());
    if (s.size() >= 2 && ((s.front() == '\'' && s.back() == '\'') ||
                          (s.front() == '"' && s.back() == '"'))) {
        s = s.substr(1, s.size() - 2);
    }
    return s;
}

// Lightweight flat YAML key: value reader sufficient for OpenUtau character.yaml / dsconfig.yaml / vocoder.yaml.
std::unordered_map<std::string, std::string> parse_simple_yaml(const std::filesystem::path& path) {
    std::unordered_map<std::string, std::string> kv;
    std::ifstream in(path);
    if (!in) return kv;

    std::string line;
    std::string section;
    while (std::getline(in, line)) {
        auto hash = line.find('#');
        if (hash != std::string::npos) line = line.substr(0, hash);
        if (trim(line).empty()) continue;

        const bool indented = !line.empty() && (line[0] == ' ' || line[0] == '\t');
        auto colon = line.find(':');
        if (colon == std::string::npos) continue;

        std::string key = trim(line.substr(0, colon));
        std::string val = trim(line.substr(colon + 1));
        if (!indented) {
            if (val.empty()) {
                section = key;
            } else {
                section.clear();
                kv[key] = val;
            }
        } else if (!section.empty() && !val.empty()) {
            kv[section + "." + key] = val;
        }
    }
    return kv;
}

int to_int(const std::unordered_map<std::string, std::string>& m, const std::string& k, int def) {
    auto it = m.find(k);
    if (it == m.end()) return def;
    try { return std::stoi(it->second); } catch (...) { return def; }
}

float to_float(const std::unordered_map<std::string, std::string>& m, const std::string& k, float def) {
    auto it = m.find(k);
    if (it == m.end()) return def;
    try { return std::stof(it->second); } catch (...) { return def; }
}

bool to_bool(const std::unordered_map<std::string, std::string>& m, const std::string& k, bool def) {
    auto it = m.find(k);
    if (it == m.end()) return def;
    return it->second == "true" || it->second == "True" || it->second == "1";
}

} // namespace

std::optional<VoicebankConfig> load_voicebank(const std::filesystem::path& voicebank_dir) {
    namespace fs = std::filesystem;
    if (!fs::exists(voicebank_dir / "dsconfig.yaml")) {
        return std::nullopt;
    }

    VoicebankConfig cfg;
    cfg.root_dir = voicebank_dir;

    const auto char_kv = parse_simple_yaml(voicebank_dir / "character.yaml");
    const auto ds_kv = parse_simple_yaml(voicebank_dir / "dsconfig.yaml");

    if (auto it = char_kv.find("name"); it != char_kv.end()) cfg.name = it->second;
    if (auto it = char_kv.find("singer_type"); it != char_kv.end()) cfg.singer_type = it->second;
    if (auto it = char_kv.find("default_phonemizer"); it != char_kv.end()) cfg.default_phonemizer = it->second;

    if (auto it = ds_kv.find("acoustic"); it != ds_kv.end()) cfg.acoustic_model = voicebank_dir / it->second;
    if (auto it = ds_kv.find("phonemes"); it != ds_kv.end()) cfg.phonemes_json = voicebank_dir / it->second;
    if (auto it = ds_kv.find("languages"); it != ds_kv.end()) cfg.languages_json = voicebank_dir / it->second;

    cfg.hidden_size = to_int(ds_kv, "hidden_size", 384);
    cfg.max_depth = std::clamp(to_float(ds_kv, "max_depth", 1.0f), 0.0f, 1.0f);
    cfg.sample_rate = to_int(ds_kv, "sample_rate", 44100);
    cfg.hop_size = to_int(ds_kv, "hop_size", 512);
    cfg.num_mel_bins = to_int(ds_kv, "num_mel_bins", 128);
    cfg.num_lang = to_int(ds_kv, "num_lang", 1);
    cfg.use_lang_id = to_bool(ds_kv, "use_lang_id", false);
    cfg.use_breathiness_embed = to_bool(ds_kv, "use_breathiness_embed", false);
    cfg.use_tension_embed = to_bool(ds_kv, "use_tension_embed", false);
    cfg.use_continuous_acceleration = to_bool(ds_kv, "use_continuous_acceleration", false);

    // Optional sub-models (OpenUtau standard subdirectories)
    if (fs::exists(voicebank_dir / "dsdur/dsconfig.yaml")) {
        auto dur_kv = parse_simple_yaml(voicebank_dir / "dsdur/dsconfig.yaml");
        if (auto it = dur_kv.find("dur"); it != dur_kv.end()) {
            cfg.dur_model = fs::weakly_canonical(voicebank_dir / "dsdur" / it->second);
        }
    }
    if (fs::exists(voicebank_dir / "dspitch/dsconfig.yaml")) {
        auto pitch_kv = parse_simple_yaml(voicebank_dir / "dspitch/dsconfig.yaml");
        if (auto it = pitch_kv.find("pitch"); it != pitch_kv.end()) {
            cfg.pitch_model = fs::weakly_canonical(voicebank_dir / "dspitch" / it->second);
        }
    }
    if (fs::exists(voicebank_dir / "dsvariance/dsconfig.yaml")) {
        auto var_kv = parse_simple_yaml(voicebank_dir / "dsvariance/dsconfig.yaml");
        if (auto it = var_kv.find("variance"); it != var_kv.end()) {
            cfg.variance_model = fs::weakly_canonical(voicebank_dir / "dsvariance" / it->second);
        }
    }

    // Embedded vocoder (e.g. Chiaki's dsvocoder/vocoder.yaml)
    if (auto it = ds_kv.find("vocoder"); it != ds_kv.end()) {
        fs::path vdir = voicebank_dir / it->second;
        if (fs::exists(vdir / "vocoder.yaml")) {
            auto v_kv = parse_simple_yaml(vdir / "vocoder.yaml");
            if (auto n = v_kv.find("name"); n != v_kv.end()) cfg.vocoder.name = n->second;
            if (auto m = v_kv.find("model"); m != v_kv.end()) cfg.vocoder.model_path = vdir / m->second;
            cfg.vocoder.sample_rate = to_int(v_kv, "sample_rate", cfg.sample_rate);
            cfg.vocoder.hop_size = to_int(v_kv, "hop_size", cfg.hop_size);
            cfg.vocoder.win_size = to_int(v_kv, "win_size", 2048);
            cfg.vocoder.fft_size = to_int(v_kv, "fft_size", 2048);
            cfg.vocoder.num_mel_bins = to_int(v_kv, "num_mel_bins", cfg.num_mel_bins);
            cfg.vocoder.mel_fmin = to_float(v_kv, "mel_fmin", 40.0f);
            cfg.vocoder.mel_fmax = to_float(v_kv, "mel_fmax", 16000.0f);
            cfg.vocoder.pitch_controllable = to_bool(v_kv, "pitch_controllable", true);
        }
    }

    for (const auto& [k, v] : ds_kv) {
        if (k.rfind("dictionaries.", 0) == 0) {
            fs::path cand = fs::weakly_canonical(voicebank_dir / v);
            if (!fs::exists(cand) && v.rfind("../", 0) == 0) {
                cand = fs::weakly_canonical(voicebank_dir / v.substr(3));
            }
            cfg.dictionaries[k.substr(13)] = cand;
        }
    }

    return cfg;
}

} // namespace kuseu::diffsinger
