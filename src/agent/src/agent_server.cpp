#include "kuseu/agent/agent_server.hpp"
#include "kuseu/diffsinger/choir_engine.hpp"
#include "kuseu/dsp/midi_writer.hpp"
#include "kuseu/dsp/wav_writer.hpp"
#include "kuseu/log/logger.hpp"

#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <cmath>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <limits>
#include <map>
#include <sstream>

namespace kuseu::agent {

namespace {

std::string json_escape(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 8);
    for (char c : s) {
        if (c == '"') out += "\\\"";
        else if (c == '\\') out += "\\\\";
        else if (c == '\n') out += "\\n";
        else if (c == '\r') out += "\\r";
        else if (c == '\t') out += "\\t";
        else out.push_back(c);
    }
    return out;
}

std::string json_get_string(const std::string& body, const std::string& key, const std::string& def = "") {
    auto pos = body.find("\"" + key + "\"");
    if (pos == std::string::npos) return def;
    auto colon = body.find(':', pos + key.size() + 2);
    if (colon == std::string::npos) return def;
    auto q1 = body.find('"', colon + 1);
    if (q1 == std::string::npos) return def;
    std::string val;
    for (size_t i = q1 + 1; i < body.size(); ++i) {
        if (body[i] == '\\' && i + 1 < body.size()) {
            val.push_back(body[++i]);
        } else if (body[i] == '"') {
            break;
        } else {
            val.push_back(body[i]);
        }
    }
    return val;
}

int json_get_int(const std::string& body, const std::string& key, int def = 0) {
    auto pos = body.find("\"" + key + "\"");
    if (pos == std::string::npos) return def;
    auto colon = body.find(':', pos + key.size() + 2);
    if (colon == std::string::npos) return def;
    return std::atoi(body.c_str() + colon + 1);
}

int64_t json_get_int64(const std::string& body, const std::string& key, int64_t def = 0) {
    auto pos = body.find("\"" + key + "\"");
    if (pos == std::string::npos) return def;
    auto colon = body.find(':', pos + key.size() + 2);
    if (colon == std::string::npos) return def;
    return std::strtoll(body.c_str() + colon + 1, nullptr, 10);
}

bool json_has_key(const std::string& body, const std::string& key) {
    return body.find("\"" + key + "\"") != std::string::npos;
}

// Lightweight self-contained JSON DOM + recursive-descent parser (handles nested notes/phonemes & escapes).
struct JsonValue {
    enum class Type { Null, Bool, Number, String, Array, Object };
    Type type = Type::Null;
    bool bval = false;
    double nval = 0.0;
    int64_t ival = 0;
    std::string sval;
    std::vector<JsonValue> arr;
    std::map<std::string, JsonValue> obj;

    const JsonValue* get(const std::string& k) const {
        if (type != Type::Object) return nullptr;
        auto it = obj.find(k);
        return (it != obj.end()) ? &it->second : nullptr;
    }
    std::string as_string(const std::string& def = "") const {
        return (type == Type::String) ? sval : def;
    }
    double as_double(double def = 0.0) const {
        return (type == Type::Number) ? nval : def;
    }
    int64_t as_int64(int64_t def = 0) const {
        return (type == Type::Number) ? ival : def;
    }
    bool as_bool(bool def = false) const {
        return (type == Type::Bool) ? bval : def;
    }
};

class JsonParser {
public:
    explicit JsonParser(const std::string& src) : s_(src) {}

    bool parse(JsonValue& out) {
        skip_ws();
        if (!parse_value(out)) return false;
        skip_ws();
        return pos_ == s_.size();
    }

private:
    const std::string& s_;
    size_t pos_ = 0;
    int depth_ = 0;

    void skip_ws() {
        while (pos_ < s_.size() && std::isspace(static_cast<unsigned char>(s_[pos_]))) ++pos_;
    }

    bool parse_value(JsonValue& out) {
        if (depth_ > 32) return false;
        skip_ws();
        if (pos_ >= s_.size()) return false;
        char c = s_[pos_];
        if (c == '{') return parse_object(out);
        if (c == '[') return parse_array(out);
        if (c == '"') {
            out.type = JsonValue::Type::String;
            return parse_string(out.sval);
        }
        if (c == 't' && s_.compare(pos_, 4, "true") == 0) {
            pos_ += 4;
            out.type = JsonValue::Type::Bool;
            out.bval = true;
            return true;
        }
        if (c == 'f' && s_.compare(pos_, 5, "false") == 0) {
            pos_ += 5;
            out.type = JsonValue::Type::Bool;
            out.bval = false;
            return true;
        }
        if (c == 'n' && s_.compare(pos_, 4, "null") == 0) {
            pos_ += 4;
            out.type = JsonValue::Type::Null;
            return true;
        }
        if (c == '-' || std::isdigit(static_cast<unsigned char>(c))) {
            return parse_number(out);
        }
        return false;
    }

    bool parse_string(std::string& out) {
        if (pos_ >= s_.size() || s_[pos_] != '"') return false;
        ++pos_;
        out.clear();
        while (pos_ < s_.size()) {
            char c = s_[pos_++];
            if (c == '"') return true;
            if (c == '\\') {
                if (pos_ >= s_.size()) return false;
                char esc = s_[pos_++];
                switch (esc) {
                    case '"': out.push_back('"'); break;
                    case '\\': out.push_back('\\'); break;
                    case '/': out.push_back('/'); break;
                    case 'b': out.push_back('\b'); break;
                    case 'f': out.push_back('\f'); break;
                    case 'n': out.push_back('\n'); break;
                    case 'r': out.push_back('\r'); break;
                    case 't': out.push_back('\t'); break;
                    case 'u': {
                        if (pos_ + 4 > s_.size()) return false;
                        unsigned code = 0;
                        for (int k = 0; k < 4; ++k) {
                            char h = s_[pos_++];
                            code <<= 4;
                            if (h >= '0' && h <= '9') code |= static_cast<unsigned>(h - '0');
                            else if (h >= 'a' && h <= 'f') code |= static_cast<unsigned>(h - 'a' + 10);
                            else if (h >= 'A' && h <= 'F') code |= static_cast<unsigned>(h - 'A' + 10);
                            else return false;
                        }
                        if (code < 0x80) {
                            out.push_back(static_cast<char>(code));
                        } else if (code < 0x800) {
                            out.push_back(static_cast<char>(0xC0 | (code >> 6)));
                            out.push_back(static_cast<char>(0x80 | (code & 0x3F)));
                        } else {
                            out.push_back(static_cast<char>(0xE0 | (code >> 12)));
                            out.push_back(static_cast<char>(0x80 | ((code >> 6) & 0x3F)));
                            out.push_back(static_cast<char>(0x80 | (code & 0x3F)));
                        }
                        break;
                    }
                    default: out.push_back(esc); break;
                }
            } else {
                out.push_back(c);
            }
        }
        return false;
    }

    bool parse_number(JsonValue& out) {
        const char* start = s_.c_str() + pos_;
        char* end_d = nullptr;
        double dv = std::strtod(start, &end_d);
        if (end_d == start) return false;
        char* end_i = nullptr;
        int64_t iv = std::strtoll(start, &end_i, 10);
        out.type = JsonValue::Type::Number;
        out.nval = dv;
        out.ival = (end_i == end_d) ? iv : static_cast<int64_t>(std::llround(dv));
        pos_ = static_cast<size_t>(end_d - s_.c_str());
        return true;
    }

    bool parse_array(JsonValue& out) {
        ++pos_; // skip '['
        ++depth_;
        out.type = JsonValue::Type::Array;
        out.arr.clear();
        skip_ws();
        if (pos_ < s_.size() && s_[pos_] == ']') {
            ++pos_;
            --depth_;
            return true;
        }
        while (pos_ < s_.size()) {
            JsonValue elem;
            if (!parse_value(elem)) { --depth_; return false; }
            out.arr.push_back(std::move(elem));
            skip_ws();
            if (pos_ < s_.size() && s_[pos_] == ',') {
                ++pos_;
                continue;
            }
            if (pos_ < s_.size() && s_[pos_] == ']') {
                ++pos_;
                --depth_;
                return true;
            }
            --depth_;
            return false;
        }
        --depth_;
        return false;
    }

    bool parse_object(JsonValue& out) {
        ++pos_; // skip '{'
        ++depth_;
        out.type = JsonValue::Type::Object;
        out.obj.clear();
        skip_ws();
        if (pos_ < s_.size() && s_[pos_] == '}') {
            ++pos_;
            --depth_;
            return true;
        }
        while (pos_ < s_.size()) {
            skip_ws();
            std::string key;
            if (!parse_string(key)) { --depth_; return false; }
            skip_ws();
            if (pos_ >= s_.size() || s_[pos_] != ':') { --depth_; return false; }
            ++pos_;
            JsonValue val;
            if (!parse_value(val)) { --depth_; return false; }
            out.obj[std::move(key)] = std::move(val);
            skip_ws();
            if (pos_ < s_.size() && s_[pos_] == ',') {
                ++pos_;
                continue;
            }
            if (pos_ < s_.size() && s_[pos_] == '}') {
                ++pos_;
                --depth_;
                return true;
            }
            --depth_;
            return false;
        }
        --depth_;
        return false;
    }
};

std::mutex& instances_registry_mutex() {
    static std::mutex m;
    return m;
}

void update_instances_registry(uint16_t port, bool add, const std::string& project_name) {
    if (port == 0) return;
    try {
        const char* home = std::getenv("HOME");
        if (!home || !*home) return;
        namespace fs = std::filesystem;
        const fs::path cache_dir = fs::path(home) / ".cache/ku-seu";
        std::error_code ec;
        fs::create_directories(cache_dir, ec);
        const fs::path reg_path = cache_dir / "instances.json";

        std::lock_guard<std::mutex> lk(instances_registry_mutex());

        struct InstanceEntry {
            uint16_t port = 0;
            int64_t pid = 0;
            std::string project;
        };
        std::vector<InstanceEntry> entries;

        if (fs::exists(reg_path, ec)) {
            std::ifstream ifs(reg_path);
            if (ifs) {
                std::ostringstream buf;
                buf << ifs.rdbuf();
                JsonValue root;
                JsonParser parser(buf.str());
                if (parser.parse(root)) {
                    if (const auto* arr = root.get("instances"); arr && arr->type == JsonValue::Type::Array) {
                        for (const auto& item : arr->arr) {
                            if (item.type != JsonValue::Type::Object) continue;
                            const auto* pv = item.get("port");
                            const auto* pidv = item.get("pid");
                            if (!pv || pv->type != JsonValue::Type::Number) continue;
                            int64_t p_i = pv->as_int64(0);
                            int64_t pid_i = pidv ? pidv->as_int64(0) : 0;
                            if (p_i <= 0 || p_i > 65535) continue;
                            // Prune entries belonging to dead processes
                            if (pid_i > 0 && ::kill(static_cast<pid_t>(pid_i), 0) != 0 && errno == ESRCH) {
                                continue;
                            }
                            std::string proj = item.get("project") ? item.get("project")->as_string() : "";
                            entries.push_back({static_cast<uint16_t>(p_i), pid_i, std::move(proj)});
                        }
                    }
                }
            }
        }

        const int64_t my_pid = static_cast<int64_t>(::getpid());
        entries.erase(
            std::remove_if(entries.begin(), entries.end(), [&](const InstanceEntry& e) {
                return e.port == port && (e.pid == my_pid || add);
            }),
            entries.end());

        if (add) {
            entries.push_back({port, my_pid, project_name});
        }

        std::sort(entries.begin(), entries.end(), [](const InstanceEntry& a, const InstanceEntry& b) {
            return a.port < b.port;
        });

        std::ostringstream ss;
        ss << "{\"instances\":[";
        for (size_t i = 0; i < entries.size(); ++i) {
            if (i > 0) ss << ",";
            ss << "{\"port\":" << entries[i].port
               << ",\"pid\":" << entries[i].pid
               << ",\"project\":\"" << json_escape(entries[i].project) << "\"}";
        }
        ss << "]}";

        const fs::path tmp_path = cache_dir / ("instances.json.tmp." + std::to_string(my_pid));
        {
            std::ofstream ofs(tmp_path, std::ios::trunc);
            if (!ofs) return;
            ofs << ss.str();
        }
        fs::rename(tmp_path, reg_path, ec);
        if (ec) {
            // Fallback direct write if rename failed
            std::ofstream ofs(reg_path, std::ios::trunc);
            if (ofs) ofs << ss.str();
            fs::remove(tmp_path, ec);
        }
    } catch (...) {
        // Never allow registry I/O errors to disrupt audio/server lifecycle
    }
}

double json_get_double(const std::string& body, const std::string& key, double def = 0.0) {
    auto pos = body.find("\"" + key + "\"");
    if (pos == std::string::npos) return def;
    auto colon = body.find(':', pos + key.size() + 2);
    if (colon == std::string::npos) return def;
    return std::atof(body.c_str() + colon + 1);
}

std::vector<float> json_get_float_array(const std::string& body, const std::string& key) {
    std::vector<float> out;
    auto pos = body.find("\"" + key + "\"");
    if (pos == std::string::npos) return out;
    auto lb = body.find('[', pos);
    auto rb = body.find(']', lb);
    if (lb == std::string::npos || rb == std::string::npos) return out;
    std::string sub = body.substr(lb + 1, rb - lb - 1);
    std::replace(sub.begin(), sub.end(), ',', ' ');
    std::istringstream iss(sub);
    float v = 0.0f;
    while (iss >> v) out.push_back(v);
    return out;
}

std::string note_to_json(const diffsinger::UstxNote& n) {
    std::ostringstream ss;
    ss << "{"
       << "\"id\":" << n.id
       << ",\"position_ticks\":" << n.position_ticks
       << ",\"duration_ticks\":" << n.duration_ticks
       << ",\"beat\":" << (static_cast<double>(n.position_ticks) / 480.0)
       << ",\"duration_beats\":" << (static_cast<double>(n.duration_ticks) / 480.0)
       << ",\"midi\":" << n.midi_note
       << ",\"lyric\":\"" << json_escape(n.lyric) << "\""
       << ",\"lang\":\"" << json_escape(n.lang) << "\""
       << ",\"override\":" << (n.has_phoneme_override ? "true" : "false")
       << ",\"tension\":" << n.tension
       << ",\"breathiness\":" << n.breathiness
       << ",\"velocity\":" << n.velocity
       << ",\"pitch_offset\":" << n.pitch_offset
       << ",\"vibrato_depth\":" << n.vibrato_depth
       << ",\"phonemes\":[";
    for (size_t i = 0; i < n.phonemes.size(); ++i) {
        if (i > 0) ss << ",";
        ss << "{\"symbol\":\"" << json_escape(n.phonemes[i].symbol)
           << "\",\"ratio\":" << n.phonemes[i].duration_ratio
           << ",\"vowel\":" << (n.phonemes[i].is_vowel ? "true" : "false") << "}";
    }
    ss << "]}";
    return ss.str();
}

} // namespace

bool VocalSession::init(const std::filesystem::path& voicebank_dir,
                        const std::filesystem::path& compiled_ane_vocoder_dir,
                        const std::filesystem::path& initial_ustx) {
    std::lock_guard<std::mutex> lk(mu_);
    bool ok = engine_.is_loaded();
    if (!ok) {
        ok = engine_.load(voicebank_dir, compiled_ane_vocoder_dir);
    }
    if (project_.notes.empty() && !initial_ustx.empty() && std::filesystem::exists(initial_ustx)) {
        if (auto p = diffsinger::load_ustx(initial_ustx)) {
            project_ = std::move(*p);
            synth_params_.bpm = project_.bpm;
            engine_.phonemizer().phonemize_notes(project_.notes, project_.default_lang);
        }
    }
    revision_.fetch_add(1, std::memory_order_release);
    return ok;
}

std::string VocalSession::serialize_project_state() const {
    std::lock_guard<std::mutex> lk(mu_);
    std::ostringstream ss;
    ss << std::setprecision(7);
    ss << "{\"version\":4"
       << ",\"name\":\"" << json_escape(project_.name) << "\""
       << ",\"singer\":\"" << json_escape(project_.singer) << "\""
       << ",\"bpm\":" << project_.bpm
       << ",\"default_lang\":\"" << json_escape(project_.default_lang) << "\""
       << ",\"notes\":[";
    for (size_t i = 0; i < project_.notes.size(); ++i) {
        const auto& n = project_.notes[i];
        if (i > 0) ss << ",";
        ss << "{"
           << "\"position_ticks\":" << n.position_ticks
           << ",\"duration_ticks\":" << n.duration_ticks
           << ",\"midi_note\":" << n.midi_note
           << ",\"lyric\":\"" << json_escape(n.lyric) << "\""
           << ",\"lang\":\"" << json_escape(n.lang) << "\""
           << ",\"has_phoneme_override\":" << (n.has_phoneme_override ? "true" : "false")
           << ",\"phonemes\":[";
        for (size_t p = 0; p < n.phonemes.size(); ++p) {
            if (p > 0) ss << ",";
            ss << "{\"symbol\":\"" << json_escape(n.phonemes[p].symbol) << "\""
               << ",\"duration_ratio\":" << n.phonemes[p].duration_ratio
               << ",\"is_vowel\":" << (n.phonemes[p].is_vowel ? "true" : "false") << "}";
        }
        ss << "]"
           << ",\"delivery\":" << static_cast<int>(n.delivery)
           << ",\"tension\":" << n.tension
           << ",\"breathiness\":" << n.breathiness
           << ",\"vibrato_depth\":" << n.vibrato_depth
           << ",\"pitch_offset\":" << n.pitch_offset
           << "}";
    }
    ss << "]}";
    return ss.str();
}

bool VocalSession::restore_project_state(const std::string& json) {
    if (json.empty()) return false;
    JsonValue root;
    JsonParser parser(json);
    if (!parser.parse(root) || root.type != JsonValue::Type::Object) {
        return false;
    }

    std::lock_guard<std::mutex> lk(mu_);
    if (const auto* v = root.get("name"); v && v->type == JsonValue::Type::String) {
        project_.name = v->sval;
    }
    if (const auto* v = root.get("singer"); v && v->type == JsonValue::Type::String && !v->sval.empty()) {
        project_.singer = v->sval;
    }
    if (const auto* v = root.get("bpm"); v && v->type == JsonValue::Type::Number && v->nval > 0.0) {
        project_.bpm = v->nval;
    }
    if (const auto* v = root.get("default_lang"); v && v->type == JsonValue::Type::String && !v->sval.empty()) {
        project_.default_lang = v->sval;
    }

    if (const auto* notes_v = root.get("notes"); notes_v && notes_v->type == JsonValue::Type::Array) {
        project_.notes.clear();
        project_.notes.reserve(notes_v->arr.size());
        bool needs_rephonemize = false;
        for (size_t i = 0; i < notes_v->arr.size(); ++i) {
            const auto& nv = notes_v->arr[i];
            if (nv.type != JsonValue::Type::Object) continue;
            diffsinger::UstxNote n{};
            n.id = static_cast<int>(project_.notes.size());
            if (const auto* v = nv.get("position_ticks")) n.position_ticks = std::max<int64_t>(0, v->as_int64(0));
            if (const auto* v = nv.get("duration_ticks")) n.duration_ticks = std::max<int64_t>(1, v->as_int64(480));
            if (const auto* v = nv.get("midi_note")) {
                n.midi_note = std::clamp(static_cast<int>(v->as_int64(60)), 0, 127);
            } else if (const auto* vm = nv.get("midi")) {
                n.midi_note = std::clamp(static_cast<int>(vm->as_int64(60)), 0, 127);
            }
            if (const auto* v = nv.get("lyric")) n.lyric = v->as_string();
            if (const auto* v = nv.get("lang"); v && v->type == JsonValue::Type::String && !v->sval.empty()) {
                n.lang = v->sval;
            } else {
                n.lang = project_.default_lang;
            }
            if (const auto* v = nv.get("has_phoneme_override")) n.has_phoneme_override = v->as_bool(false);
            if (const auto* v = nv.get("delivery")) {
                if (v->type == JsonValue::Type::Number) {
                    int d = static_cast<int>(v->as_int64(0));
                    if (d == 1) n.delivery = diffsinger::VocalDelivery::Rap;
                    else if (d == 2) n.delivery = diffsinger::VocalDelivery::Spoken;
                    else n.delivery = diffsinger::VocalDelivery::Sing;
                } else if (v->type == JsonValue::Type::String) {
                    if (v->sval == "rap") n.delivery = diffsinger::VocalDelivery::Rap;
                    else if (v->sval == "spoken") n.delivery = diffsinger::VocalDelivery::Spoken;
                    else n.delivery = diffsinger::VocalDelivery::Sing;
                }
            }
            if (const auto* v = nv.get("tension")) n.tension = static_cast<float>(v->as_double(0.0));
            if (const auto* v = nv.get("breathiness")) n.breathiness = static_cast<float>(v->as_double(0.0));
            if (const auto* v = nv.get("vibrato_depth")) n.vibrato_depth = static_cast<float>(v->as_double(0.25));
            if (const auto* v = nv.get("pitch_offset")) n.pitch_offset = static_cast<float>(v->as_double(0.0));

            if (const auto* phs = nv.get("phonemes"); phs && phs->type == JsonValue::Type::Array) {
                n.phonemes.reserve(phs->arr.size());
                for (const auto& pv : phs->arr) {
                    if (pv.type != JsonValue::Type::Object) continue;
                    diffsinger::PhonemeSlot slot{};
                    if (const auto* sv = pv.get("symbol")) slot.symbol = sv->as_string();
                    if (const auto* rv = pv.get("duration_ratio")) {
                        slot.duration_ratio = static_cast<float>(rv->as_double(0.0));
                    } else if (const auto* r2 = pv.get("ratio")) {
                        slot.duration_ratio = static_cast<float>(r2->as_double(0.0));
                    }
                    if (const auto* iv = pv.get("is_vowel"); iv && iv->type == JsonValue::Type::Bool) {
                        slot.is_vowel = iv->bval;
                    } else {
                        slot.is_vowel = diffsinger::DictionaryPhonemizer::is_vowel(slot.symbol);
                    }
                    n.phonemes.push_back(std::move(slot));
                }
            }
            if (!n.has_phoneme_override && n.phonemes.empty()) {
                needs_rephonemize = true;
            }
            project_.notes.push_back(std::move(n));
        }
        if (needs_rephonemize && engine_.phonemizer().vocab_size() > 0) {
            engine_.phonemizer().phonemize_notes(project_.notes, project_.default_lang);
        }
    }

    synth_params_.bpm = project_.bpm;
    revision_.fetch_add(1, std::memory_order_release);
    return true;
}

std::string VocalSession::handle_http_request(const std::string& method,
                                              const std::string& path,
                                              const std::string& body) {
    // Strip query string
    std::string route = path;
    std::string query;
    if (auto q = path.find('?'); q != std::string::npos) {
        route = path.substr(0, q);
        query = path.substr(q + 1);
    }

    // Signal any in-flight multi-phrase render to preempt between chunks before acquiring mu_
    if (method == "POST" && route == "/v1/render") {
        render_gen_.fetch_add(1, std::memory_order_acq_rel);
    }

    std::lock_guard<std::mutex> lk(mu_);

    if (method == "GET" && route == "/v1/status") {
        std::ostringstream ss;
        ss << "{\"ok\":true,\"engine\":\"ku-seu\",\"ane_ready\":" << (engine_.is_loaded() ? "true" : "false")
           << ",\"ane_acoustic\":" << (engine_.has_ane_acoustic() ? "true" : "false")
           << ",\"singer\":\"" << json_escape(engine_.voicebank().name) << "\""
           << ",\"project\":\"" << json_escape(project_.name) << "\""
           << ",\"bpm\":" << project_.bpm
           << ",\"note_count\":" << project_.notes.size()
           << ",\"rendered_phrases\":" << timeline_.phrase_count()
           << ",\"vocab_size\":" << engine_.phonemizer().vocab_size()
           << ",\"revision\":" << revision_.load()
           << ",\"last_render\":{\"total_ms\":" << last_stats_.total_ms
           << ",\"frontend_ms\":" << last_stats_.frontend_ms
           << ",\"acoustic_ms\":" << last_stats_.acoustic_ms
           << ",\"ane_vocoder_ms\":" << last_stats_.ane_vocoder_ms
           << ",\"used_ane_acoustic\":" << (last_stats_.used_ane_acoustic ? "true" : "false")
           << ",\"predictors\":{\"dur\":" << (last_stats_.has_dur_predictor ? "true" : "false")
           << ",\"pitch\":" << (last_stats_.has_pitch_predictor ? "true" : "false")
           << ",\"variance\":" << (last_stats_.has_variance_predictor ? "true" : "false") << "}"
           << ",\"samples\":" << last_stats_.num_samples << "}"
           << ",\"build\":{\"version\":\"" << KUSEU_VERSION_STRING
           << "\",\"channel\":\"" << KUSEU_CHANNEL_STRING
           << "\",\"git_sha\":\"" << KUSEU_GIT_SHA << "\"}"
           << ",\"languages\":[";
        auto langs = engine_.phonemizer().supported_languages();
        for (size_t i = 0; i < langs.size(); ++i) {
            if (i > 0) ss << ",";
            ss << "\"" << langs[i] << "\"";
        }
        ss << "]}";
        return ss.str();
    }

    if (method == "GET" && route == "/v1/singers") {
        namespace fs = std::filesystem;
        std::ostringstream ss;
        ss << "{\"ok\":true,\"singers\":[";
        if (const char* home = std::getenv("HOME")) {
            fs::path sdir = fs::path(home) / "Library/OpenUtau/Singers";
            bool first = true;
            if (fs::exists(sdir)) {
                for (const auto& entry : fs::directory_iterator(sdir)) {
                    if (!entry.is_directory()) continue;
                    auto vb = diffsinger::load_voicebank(entry.path());
                    if (!vb) continue;
                    if (!first) ss << ",";
                    first = false;
                    ss << "{\"name\":\"" << json_escape(vb->name)
                       << "\",\"path\":\"" << json_escape(entry.path().string())
                       << "\",\"hidden_size\":" << vb->hidden_size
                       << ",\"languages\":" << vb->dictionaries.size() << "}";
                }
            }
        }
        ss << "]}";
        return ss.str();
    }

    if (method == "GET" && route == "/v1/logs") {
        size_t limit = 100;
        kuseu::log::Level min_lvl = kuseu::log::Level::Trace;
        std::string mod_filter;
        if (auto p = query.find("limit="); p != std::string::npos) {
            limit = static_cast<size_t>(std::clamp(std::atoi(query.c_str() + p + 6), 1, 512));
        }
        if (auto p = query.find("level="); p != std::string::npos) {
            auto end = query.find('&', p + 6);
            min_lvl = kuseu::log::parse_level(query.substr(p + 6, end == std::string::npos ? std::string::npos : end - (p + 6)), kuseu::log::Level::Trace);
        }
        if (auto p = query.find("mod="); p != std::string::npos) {
            auto end = query.find('&', p + 4);
            mod_filter = query.substr(p + 4, end == std::string::npos ? std::string::npos : end - (p + 4));
        }
        return kuseu::log::Logger::instance().recent_logs_json(limit, min_lvl, mod_filter);
    }

    if (method == "POST" && route == "/v1/logs/level") {
        std::string lvl_str = json_get_string(body, "level", "info");
        auto lvl = kuseu::log::parse_level(lvl_str, kuseu::log::Level::Info);
        kuseu::log::Logger::instance().set_level(lvl);
        KUSEU_LOG(Info, "agent", "log_level_changed", kuseu::log::level_name(lvl));
        return std::string("{\"ok\":true,\"level\":\"") + kuseu::log::level_name(lvl) + "\"}";
    }

    if (method == "POST" && route == "/v1/singers/load") {
        std::string spath = json_get_string(body, "path");
        namespace fs = std::filesystem;
        const char* home = std::getenv("HOME");
        fs::path voc_dir = home ? (fs::path(home) / "dev/ku-seu/.cache/chiaki_vocoder_t32") : fs::path{};
        if (!engine_.load(spath, voc_dir)) {
            return "{\"ok\":false,\"error\":\"failed to load singer\"}";
        }
        engine_.phonemizer().phonemize_notes(project_.notes, project_.default_lang);
        revision_.fetch_add(1, std::memory_order_release);
        return std::string("{\"ok\":true,\"singer\":\"") + json_escape(engine_.voicebank().name) + "\"}";
    }

    if (method == "GET" && route == "/v1/notes") {
        int offset = 0, limit = 64;
        if (auto p = query.find("offset="); p != std::string::npos) offset = std::atoi(query.c_str() + p + 7);
        if (auto p = query.find("limit="); p != std::string::npos) limit = std::atoi(query.c_str() + p + 6);
        offset = std::max(0, offset);
        limit = std::clamp(limit, 1, 512);

        std::ostringstream ss;
        ss << "{\"ok\":true,\"total\":" << project_.notes.size() << ",\"notes\":[";
        int emitted = 0;
        for (size_t i = static_cast<size_t>(offset); i < project_.notes.size() && emitted < limit; ++i, ++emitted) {
            if (emitted > 0) ss << ",";
            ss << note_to_json(project_.notes[i]);
        }
        ss << "]}";
        return ss.str();
    }

    if (method == "POST" && route == "/v1/notes/lyric") {
        int id = json_get_int(body, "id", -1);
        std::string lyric = json_get_string(body, "lyric");
        if (id < 0 || static_cast<size_t>(id) >= project_.notes.size()) {
            return "{\"ok\":false,\"error\":\"invalid note id\"}";
        }
        auto& n = project_.notes[static_cast<size_t>(id)];
        n.lyric = lyric;
        n.has_phoneme_override = false;
        engine_.phonemizer().phonemize_notes(project_.notes, project_.default_lang);
        revision_.fetch_add(1, std::memory_order_release);
        return std::string("{\"ok\":true,\"note\":") + note_to_json(n) + "}";
    }

    if (method == "POST" && route == "/v1/notes/add") {
        int64_t pos_ticks = std::max<int64_t>(0, json_get_int64(body, "position_ticks", 0));
        int64_t dur_ticks = std::max<int64_t>(30, json_get_int64(body, "duration_ticks", 480));
        int midi = json_has_key(body, "midi") ? json_get_int(body, "midi", 60)
                                              : json_get_int(body, "midi_note", 60);
        std::string lyric = json_get_string(body, "lyric", "la");
        if (lyric.empty()) lyric = "la";

        diffsinger::UstxNote n{};
        n.position_ticks = pos_ticks;
        n.duration_ticks = dur_ticks;
        n.midi_note = std::clamp(midi, 0, 127);
        n.lyric = lyric;
        n.lang = project_.default_lang;
        n.has_phoneme_override = false;

        // Insert in chronological order by position_ticks
        auto ins = std::upper_bound(
            project_.notes.begin(), project_.notes.end(), n.position_ticks,
            [](int64_t t, const diffsinger::UstxNote& existing) { return t < existing.position_ticks; });
        const size_t idx = static_cast<size_t>(std::distance(project_.notes.begin(), ins));
        project_.notes.insert(ins, std::move(n));
        for (size_t i = 0; i < project_.notes.size(); ++i) {
            project_.notes[i].id = static_cast<int>(i);
        }
        engine_.phonemizer().phonemize_notes(project_.notes, project_.default_lang);
        revision_.fetch_add(1, std::memory_order_release);
        return "{\"ok\":true,\"id\":" + std::to_string(idx) +
               ",\"total\":" + std::to_string(project_.notes.size()) +
               ",\"note\":" + note_to_json(project_.notes[idx]) + "}";
    }

    if (method == "POST" && route == "/v1/notes/update") {
        int id = json_get_int(body, "id", -1);
        if (id < 0 || static_cast<size_t>(id) >= project_.notes.size()) {
            return "{\"ok\":false,\"error\":\"invalid note id\"}";
        }
        auto& n = project_.notes[static_cast<size_t>(id)];
        if (json_has_key(body, "position_ticks")) {
            n.position_ticks = std::max<int64_t>(0, json_get_int64(body, "position_ticks", n.position_ticks));
        }
        if (json_has_key(body, "duration_ticks")) {
            n.duration_ticks = std::max<int64_t>(30, json_get_int64(body, "duration_ticks", n.duration_ticks));
        }
        if (json_has_key(body, "midi")) {
            n.midi_note = std::clamp(json_get_int(body, "midi", n.midi_note), 0, 127);
        } else if (json_has_key(body, "midi_note")) {
            n.midi_note = std::clamp(json_get_int(body, "midi_note", n.midi_note), 0, 127);
        }
        revision_.fetch_add(1, std::memory_order_release);
        return std::string("{\"ok\":true,\"note\":") + note_to_json(n) + "}";
    }

    if (method == "POST" && route == "/v1/notes/delete") {
        int id = json_get_int(body, "id", -1);
        if (id < 0 || static_cast<size_t>(id) >= project_.notes.size()) {
            return "{\"ok\":false,\"error\":\"invalid note id\"}";
        }
        project_.notes.erase(project_.notes.begin() + static_cast<ptrdiff_t>(id));
        for (size_t i = 0; i < project_.notes.size(); ++i) {
            project_.notes[i].id = static_cast<int>(i);
        }
        revision_.fetch_add(1, std::memory_order_release);
        return "{\"ok\":true,\"deleted_id\":" + std::to_string(id) +
               ",\"total\":" + std::to_string(project_.notes.size()) + "}";
    }

    if (method == "POST" && route == "/v1/phonemes/reset") {
        int id = json_get_int(body, "id", -1);
        if (id < 0 || static_cast<size_t>(id) >= project_.notes.size()) {
            return "{\"ok\":false,\"error\":\"invalid note id\"}";
        }
        auto& n = project_.notes[static_cast<size_t>(id)];
        n.has_phoneme_override = false;
        n.phonemes.clear();
        engine_.phonemizer().phonemize_notes(project_.notes, project_.default_lang);
        revision_.fetch_add(1, std::memory_order_release);
        return std::string("{\"ok\":true,\"note\":") + note_to_json(n) + "}";
    }

    if (method == "POST" && route == "/v1/phonemes/validate") {
        std::string spec = json_get_string(body, "phonemes");
        std::string lang = json_get_string(body, "lang", project_.default_lang);
        auto vr = engine_.phonemizer().parse_and_validate_phonemes(spec, lang);
        std::ostringstream ss;
        ss << "{\"ok\":true,\"valid\":" << (vr.valid ? "true" : "false") << ",\"resolved\":[";
        for (size_t i = 0; i < vr.resolved.size(); ++i) {
            if (i > 0) ss << ",";
            ss << "\"" << json_escape(vr.resolved[i].symbol) << "\"";
        }
        ss << "],\"invalid\":[";
        for (size_t i = 0; i < vr.invalid_symbols.size(); ++i) {
            if (i > 0) ss << ",";
            ss << "\"" << json_escape(vr.invalid_symbols[i]) << "\"";
        }
        ss << "]}";
        return ss.str();
    }

    if (method == "POST" && route == "/v1/phonemes/set") {
        int id = json_get_int(body, "id", -1);
        std::string spec = json_get_string(body, "phonemes");
        if (id < 0 || static_cast<size_t>(id) >= project_.notes.size()) {
            return "{\"ok\":false,\"error\":\"invalid note id\"}";
        }
        auto& n = project_.notes[static_cast<size_t>(id)];
        auto vr = engine_.phonemizer().parse_and_validate_phonemes(spec, n.lang);
        if (!vr.valid) {
            std::ostringstream ss;
            ss << "{\"ok\":false,\"error\":\"unrecognized phonemes\",\"invalid\":[";
            for (size_t i = 0; i < vr.invalid_symbols.size(); ++i) {
                if (i > 0) ss << ",";
                ss << "\"" << json_escape(vr.invalid_symbols[i]) << "\"";
            }
            ss << "]}";
            return ss.str();
        }
        n.phonemes = std::move(vr.resolved);
        n.has_phoneme_override = true;
        revision_.fetch_add(1, std::memory_order_release);
        return std::string("{\"ok\":true,\"note\":") + note_to_json(n) + "}";
    }

    if (method == "POST" && route == "/v1/phonemes/timing") {
        int id = json_get_int(body, "id", -1);
        auto ratios = json_get_float_array(body, "ratios");
        if (id < 0 || static_cast<size_t>(id) >= project_.notes.size()) {
            return "{\"ok\":false,\"error\":\"invalid note id\"}";
        }
        auto& n = project_.notes[static_cast<size_t>(id)];
        if (ratios.size() != n.phonemes.size()) {
            return "{\"ok\":false,\"error\":\"ratios length must match phoneme count\"}";
        }
        float sum = 0.0f;
        for (float r : ratios) sum += std::max(0.01f, r);
        for (size_t i = 0; i < ratios.size(); ++i) {
            n.phonemes[i].duration_ratio = std::max(0.01f, ratios[i]) / sum;
        }
        n.has_phoneme_override = true;
        revision_.fetch_add(1, std::memory_order_release);
        return std::string("{\"ok\":true,\"note\":") + note_to_json(n) + "}";
    }

    if (method == "POST" && route == "/v1/phonemes/preset") {
        int id = json_get_int(body, "id", -1);
        std::string preset = json_get_string(body, "preset");
        if (id < 0 || static_cast<size_t>(id) >= project_.notes.size()) {
            return "{\"ok\":false,\"error\":\"invalid note id\"}";
        }
        auto& n = project_.notes[static_cast<size_t>(id)];
        if (!diffsinger::DictionaryPhonemizer::apply_articulation_preset(n, preset)) {
            return "{\"ok\":false,\"error\":\"unknown preset (use belting|legato|staccato|breathy|whisper|operatic)\"}";
        }
        revision_.fetch_add(1, std::memory_order_release);
        return std::string("{\"ok\":true,\"note\":") + note_to_json(n) + "}";
    }

    if (method == "POST" && route == "/v1/notes/sync_midi") {
        // Bidirectional DAW -> ku-seu MIDI sync:
        // Expects {"notes":[{"beat":8.0,"duration_beats":0.5,"midi":73},...]}
        // Updates pitch & timing of existing notes while preserving lyrics, phonemes & expression.
        struct IncomingMidi {
            int64_t pos_ticks = 0;
            int64_t dur_ticks = 480;
            int midi = 60;
        };
        std::vector<IncomingMidi> incoming;
        size_t pos = body.find("\"notes\"");
        if (pos != std::string::npos) {
            pos = body.find('[', pos);
            while (pos != std::string::npos) {
                size_t obj_start = body.find('{', pos);
                if (obj_start == std::string::npos) break;
                size_t obj_end = body.find('}', obj_start);
                if (obj_end == std::string::npos) break;
                std::string obj = body.substr(obj_start, obj_end - obj_start + 1);
                double beat = json_get_double(obj, "beat", -1.0);
                double dur_b = json_get_double(obj, "duration_beats", 0.5);
                int midi = json_get_int(obj, "midi", -1);
                if (beat >= 0.0 && midi >= 0 && midi <= 127) {
                    incoming.push_back({
                        static_cast<int64_t>(std::llround(beat * 480.0)),
                        std::max<int64_t>(30, static_cast<int64_t>(std::llround(dur_b * 480.0))),
                        midi
                    });
                }
                pos = obj_end + 1;
            }
        }
        if (incoming.empty()) {
            return "{\"ok\":false,\"error\":\"no valid midi notes in payload\"}";
        }
        std::sort(incoming.begin(), incoming.end(), [](const IncomingMidi& a, const IncomingMidi& b) {
            return a.pos_ticks < b.pos_ticks;
        });

        size_t updated = 0, added = 0;
        const size_t existing_n = project_.notes.size();
        for (size_t i = 0; i < incoming.size(); ++i) {
            if (i < existing_n) {
                auto& dst = project_.notes[i];
                if (dst.position_ticks != incoming[i].pos_ticks ||
                    dst.duration_ticks != incoming[i].dur_ticks ||
                    dst.midi_note != incoming[i].midi) {
                    dst.position_ticks = incoming[i].pos_ticks;
                    dst.duration_ticks = incoming[i].dur_ticks;
                    dst.midi_note = incoming[i].midi;
                    ++updated;
                }
            } else {
                diffsinger::UstxNote n;
                n.position_ticks = incoming[i].pos_ticks;
                n.duration_ticks = incoming[i].dur_ticks;
                n.midi_note = incoming[i].midi;
                n.lyric = "la";
                n.lang = project_.default_lang;
                project_.notes.push_back(std::move(n));
                ++added;
            }
        }
        if (incoming.size() < existing_n) {
            project_.notes.resize(incoming.size());
        }
        if (added > 0) {
            engine_.phonemizer().phonemize_notes(project_.notes, project_.default_lang);
        }
        revision_.fetch_add(1, std::memory_order_release);
        std::ostringstream ss;
        ss << "{\"ok\":true,\"total\":" << project_.notes.size()
           << ",\"updated\":" << updated << ",\"added\":" << added << "}";
        return ss.str();
    }

    if (method == "POST" && route == "/v1/midi/export") {
        std::string mpath = json_get_string(body, "path");
        if (mpath.empty()) return "{\"ok\":false,\"error\":\"missing path\"}";
        std::vector<dsp::MidiExportNote> mnotes;
        mnotes.reserve(project_.notes.size());
        for (const auto& n : project_.notes) {
            mnotes.push_back({n.position_ticks, n.duration_ticks, n.midi_note, 100, n.lyric});
        }
        bool ok = dsp::write_midi_file(mpath, mnotes, project_.bpm,
                                       project_.name.empty() ? "ku-seu Vocal" : project_.name);
        if (!ok) return "{\"ok\":false,\"error\":\"failed to write midi file\"}";
        return "{\"ok\":true,\"path\":\"" + json_escape(mpath) + "\",\"notes\":" +
               std::to_string(mnotes.size()) + "}";
    }

    if (method == "POST" && route == "/v1/ustx/load") {
        std::string upath = json_get_string(body, "path");
        auto p = diffsinger::load_ustx(upath);
        if (!p) return "{\"ok\":false,\"error\":\"failed to load ustx\"}";
        project_ = std::move(*p);
        synth_params_.bpm = project_.bpm;
        engine_.phonemizer().phonemize_notes(project_.notes, project_.default_lang);
        revision_.fetch_add(1, std::memory_order_release);
        std::ostringstream ss;
        ss << "{\"ok\":true,\"project\":\"" << json_escape(project_.name)
           << "\",\"notes\":" << project_.notes.size() << ",\"bpm\":" << project_.bpm << "}";
        return ss.str();
    }

    if (method == "POST" && route == "/v1/ustx/save") {
        std::string upath = json_get_string(body, "path");
        if (!diffsinger::save_ustx(project_, upath)) {
            return "{\"ok\":false,\"error\":\"failed to save ustx\"}";
        }
        return std::string("{\"ok\":true,\"saved\":\"") + json_escape(upath) + "\"}";
    }

    if (method == "GET" && route == "/v1/voice_colors") {
        auto cols = engine_.voice_colors();
        std::ostringstream ss;
        ss << "{\"ok\":true,\"voice_colors\":[";
        for (size_t i = 0; i < cols.size(); ++i) {
            if (i > 0) ss << ",";
            ss << "\"" << json_escape(cols[i]) << "\"";
        }
        ss << "]}";
        return ss.str();
    }

    if (method == "POST" && route == "/v1/hifisampler/load") {
        std::string dir = json_get_string(body, "path");
        if (dir.empty()) return "{\"ok\":false,\"error\":\"missing path\"}";
        if (!hifisampler_.load_oto_voicebank(dir)) {
            return "{\"ok\":false,\"error\":\"failed to load oto.ini voicebank\"}";
        }
        return "{\"ok\":true,\"entries\":" + std::to_string(hifisampler_.entry_count()) + "}";
    }

    if (method == "POST" && route == "/v1/hifisampler/render") {
        if (!hifisampler_.is_loaded() || project_.notes.empty()) {
            return "{\"ok\":false,\"error\":\"hifisampler or notes not loaded\"}";
        }
        dsp::TempoMap tmap(project_.bpm);
        auto ph = hifisampler_.render_notes(project_.notes, tmap, engine_.ane_vocoder());
        if (!ph) return "{\"ok\":false,\"error\":\"hifisampler render failed\"}";
        timeline_.publish({ph});
        return "{\"ok\":true,\"samples\":" + std::to_string(ph->mono_pcm.size()) + "}";
    }

    if (method == "POST" && route == "/v1/vocal/import") {
        std::string wpath = json_get_string(body, "path");
        if (wpath.empty()) return "{\"ok\":false,\"error\":\"missing path\"}";
        auto res = diffsinger::VocalImporter::transcribe_dry_vocal(wpath, project_.bpm, project_.default_lang);
        if (res.notes.empty()) {
            return "{\"ok\":false,\"error\":\"no voiced notes detected in wav\"}";
        }
        project_.notes = std::move(res.notes);
        engine_.phonemizer().phonemize_notes(project_.notes, project_.default_lang);
        revision_.fetch_add(1, std::memory_order_release);
        std::ostringstream ss;
        ss << "{\"ok\":true,\"notes\":" << project_.notes.size()
           << ",\"voiced_frames\":" << res.voiced_frames
           << ",\"duration_sec\":" << res.duration_sec << "}";
        return ss.str();
    }

    if (method == "POST" && route == "/v1/notes/delivery") {
        int id = json_get_int(body, "id", -1);
        std::string del = json_get_string(body, "delivery", "sing");
        if (id < 0 || static_cast<size_t>(id) >= project_.notes.size()) {
            return "{\"ok\":false,\"error\":\"invalid note id\"}";
        }
        auto& n = project_.notes[static_cast<size_t>(id)];
        if (del == "rap") n.delivery = diffsinger::VocalDelivery::Rap;
        else if (del == "spoken") n.delivery = diffsinger::VocalDelivery::Spoken;
        else n.delivery = diffsinger::VocalDelivery::Sing;
        revision_.fetch_add(1, std::memory_order_release);
        return "{\"ok\":true,\"id\":" + std::to_string(id) + ",\"delivery\":\"" + json_escape(del) + "\"}";
    }

    if (method == "POST" && route == "/v1/choir/render") {
        std::string preset = json_get_string(body, "preset", "unison_4");
        int start_note = std::max(0, json_get_int(body, "start_note", 0));
        int count = json_get_int(body, "count", std::min(12, static_cast<int>(project_.notes.size())));
        std::string wav_out = json_get_string(body, "wav_out");
        if (project_.notes.empty() || static_cast<size_t>(start_note) >= project_.notes.size()) {
            return "{\"ok\":false,\"error\":\"no notes in range\"}";
        }
        size_t end_note = std::min(project_.notes.size(), static_cast<size_t>(start_note + std::max(1, count)));
        std::vector<diffsinger::UstxNote> slice(
            project_.notes.begin() + start_note, project_.notes.begin() + static_cast<ptrdiff_t>(end_note));
        auto voices = diffsinger::AneChoirEngine::preset_voices(preset);
        diffsinger::GlobalSynthParams cp = synth_params_;
        cp.bpm = project_.bpm;
        cp.quality = diffsinger::RenderQuality::LQ;
        cp.diffusion_steps = 6;
        auto res = diffsinger::AneChoirEngine::render_choir(engine_, slice, cp, voices);
        if (!res.mono_mix) return "{\"ok\":false,\"error\":\"choir render failed\"}";
        timeline_.publish({res.mono_mix});
        bool saved = false;
        if (!wav_out.empty()) {
            saved = dsp::write_wav_pcm16(wav_out, res.mono_mix->mono_pcm.data(),
                                         res.mono_mix->mono_pcm.size(), res.mono_mix->sample_rate);
        }
        std::ostringstream ss;
        ss << "{\"ok\":true,\"preset\":\"" << json_escape(preset)
           << "\",\"voices\":" << res.voices_rendered
           << ",\"total_ms\":" << res.total_ms
           << ",\"integrated_lufs\":" << res.audio_quality.integrated_lufs
           << ",\"true_peak_dbtp\":" << res.audio_quality.true_peak_dbtp
           << ",\"wav_saved\":" << (saved ? "true" : "false") << "}";
        return ss.str();
    }

    if (method == "POST" && route == "/v1/vocal/clone") {
        std::string wpath = json_get_string(body, "path");
        std::string name = json_get_string(body, "name", "cloned");
        std::string enc = json_get_string(body, "encoder_onnx", "");
        if (wpath.empty()) return "{\"ok\":false,\"error\":\"missing path\"}";
        bool used_neural = false;
        auto emb = diffsinger::VocalImporter::extract_timbre_embedding(wpath, 256, enc, &used_neural);
        if (emb.empty()) return "{\"ok\":false,\"error\":\"failed to extract timbre embedding\"}";
        engine_.set_custom_speaker_embed(name, std::move(emb));
        return "{\"ok\":true,\"voice_color\":\"" + json_escape(name) +
               "\",\"dim\":256,\"used_neural_encoder\":" + (used_neural ? "true" : "false") + "}";
    }

    if (method == "POST" && route == "/v1/render") {
        int start_note = std::max(0, json_get_int(body, "start_note", 0));
        int count = json_get_int(body, "count", static_cast<int>(project_.notes.size()));
        std::string quality_str = json_get_string(body, "quality", "");
        std::string solver_str = json_get_string(body, "solver", "");
        int steps = json_get_int(body, "steps", 0);
        std::string wav_out = json_get_string(body, "wav_out");

        if (quality_str == "ultra") {
            synth_params_.quality = diffsinger::RenderQuality::UltraFast;
            synth_params_.solver = diffsinger::OdeSolver::Consistency2Step;
            if (steps <= 0) steps = 2;
        } else if (quality_str == "lq") {
            synth_params_.quality = diffsinger::RenderQuality::LQ;
            synth_params_.solver = diffsinger::OdeSolver::Euler;
            if (steps <= 0) steps = diffsinger::AneAcousticEngine::default_steps_for_quality(synth_params_.quality);
        } else if (quality_str == "mq") {
            synth_params_.quality = diffsinger::RenderQuality::MQ;
            synth_params_.solver = diffsinger::OdeSolver::Midpoint;
            if (steps <= 0) steps = diffsinger::AneAcousticEngine::default_steps_for_quality(synth_params_.quality);
        } else if (quality_str == "hq") {
            synth_params_.quality = diffsinger::RenderQuality::HQ;
            synth_params_.solver = diffsinger::OdeSolver::Midpoint;
            if (steps <= 0) steps = diffsinger::AneAcousticEngine::default_steps_for_quality(synth_params_.quality);
        }
        if (solver_str == "consistency1") synth_params_.solver = diffsinger::OdeSolver::Consistency1Step;
        else if (solver_str == "consistency2") synth_params_.solver = diffsinger::OdeSolver::Consistency2Step;
        else if (solver_str == "midpoint") synth_params_.solver = diffsinger::OdeSolver::Midpoint;
        else if (solver_str == "euler") synth_params_.solver = diffsinger::OdeSolver::Euler;
        if (steps <= 0) steps = synth_params_.diffusion_steps;

        std::string vc_a = json_get_string(body, "voice_color_a", "");
        std::string vc_b = json_get_string(body, "voice_color_b", "");
        if (!vc_a.empty()) synth_params_.voice_color_a = vc_a;
        if (!vc_b.empty()) synth_params_.voice_color_b = vc_b;
        if (body.find("\"voice_color_mix\"") != std::string::npos) {
            synth_params_.voice_color_mix = static_cast<float>(json_get_double(body, "voice_color_mix", 0.0));
        }
        if (body.find("\"breathiness\"") != std::string::npos) {
            synth_params_.breathiness_offset = static_cast<float>(json_get_double(body, "breathiness", 0.0));
        }
        if (body.find("\"tension\"") != std::string::npos) {
            synth_params_.tension_offset = static_cast<float>(json_get_double(body, "tension", 0.0));
        }
        if (body.find("\"pitch_shift\"") != std::string::npos) {
            synth_params_.pitch_shift_semitones = static_cast<float>(json_get_double(body, "pitch_shift", 0.0));
        }
        if (body.find("\"growl\"") != std::string::npos) {
            synth_params_.growl_offset = static_cast<float>(json_get_double(body, "growl", 0.0));
        }
        if (body.find("\"falsetto\"") != std::string::npos) {
            synth_params_.falsetto_offset = static_cast<float>(json_get_double(body, "falsetto", 0.0));
        }
        if (body.find("\"voicing\"") != std::string::npos) {
            synth_params_.voicing_scale = static_cast<float>(json_get_double(body, "voicing", 1.0));
        }
        if (body.find("\"formant_shift\"") != std::string::npos) {
            synth_params_.formant_shift_semitones = static_cast<float>(json_get_double(body, "formant_shift", 0.0));
        }
        std::string lstd = json_get_string(body, "loudness_standard", "");
        if (!lstd.empty()) {
            synth_params_.loudness_standard = dsp::parse_loudness_standard(lstd);
        }

        if (project_.notes.empty() || static_cast<size_t>(start_note) >= project_.notes.size()) {
            return "{\"ok\":false,\"error\":\"no notes in range\"}";
        }
        size_t end_note = std::min(project_.notes.size(), static_cast<size_t>(start_note + std::max(1, count)));

        synth_params_.bpm = project_.bpm;
        synth_params_.diffusion_steps = std::clamp(steps, 1, 50);

        const uint64_t my_gen = render_gen_.fetch_add(1, std::memory_order_acq_rel) + 1;

        // Split [start_note..end_note) into natural musical phrases (gap >= 480 ticks or max 16 notes/phrase)
        // so full-song renders fit cleanly in ANE windows and publish progressively to the lock-free timeline!
        std::vector<std::pair<size_t, size_t>> chunks;
        size_t c_start = static_cast<size_t>(start_note);
        for (size_t i = c_start + 1; i <= end_note; ++i) {
            bool split = (i == end_note) || ((i - c_start) >= 16);
            if (!split) {
                const auto& prev = project_.notes[i - 1];
                const auto& cur = project_.notes[i];
                const int64_t gap = cur.position_ticks - (prev.position_ticks + prev.duration_ticks);
                if (gap >= 480) split = true;
            }
            if (split) {
                chunks.push_back({c_start, i});
                c_start = i;
            }
        }

        // Playhead-first ordering: render the phrase containing (or nearest to) the current DAW playhead FIRST
        // for instant audible update (~250 ms), followed by the remaining phrases in natural order.
        if (chunks.size() > 1) {
            const int64_t playhead_ticks = static_cast<int64_t>(std::llround(std::max(0.0, daw_beat()) * 480.0));
            size_t best_idx = 0;
            int64_t best_dist = std::numeric_limits<int64_t>::max();
            for (size_t ci = 0; ci < chunks.size(); ++ci) {
                const auto [cs, ce] = chunks[ci];
                const int64_t chunk_start = project_.notes[cs].position_ticks;
                const int64_t chunk_end = project_.notes[ce - 1].position_ticks + project_.notes[ce - 1].duration_ticks;
                int64_t dist = 0;
                if (playhead_ticks < chunk_start) {
                    dist = chunk_start - playhead_ticks;
                } else if (playhead_ticks > chunk_end) {
                    dist = playhead_ticks - chunk_end;
                }
                if (dist < best_dist) {
                    best_dist = dist;
                    best_idx = ci;
                    if (dist == 0) break;
                }
            }
            if (best_idx > 0) {
                std::rotate(chunks.begin(),
                            chunks.begin() + static_cast<ptrdiff_t>(best_idx),
                            chunks.begin() + static_cast<ptrdiff_t>(best_idx + 1));
            }
        }

        diffsinger::FullSynthStats stats{};
        std::vector<std::shared_ptr<const dsp::RenderedPhrase>> rendered;
        rendered.reserve(chunks.size());
        bool preempted = false;

        for (size_t ci = 0; ci < chunks.size(); ++ci) {
            if (render_gen_.load(std::memory_order_acquire) != my_gen) {
                preempted = true;
                KUSEU_LOG_KV(Info, "agent", "render_preempted",
                             "preempted multi-phrase render for newer request", 0,
                             "\"rendered_phrases\":" + std::to_string(rendered.size()) +
                                 ",\"total_phrases\":" + std::to_string(chunks.size()) +
                                 ",\"gen\":" + std::to_string(my_gen));
                break;
            }
            const auto& [cs, ce] = chunks[ci];
            std::vector<diffsinger::UstxNote> slice(
                project_.notes.begin() + static_cast<ptrdiff_t>(cs),
                project_.notes.begin() + static_cast<ptrdiff_t>(ce));
            diffsinger::FullSynthStats st{};
            auto phrase = engine_.synthesize_notes(std::move(slice), synth_params_, &st);
            if (!phrase) continue;
            timeline_.merge_phrase(phrase);
            rendered.push_back(phrase);
            stats.phonemize_ms += st.phonemize_ms;
            stats.frontend_ms += st.frontend_ms;
            stats.acoustic_ms += st.acoustic_ms;
            stats.nsf_ms += st.nsf_ms;
            stats.ane_vocoder_ms += st.ane_vocoder_ms;
            stats.total_ms += st.total_ms;
            stats.num_frames += st.num_frames;
            stats.num_samples += st.num_samples;
            stats.num_phonemes += st.num_phonemes;
            stats.used_ane_acoustic = st.used_ane_acoustic;
            stats.has_dur_predictor = st.has_dur_predictor;
            stats.has_pitch_predictor = st.has_pitch_predictor;
            stats.has_variance_predictor = st.has_variance_predictor;
            stats.audio_quality = st.audio_quality;
        }
        if (rendered.empty()) {
            if (preempted) {
                return "{\"ok\":true,\"preempted\":true,\"phrases\":0,\"rendered_phrases\":" +
                       std::to_string(timeline_.phrase_count()) + "}";
            }
            return "{\"ok\":false,\"error\":\"synthesis failed\"}";
        }
        last_stats_ = stats;
        revision_.fetch_add(1, std::memory_order_release);

        bool wav_saved = false;
        double audio_sec = 0.0;
        if (!wav_out.empty()) {
            if (rendered.size() == 1) {
                wav_saved = dsp::write_wav_pcm16(wav_out, rendered[0]->mono_pcm.data(),
                                                 rendered[0]->mono_pcm.size(),
                                                 static_cast<uint32_t>(rendered[0]->sample_rate));
                audio_sec = static_cast<double>(rendered[0]->mono_pcm.size()) / static_cast<double>(rendered[0]->sample_rate);
            } else {
                const int32_t sr = rendered[0]->sample_rate;
                int64_t min_s = rendered[0]->start_sample;
                int64_t max_e = min_s;
                for (const auto& p : rendered) {
                    min_s = std::min(min_s, p->start_sample);
                    max_e = std::max(max_e, p->start_sample + static_cast<int64_t>(p->mono_pcm.size()));
                }
                std::vector<float> stitched(static_cast<size_t>(std::max<int64_t>(0, max_e - min_s)), 0.0f);
                for (const auto& p : rendered) {
                    const size_t off = static_cast<size_t>(p->start_sample - min_s);
                    for (size_t k = 0; k < p->mono_pcm.size() && off + k < stitched.size(); ++k) {
                        stitched[off + k] = std::clamp(stitched[off + k] + p->mono_pcm[k], -1.0f, 1.0f);
                    }
                }
                wav_saved = dsp::write_wav_pcm16(wav_out, stitched.data(), stitched.size(), static_cast<uint32_t>(sr));
                audio_sec = static_cast<double>(stitched.size()) / static_cast<double>(sr);
            }
        } else {
            audio_sec = static_cast<double>(stats.num_samples) / static_cast<double>(rendered[0]->sample_rate);
        }
        std::ostringstream ss;
        ss << "{\"ok\":true,\"phrases\":" << rendered.size()
           << ",\"preempted\":" << (preempted ? "true" : "false")
           << ",\"rendered_phrases\":" << timeline_.phrase_count()
           << ",\"audio_sec\":" << audio_sec
           << ",\"samples\":" << stats.num_samples
           << ",\"frames\":" << stats.num_frames
           << ",\"phonemes\":" << stats.num_phonemes
           << ",\"used_ane_acoustic\":" << (stats.used_ane_acoustic ? "true" : "false")
           << ",\"frontend_ms\":" << stats.frontend_ms
           << ",\"acoustic_ms\":" << stats.acoustic_ms
           << ",\"nsf_ms\":" << stats.nsf_ms
           << ",\"ane_vocoder_ms\":" << stats.ane_vocoder_ms
           << ",\"total_ms\":" << stats.total_ms
           << ",\"loudness\":{\"standard\":\"" << dsp::loudness_spec(synth_params_.loudness_standard).name
           << "\",\"integrated_lufs\":" << stats.audio_quality.integrated_lufs
           << ",\"true_peak_dbtp\":" << stats.audio_quality.true_peak_dbtp
           << ",\"lra_lu\":" << stats.audio_quality.lra_lu
           << ",\"dc_offset\":" << stats.audio_quality.dc_offset
           << ",\"compliant\":" << (stats.audio_quality.compliant ? "true" : "false") << "}"
           << ",\"wav_saved\":" << (wav_saved ? "true" : "false") << "}";
        return ss.str();
    }

    return "{\"ok\":false,\"error\":\"unknown endpoint\"}";
}

AgentHttpServer::AgentHttpServer(std::shared_ptr<VocalSession> session, uint16_t port)
    : session_(std::move(session)), port_(port) {}

AgentHttpServer::~AgentHttpServer() {
    stop();
}

bool AgentHttpServer::start() {
    if (running_.load(std::memory_order_acquire)) return true;

    constexpr uint16_t kMaxProbeOffsets = 10; // probe port_ .. port_ + 9
    int bound_fd = -1;
    uint16_t chosen_port = 0;

    for (uint16_t offset = 0; offset < kMaxProbeOffsets; ++offset) {
        const uint32_t cand_u32 = static_cast<uint32_t>(port_) + offset;
        if (cand_u32 > 65535u) break;
        const uint16_t cand = static_cast<uint16_t>(cand_u32);

        int fd = ::socket(AF_INET, SOCK_STREAM, 0);
        if (fd < 0) continue;

        int opt = 1;
        ::setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &opt, sizeof(opt));

        sockaddr_in addr{};
        addr.sin_family = AF_INET;
        addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
        addr.sin_port = htons(cand);

        if (::bind(fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) == 0 &&
            ::listen(fd, 16) == 0) {
            bound_fd = fd;
            chosen_port = cand;
            break;
        }
        ::close(fd);
    }

    if (bound_fd < 0) {
        return false;
    }

    listen_fd_ = bound_fd;
    bound_port_.store(chosen_port, std::memory_order_release);
    running_.store(true, std::memory_order_release);

    std::string proj_name;
    if (session_) {
        std::lock_guard<std::mutex> lk(session_->mutex());
        proj_name = session_->project_locked().name;
    }
    update_instances_registry(chosen_port, true, proj_name);

    worker_ = std::thread(&AgentHttpServer::serve_loop, this);
    return true;
}

void AgentHttpServer::stop() {
    if (!running_.exchange(false, std::memory_order_acq_rel)) return;
    const uint16_t old_port = bound_port_.exchange(0, std::memory_order_acq_rel);
    if (listen_fd_ >= 0) {
        ::shutdown(listen_fd_, SHUT_RDWR);
        ::close(listen_fd_);
        listen_fd_ = -1;
    }
    if (worker_.joinable()) {
        worker_.join();
    }
    if (old_port != 0) {
        update_instances_registry(old_port, false, "");
    }
}

void AgentHttpServer::serve_loop() {
    while (running_.load(std::memory_order_acquire)) {
        sockaddr_in cli{};
        socklen_t clen = sizeof(cli);
        int fd = ::accept(listen_fd_, reinterpret_cast<sockaddr*>(&cli), &clen);
        if (fd < 0) continue;

        std::string req;
        char buf[4096];
        ssize_t n = 0;
        size_t content_len = 0;
        size_t hdr_end = std::string::npos;

        while ((n = ::recv(fd, buf, sizeof(buf), 0)) > 0) {
            req.append(buf, static_cast<size_t>(n));
            if (hdr_end == std::string::npos) {
                hdr_end = req.find("\r\n\r\n");
                if (hdr_end != std::string::npos) {
                    auto cl = req.find("Content-Length:");
                    if (cl == std::string::npos) cl = req.find("content-length:");
                    if (cl != std::string::npos && cl < hdr_end) {
                        content_len = static_cast<size_t>(std::atoi(req.c_str() + cl + 15));
                    }
                }
            }
            if (hdr_end != std::string::npos && req.size() >= hdr_end + 4 + content_len) {
                break;
            }
        }

        std::string method = "GET", path = "/", body;
        if (hdr_end != std::string::npos) {
            std::istringstream first(req.substr(0, req.find("\r\n")));
            first >> method >> path;
            body = req.substr(hdr_end + 4, content_len);
        }

        std::string resp_json = session_
            ? session_->handle_http_request(method, path, body)
            : "{\"ok\":false,\"error\":\"no session\"}";

        std::ostringstream http;
        http << "HTTP/1.1 200 OK\r\n"
             << "Content-Type: application/json\r\n"
             << "Content-Length: " << resp_json.size() << "\r\n"
             << "Connection: close\r\n\r\n"
             << resp_json;
        const std::string wire = http.str();
        ::send(fd, wire.data(), wire.size(), 0);
        ::close(fd);
    }
}

std::shared_ptr<VocalSession> global_session() {
    static std::shared_ptr<VocalSession> g = std::make_shared<VocalSession>();
    return g;
}

} // namespace kuseu::agent
