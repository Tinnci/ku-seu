#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <sstream>
#include <string>
#include <vector>

namespace {

std::string json_esc(const std::string& s) {
    std::string out;
    for (char c : s) {
        if (c == '"') out += "\\\"";
        else if (c == '\\') out += "\\\\";
        else out.push_back(c);
    }
    return out;
}

int http_call(uint16_t port, const std::string& method, const std::string& path, const std::string& body) {
    int fd = ::socket(AF_INET, SOCK_STREAM, 0);
    if (fd < 0) {
        std::fprintf(stderr, "ERROR: socket failed\n");
        return 1;
    }
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(port);
    addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    if (::connect(fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) < 0) {
        std::fprintf(stderr, "ERROR: Cannot connect to ku-seu agent server at 127.0.0.1:%u\n", port);
        ::close(fd);
        return 2;
    }

    std::ostringstream req;
    req << method << " " << path << " HTTP/1.1\r\n"
        << "Host: 127.0.0.1\r\n"
        << "Content-Type: application/json\r\n"
        << "Content-Length: " << body.size() << "\r\n"
        << "Connection: close\r\n\r\n"
        << body;
    const std::string wire = req.str();
    ::send(fd, wire.data(), wire.size(), 0);

    std::string resp;
    char buf[4096];
    ssize_t n = 0;
    while ((n = ::recv(fd, buf, sizeof(buf), 0)) > 0) {
        resp.append(buf, static_cast<size_t>(n));
    }
    ::close(fd);

    auto sep = resp.find("\r\n\r\n");
    std::string payload = (sep != std::string::npos) ? resp.substr(sep + 4) : resp;
    std::printf("%s\n", payload.c_str());
    return 0;
}

void print_usage() {
    std::printf(
        "kuseu-cli — Agentic CLI for ku-seu VST3 (Phoneme Config & ANE Vocal Synthesis)\n\n"
        "Usage: kuseu-cli [--port 59990] <command> [args...]\n\n"
        "Commands:\n"
        "  status                                    Show voicebank, ANE readiness, and render stats\n"
        "  notes list [offset] [limit]               List notes with lyrics and phoneme slots\n"
        "  notes lyric <id> <text>                   Update note lyric and auto-phonemize\n"
        "  notes delivery <id> <sing|rap|spoken>     Switch note between singing, rap, or spoken prosody\n"
        "  choir render [preset] [count] [wav_out]   Render 4-8 voice ANE choir (unison_4|satb_4|broadway_6|cinematic_8)\n"
        "  phonemes validate <spec> [lang]           Validate phonemes against voicebank phonemes.json\n"
        "  phonemes set <id> <spec>                  Override note phonemes (e.g. \"s ah m\" or \"en/s en/ah en/m\")\n"
        "  phonemes timing <id> <r1,r2,...>          Set per-phoneme duration ratios (e.g. \"0.2,0.6,0.2\")\n"
        "  phonemes preset <id> <style>              Apply preset: belting|legato|staccato|breathy|whisper|growl|falsetto|operatic\n"
        "  voice-colors                              List available Voice Color embeddings\n"
        "  hifisampler load <oto_dir>                Load classic UTAU .oto sample voicebank into ANE HiFiSampler\n"
        "  vocal import <dry.wav>                    Transcribe dry vocal WAV -> editable UstxNotes (SRF-SVB)\n"
        "  vocal clone <ref_5s.wav> [name]           Extract 5s zero-shot timbre embedding (SPSinger)\n"
        "  ustx load <path.ustx>                     Load OpenUtau .ustx project into ku-seu\n"
        "  ustx save <path.ustx>                     Save current project with phoneme overrides to .ustx\n"
        "  midi export <path.mid>                    Export notes + lyrics as Standard MIDI (.mid) for DAW tracks\n"
        "  render [start_note] [count] [wav_out]     Synthesize via DiffSinger + Apple M6 ANE Vocoder\n"
        "  logs [limit] [level] [mod]                Inspect recent structured JSONL diagnostic logs\n"
        "  logs level <trace|debug|info|warn|error>  Change runtime log level without restarting DAW\n");
}

} // namespace

int main(int argc, char** argv) {
    uint16_t port = 59990;
    int argi = 1;
    if (argi + 1 < argc && std::strcmp(argv[argi], "--port") == 0) {
        port = static_cast<uint16_t>(std::atoi(argv[argi + 1]));
        argi += 2;
    }
    if (argi >= argc) {
        print_usage();
        return 1;
    }

    std::string cmd = argv[argi++];
    if (cmd == "--version-short") {
        std::printf("%s\n", KUSEU_VERSION_STRING);
        return 0;
    }
    if (cmd == "--version" || cmd == "-v" || cmd == "version") {
        std::printf("kuseu-cli %s (%s, %s)\n", KUSEU_VERSION_STRING, KUSEU_CHANNEL_STRING, KUSEU_GIT_SHA);
        return 0;
    }
    if (cmd == "status") {
        return http_call(port, "GET", "/v1/status", "");
    }
    if (cmd == "logs") {
        if (argi + 1 < argc && std::strcmp(argv[argi], "level") == 0) {
            return http_call(port, "POST", "/v1/logs/level",
                             "{\"level\":\"" + json_esc(argv[argi + 1]) + "\"}");
        }
        int lim = (argi < argc) ? std::atoi(argv[argi++]) : 50;
        std::string q = "/v1/logs?limit=" + std::to_string(lim);
        if (argi < argc) q += "&level=" + std::string(argv[argi++]);
        if (argi < argc) q += "&mod=" + std::string(argv[argi++]);
        return http_call(port, "GET", q, "");
    }
    if (cmd == "singers" && argi < argc) {
        std::string sub = argv[argi++];
        if (sub == "list") return http_call(port, "GET", "/v1/singers", "");
        if (sub == "load" && argi < argc) {
            return http_call(port, "POST", "/v1/singers/load",
                             "{\"path\":\"" + json_esc(argv[argi++]) + "\"}");
        }
    }
    if (cmd == "notes" && argi < argc) {
        std::string sub = argv[argi++];
        if (sub == "list") {
            int off = (argi < argc) ? std::atoi(argv[argi++]) : 0;
            int lim = (argi < argc) ? std::atoi(argv[argi++]) : 24;
            return http_call(port, "GET", "/v1/notes?offset=" + std::to_string(off) + "&limit=" + std::to_string(lim), "");
        }
        if (sub == "lyric" && argi + 1 < argc) {
            int id = std::atoi(argv[argi++]);
            std::string lyr = argv[argi++];
            return http_call(port, "POST", "/v1/notes/lyric",
                             "{\"id\":" + std::to_string(id) + ",\"lyric\":\"" + json_esc(lyr) + "\"}");
        }
        if (sub == "delivery" && argi + 1 < argc) {
            int id = std::atoi(argv[argi++]);
            std::string del = argv[argi++];
            return http_call(port, "POST", "/v1/notes/delivery",
                             "{\"id\":" + std::to_string(id) + ",\"delivery\":\"" + json_esc(del) + "\"}");
        }
    }
    if (cmd == "choir" && argi < argc) {
        std::string sub = argv[argi++];
        if (sub == "render") {
            std::string pre = (argi < argc) ? argv[argi++] : "unison_4";
            int cnt = (argi < argc) ? std::atoi(argv[argi++]) : 12;
            std::string wout = (argi < argc) ? argv[argi++] : "";
            std::string body = "{\"preset\":\"" + json_esc(pre) + "\",\"start_note\":0,\"count\":" + std::to_string(cnt);
            if (!wout.empty()) body += ",\"wav_out\":\"" + json_esc(wout) + "\"";
            body += "}";
            return http_call(port, "POST", "/v1/choir/render", body);
        }
    }
    if (cmd == "phonemes" && argi < argc) {
        std::string sub = argv[argi++];
        if (sub == "validate" && argi < argc) {
            std::string spec = argv[argi++];
            std::string lang = (argi < argc) ? argv[argi++] : "en";
            return http_call(port, "POST", "/v1/phonemes/validate",
                             "{\"phonemes\":\"" + json_esc(spec) + "\",\"lang\":\"" + json_esc(lang) + "\"}");
        }
        if (sub == "set" && argi + 1 < argc) {
            int id = std::atoi(argv[argi++]);
            std::string spec = argv[argi++];
            return http_call(port, "POST", "/v1/phonemes/set",
                             "{\"id\":" + std::to_string(id) + ",\"phonemes\":\"" + json_esc(spec) + "\"}");
        }
        if (sub == "timing" && argi + 1 < argc) {
            int id = std::atoi(argv[argi++]);
            std::string ratios = argv[argi++];
            return http_call(port, "POST", "/v1/phonemes/timing",
                             "{\"id\":" + std::to_string(id) + ",\"ratios\":[" + ratios + "]}");
        }
        if (sub == "preset" && argi + 1 < argc) {
            int id = std::atoi(argv[argi++]);
            std::string preset = argv[argi++];
            return http_call(port, "POST", "/v1/phonemes/preset",
                             "{\"id\":" + std::to_string(id) + ",\"preset\":\"" + json_esc(preset) + "\"}");
        }
    }
    if (cmd == "ustx" && argi + 1 < argc) {
        std::string sub = argv[argi++];
        std::string path = argv[argi++];
        if (sub == "load") return http_call(port, "POST", "/v1/ustx/load", "{\"path\":\"" + json_esc(path) + "\"}");
        if (sub == "save") return http_call(port, "POST", "/v1/ustx/save", "{\"path\":\"" + json_esc(path) + "\"}");
    }
    if (cmd == "midi" && argi + 1 < argc) {
        std::string sub = argv[argi++];
        if (sub == "export") {
            return http_call(port, "POST", "/v1/midi/export",
                             "{\"path\":\"" + json_esc(argv[argi++]) + "\"}");
        }
    }
    if (cmd == "voice-colors") {
        return http_call(port, "GET", "/v1/voice_colors", "");
    }
    if (cmd == "hifisampler" && argi + 1 < argc) {
        std::string sub = argv[argi++];
        if (sub == "load") {
            return http_call(port, "POST", "/v1/hifisampler/load",
                             "{\"path\":\"" + json_esc(argv[argi++]) + "\"}");
        }
    }
    if (cmd == "vocal" && argi + 1 < argc) {
        std::string sub = argv[argi++];
        if (sub == "import") {
            return http_call(port, "POST", "/v1/vocal/import",
                             "{\"path\":\"" + json_esc(argv[argi++]) + "\"}");
        }
        if (sub == "clone") {
            std::string wp = argv[argi++];
            std::string nm = (argi < argc) ? argv[argi++] : "cloned";
            return http_call(port, "POST", "/v1/vocal/clone",
                             "{\"path\":\"" + json_esc(wp) + "\",\"name\":\"" + json_esc(nm) + "\"}");
        }
    }
    if (cmd == "render") {
        int start = (argi < argc) ? std::atoi(argv[argi++]) : 0;
        int count = (argi < argc) ? std::atoi(argv[argi++]) : 16;
        std::string wav = (argi < argc) ? argv[argi++] : "";
        std::ostringstream b;
        b << "{\"start_note\":" << start << ",\"count\":" << count;
        if (!wav.empty()) b << ",\"wav_out\":\"" << json_esc(wav) << "\"";
        b << "}";
        return http_call(port, "POST", "/v1/render", b.str());
    }

    print_usage();
    return 1;
}
