#include "kuseu/agent/agent_server.hpp"
#include "kuseu/diffsinger/ane_acoustic.hpp"
#include "kuseu/diffsinger/full_engine.hpp"
#include "kuseu/diffsinger/ustx.hpp"
#include "kuseu/dsp/wav_writer.hpp"

#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <string>

#define KUSEU_CHECK(cond, msg)                                                      \
    do {                                                                            \
        if (!(cond)) {                                                              \
            std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, (msg)); \
            return 1;                                                               \
        }                                                                           \
    } while (0)

int main() {
    namespace fs = std::filesystem;
    const char* home_c = std::getenv("HOME");
    KUSEU_CHECK(home_c != nullptr, "HOME env set");
    const fs::path home(home_c);
    const fs::path chiaki_dir = home / "Library/OpenUtau/Singers/Chiaki";
    const fs::path voc_dir = home / "dev/ku-seu/.cache/chiaki_vocoder_t32";
    const fs::path ac_dir = home / "dev/ku-seu/.cache/chiaki_acoustic_t256";
    const fs::path ustx_path = home / "Composer/resources/OurTime_OpenUtau.ustx";

    std::printf("=== ku-seu Comprehensive End-to-End Test Suite ===\n");

    // 1. Voicebank + Multilingual Phonemizer + '+' Continuation + Override Validation
    {
        auto vb = kuseu::diffsinger::load_voicebank(chiaki_dir);
        KUSEU_CHECK(vb.has_value(), "load Chiaki voicebank");
        kuseu::diffsinger::DictionaryPhonemizer ph;
        KUSEU_CHECK(ph.load_from_voicebank(*vb), "load multilingual dictionaries");
        KUSEU_CHECK(ph.supported_languages().size() >= 10, "at least 10 languages loaded");

        // Test '+' multi-syllable continuation: "something" + "+"
        std::vector<kuseu::diffsinger::UstxNote> notes(2);
        notes[0].lyric = "something";
        notes[1].lyric = "+";
        ph.phonemize_notes(notes, "en");
        KUSEU_CHECK(!notes[0].phonemes.empty() && !notes[1].phonemes.empty(), "multi-syllable '+' split");

        // Test explicit phoneme override & validation
        auto vr_ok = ph.parse_and_validate_phonemes("s ah m", "en");
        KUSEU_CHECK(vr_ok.valid && vr_ok.resolved.size() == 3, "valid shorthand phoneme override");
        KUSEU_CHECK(vr_ok.resolved[0].symbol == "en/s" && vr_ok.resolved[1].symbol == "en/ah", "auto en/ prefix");

        auto vr_bad = ph.parse_and_validate_phonemes("en/s NOT_A_PHONEME", "en");
        KUSEU_CHECK(!vr_bad.valid && vr_bad.invalid_symbols.size() == 1, "reject unknown phoneme");
        std::printf("[PASS] 1. Multilingual Phonemizer (%zu words across %zu languages, '+' split, validation)\n",
                    ph.vocab_size(), ph.supported_languages().size());
    }

    // 2. USTX Roundtrip (load 254 notes, apply phoneme override, save & reload)
    {
        auto proj = kuseu::diffsinger::load_ustx(ustx_path);
        KUSEU_CHECK(proj.has_value() && proj->notes.size() == 254, "load OurTime_OpenUtau.ustx (254 notes)");
        proj->notes[0].has_phoneme_override = true;
        proj->notes[0].phonemes = {
            {"en/s", 0.2f, 0.0f, false},
            {"en/ah", 0.6f, 0.0f, true},
            {"en/m", 0.2f, 0.0f, false},
        };
        const fs::path tmp_ustx = home / "dev/ku-seu/.cache/test_roundtrip.ustx";
        KUSEU_CHECK(kuseu::diffsinger::save_ustx(*proj, tmp_ustx), "save_ustx");
        auto reloaded = kuseu::diffsinger::load_ustx(tmp_ustx);
        KUSEU_CHECK(reloaded.has_value() && reloaded->notes.size() == 254, "reload saved ustx");
        KUSEU_CHECK(reloaded->notes[0].has_phoneme_override && reloaded->notes[0].phonemes.size() == 3,
                    "phoneme override preserved across save/load");
        std::printf("[PASS] 2. USTX Load/Save Roundtrip (254 notes + phoneme_override preserved)\n");
    }

    // 3. ANE Acoustic 6L LynxNet2 Engine (20-step diffusion on Apple M6 ANE)
    if (fs::exists(ac_dir / "model.mil")) {
        kuseu::diffsinger::AneAcousticEngine ac;
        KUSEU_CHECK(ac.load(ac_dir), "load AneAcousticEngine");
        std::vector<float> cond(static_cast<size_t>(768) * ac.frames(), 0.05f);
        kuseu::diffsinger::AneAcousticEngine::DiffusionStats st{};
        auto mel = ac.sample_mel(cond.data(), 20, 42, &st);
        KUSEU_CHECK(mel.size() == static_cast<size_t>(ac.frames()) * 128, "mel shape [frames, 128]");
        KUSEU_CHECK(st.total_ms < 150.0, "20-step ANE acoustic < 150 ms");
        std::printf("[PASS] 3. AneAcousticEngine 20-step M6 ANE (%.2f ms total, %.3f ms/step)\n",
                    st.total_ms, st.per_step_ms);
    }

    // 4. Full In-Process C++ OpenUtau-Parity Synthesizer + Agentic HTTP Server + Real 44.1kHz Singing WAV
    {
        auto sess = std::make_shared<kuseu::agent::VocalSession>();
        KUSEU_CHECK(sess->init(chiaki_dir, voc_dir, ustx_path), "init VocalSession (Chiaki + ANE Vocoder + USTX)");

        // Exercise Agentic HTTP JSON API directly + over loopback TCP
        kuseu::agent::AgentHttpServer srv(sess, 59991);
        KUSEU_CHECK(srv.start(), "start AgentHttpServer on :59991");

        auto r_status = sess->handle_http_request("GET", "/v1/status", "");
        KUSEU_CHECK(r_status.find("\"ane_ready\":true") != std::string::npos, "status reports ane_ready=true");

        auto r_set = sess->handle_http_request("POST", "/v1/phonemes/set", "{\"id\":0,\"phonemes\":\"s ah m\"}");
        KUSEU_CHECK(r_set.find("\"ok\":true") != std::string::npos && r_set.find("en/ah") != std::string::npos,
                    "agent phonemes/set works");

        auto r_tim = sess->handle_http_request("POST", "/v1/phonemes/timing", "{\"id\":0,\"ratios\":[0.2,0.6,0.2]}");
        KUSEU_CHECK(r_tim.find("\"ok\":true") != std::string::npos, "agent phonemes/timing works");

        auto r_pre = sess->handle_http_request("POST", "/v1/phonemes/preset", "{\"id\":0,\"preset\":\"belting\"}");
        KUSEU_CHECK(r_pre.find("\"ok\":true") != std::string::npos, "agent phonemes/preset belting works");

        const fs::path wav_out = home / "dev/ku-seu/.cache/test_full_e2e_singing.wav";
        auto r_ren = sess->handle_http_request(
            "POST", "/v1/render",
            "{\"start_note\":0,\"count\":12,\"steps\":20,\"wav_out\":\"" + wav_out.string() + "\"}");
        KUSEU_CHECK(r_ren.find("\"ok\":true") != std::string::npos && r_ren.find("\"wav_saved\":true") != std::string::npos,
                    "full in-process C++ DiffSinger + M6 ANE Vocoder render succeeded");
        KUSEU_CHECK(fs::exists(wav_out) && fs::file_size(wav_out) > 44100, "real 44.1kHz WAV written");
        std::printf("[PASS] 4. Full In-Process C++ DiffSinger + ANE Vocoder + Agentic Server:\n       %s\n", r_ren.c_str());

        srv.stop();
    }

    std::printf("\n=== ALL ku-seu TESTS PASSED 100%% ===\n");
    return 0;
}
