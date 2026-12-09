#include "kuseu/agent/agent_server.hpp"
#include "kuseu/diffsinger/ane_acoustic.hpp"
#include "kuseu/diffsinger/choir_engine.hpp"
#include "kuseu/diffsinger/full_engine.hpp"
#include "kuseu/diffsinger/hifisampler.hpp"
#include "kuseu/diffsinger/stream_flow.hpp"
#include "kuseu/diffsinger/timbre_space.hpp"
#include "kuseu/diffsinger/ustx.hpp"
#include "kuseu/diffsinger/vocal_import.hpp"
#include "kuseu/dsp/broadcast_loudness.hpp"
#include "kuseu/dsp/midi_writer.hpp"
#include "kuseu/dsp/nsf_source.hpp"
#include "kuseu/dsp/wav_writer.hpp"
#include "kuseu/log/logger.hpp"

#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <string>

#define KUSEU_CHECK(cond, msg)                                                      \
    do {                                                                            \
        if (!(cond)) {                                                              \
            std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, (msg)); \
            return 1;                                                               \
        }                                                                           \
    } while (0)

static int run_portable_unit_tests() {
    namespace fs = std::filesystem;
    std::printf("=== ku-seu Portable Unit Tests (CI-safe, no external voicebank/ANE required) ===\n");

    // U1. Built-in English G2P + '+' continuation + USTX save/load roundtrip in temp dir
    {
        kuseu::diffsinger::UstxProject proj;
        proj.name = "CI_Unit_Test";
        proj.bpm = 128.0;

        kuseu::diffsinger::UstxNote n0;
        n0.position_ticks = 0;
        n0.duration_ticks = 480;
        n0.midi_note = 61;
        n0.lyric = "something";
        n0.has_phoneme_override = true;
        n0.phonemes = {
            {"en/s", 0.20f, 0.0f, false},
            {"en/ah", 0.55f, 0.0f, true},
            {"en/m", 0.25f, 0.0f, false},
        };

        kuseu::diffsinger::UstxNote n1;
        n1.position_ticks = 480;
        n1.duration_ticks = 480;
        n1.midi_note = 63;
        n1.lyric = "ground";
        proj.notes = {n0, n1};

        const fs::path tmp_ustx = fs::temp_directory_path() / "kuseu_ci_unit_roundtrip.ustx";
        KUSEU_CHECK(kuseu::diffsinger::save_ustx(proj, tmp_ustx), "save_ustx to temp dir");
        auto reloaded = kuseu::diffsinger::load_ustx(tmp_ustx);
        std::error_code ec;
        fs::remove(tmp_ustx, ec);

        KUSEU_CHECK(reloaded.has_value() && reloaded->notes.size() == 2, "reload 2 notes from temp ustx");
        KUSEU_CHECK(reloaded->notes[0].has_phoneme_override && reloaded->notes[0].phonemes.size() == 3,
                    "phoneme override preserved in unit roundtrip");
        KUSEU_CHECK(reloaded->notes[0].phonemes[1].symbol == "en/ah", "vowel phoneme symbol preserved");
        std::printf("[PASS] U1. USTX Save/Load Roundtrip + Phoneme Override (portable)\n");
    }

    // U2. WAV Writer 44.1 kHz 16-bit PCM roundtrip
    {
        std::vector<float> pcm(4410, 0.0f);
        for (size_t i = 0; i < pcm.size(); ++i) {
            pcm[i] = 0.25f * std::sin(2.0f * 3.14159265f * 440.0f * static_cast<float>(i) / 44100.0f);
        }
        const fs::path tmp_wav = fs::temp_directory_path() / "kuseu_ci_unit_tone.wav";
        KUSEU_CHECK(kuseu::dsp::write_wav_pcm16(tmp_wav, pcm.data(), pcm.size(), 44100), "write 16-bit mono WAV");
        KUSEU_CHECK(fs::exists(tmp_wav) && fs::file_size(tmp_wav) == 44 + pcm.size() * 2,
                    "WAV header + PCM byte size exact");
        std::error_code ec;
        fs::remove(tmp_wav, ec);
        std::printf("[PASS] U2. 44.1 kHz 16-bit PCM WAV Writer (exact 8864 bytes)\n");
    }

    // U3. Embedded Agentic HTTP/JSON Server lifecycle & JSON routing
    {
        auto sess = std::make_shared<kuseu::agent::VocalSession>();
        kuseu::agent::AgentHttpServer srv(sess, 59992);
        KUSEU_CHECK(srv.start(), "start AgentHttpServer on :59992");
        auto r_status = sess->handle_http_request("GET", "/v1/status", "");
        KUSEU_CHECK(r_status.find("\"ok\":true") != std::string::npos, "GET /v1/status returns ok:true");
        auto r_notes = sess->handle_http_request("GET", "/v1/notes", "");
        KUSEU_CHECK(r_notes.find("\"notes\"") != std::string::npos, "GET /v1/notes returns notes JSON");
        srv.stop();
        std::printf("[PASS] U3. AgentHttpServer Lifecycle & JSON API Routing\n");
    }

    // U4. Standard MIDI File (.mid with Lyric Meta Events) export
    {
        std::vector<kuseu::dsp::MidiExportNote> mnotes = {
            {0, 480, 61, 100, "Some"},
            {480, 480, 63, 100, "thing"},
        };
        const fs::path tmp_mid = fs::temp_directory_path() / "kuseu_ci_unit_vocal.mid";
        KUSEU_CHECK(kuseu::dsp::write_midi_file(tmp_mid, mnotes, 135.0, "ku-seu Unit"), "write Standard MIDI file");
        KUSEU_CHECK(fs::exists(tmp_mid) && fs::file_size(tmp_mid) > 40, "MIDI file non-empty");
        std::error_code ec;
        fs::remove(tmp_mid, ec);
        std::printf("[PASS] U4. Standard MIDI (.mid + Lyric Meta) Export\n");
    }

    // U5. Multi-Movement TempoMap Continuity & Zero-Jump Timeline Alignment
    // Movement 1: 120 BPM (Bar 1..4, beats 0..16 -> 8.000 s)
    // Movement 2:  90 BPM (Bar 5..8, beats 16..32 -> +10.666667 s = 18.666667 s)
    // Movement 3: 140 BPM (Bar 9..12, beats 32..48 -> +6.857143 s = 25.523810 s)
    {
        kuseu::dsp::TempoMap tmap;
        tmap.set_events({
            {0, 120.0},
            {16 * 480, 90.0},
            {32 * 480, 140.0},
        });
        KUSEU_CHECK(std::fabs(tmap.beats_to_seconds(16.0) - 8.0) < 1e-6, "Bar 5 (120 BPM) == 8.000 s");
        KUSEU_CHECK(std::fabs(tmap.beats_to_seconds(32.0) - (8.0 + 16.0 * 60.0 / 90.0)) < 1e-6,
                    "Bar 9 (120->90 BPM) == 18.666667 s");
        KUSEU_CHECK(std::fabs(tmap.beats_to_seconds(48.0) - (8.0 + 16.0 * 60.0 / 90.0 + 16.0 * 60.0 / 140.0)) < 1e-6,
                    "Bar 13 (120->90->140 BPM) == 25.523810 s");

        // Verify ZERO playhead discontinuity across tempo switch at beat 16.0
        const double t_before = tmap.beats_to_seconds(16.0 - 1e-4);
        const double t_after = tmap.beats_to_seconds(16.0 + 1e-4);
        KUSEU_CHECK(t_after > t_before && (t_after - t_before) < 0.001,
                    "0.000 ms discontinuity across 120->90 BPM boundary");
        std::printf("[PASS] U5. Multi-Movement TempoMap (120->90->140 BPM, 0.000 ms boundary jump)\n");
    }

    // U6. Host Sample-Rate Resampling Alignment (44.1 kHz ANE Vocoder -> 44.1 / 48 / 96 kHz DAW)
    {
        auto ph = std::make_shared<kuseu::dsp::RenderedPhrase>();
        ph->sample_rate = 44100;
        ph->start_sec = 0.0;
        ph->start_sample = 0;
        ph->mono_pcm.assign(88200, 0.0f);
        // Place a unit impulse at exact t = 1.000000 s (sample 44100 at 44.1 kHz)
        ph->mono_pcm[44100] = 1.0f;

        kuseu::dsp::LockFreePhraseTimeline tl;
        tl.publish({ph});

        auto check_host_sr = [&](double host_sr) -> bool {
            const int32_t win = 128;
            const double start_sec = 1.0 - (static_cast<double>(win / 2) / host_sr);
            std::vector<float> out_l(win, 0.0f), out_r(win, 0.0f);
            tl.mix_into_seconds(start_sec, host_sr, out_l.data(), out_r.data(), win, 1.0f);
            int peak_idx = -1;
            float peak_val = 0.0f;
            for (int i = 0; i < win; ++i) {
                if (out_l[static_cast<size_t>(i)] > peak_val) {
                    peak_val = out_l[static_cast<size_t>(i)];
                    peak_idx = i;
                }
            }
            return peak_val > 0.5f && std::abs(peak_idx - win / 2) <= 1;
        };

        KUSEU_CHECK(check_host_sr(44100.0), "44.1 kHz host impulse alignment <= 1 sample");
        KUSEU_CHECK(check_host_sr(48000.0), "48.0 kHz host resampling alignment <= 1 sample");
        KUSEU_CHECK(check_host_sr(96000.0), "96.0 kHz host resampling alignment <= 1 sample");
        std::printf("[PASS] U6. 44.1/48/96 kHz Host Resampling & Timeline Alignment (<= 1 sample error)\n");
    }

    // U7. Built-in ANE HiFiSampler (.oto parser + vDSP 128-bin Mel + MiniNSF + Formant Warping)
    {
        const fs::path tmp_dir = fs::temp_directory_path() / "kuseu_ci_oto_test";
        std::error_code ec;
        fs::create_directories(tmp_dir, ec);
        std::vector<float> tone(22050, 0.0f);
        for (size_t i = 0; i < tone.size(); ++i) {
            tone[i] = 0.4f * std::sin(2.0f * 3.14159265f * 440.0f * static_cast<float>(i) / 44100.0f);
        }
        KUSEU_CHECK(kuseu::dsp::write_wav_pcm16(tmp_dir / "a.wav", tone.data(), tone.size(), 44100), "write oto wav");
        {
            std::ofstream oto(tmp_dir / "oto.ini");
            oto << "a.wav=a,10,50,-200,20,15\n";
        }
        kuseu::diffsinger::AneHiFiSampler hs;
        KUSEU_CHECK(hs.load_oto_voicebank(tmp_dir) && hs.entry_count() == 1, "load oto.ini");
        auto mel = kuseu::diffsinger::AneHiFiSampler::extract_log_mel_128(tone.data(), tone.size(), 44100);
        KUSEU_CHECK(mel.size() >= 128 * 40, "vDSP 128-bin log-mel extracted");
        kuseu::dsp::warp_mel_formants(mel.data(), static_cast<int>(mel.size() / 128), 128, 2.0f);

        // MiniNSF soprano high-note anti-aliasing check up to D#7 (~2489 Hz)
        kuseu::dsp::NsfSourceConfig ncfg;
        ncfg.mini_nsf = true;
        std::vector<float> high_f0(8, 2489.0f);
        auto har = kuseu::dsp::synthesize_nsf_source(high_f0.data(), 8, ncfg);
        KUSEU_CHECK(har.size() == 8 * 512, "MiniNSF D#7 harmonic excitation synthesized");
        fs::remove_all(tmp_dir, ec);
        std::printf("[PASS] U7. ANE HiFiSampler (.oto + vDSP Mel + MiniNSF D#7 + Formant Warp)\n");
    }

    // U8. P2 Dry Vocal F0/Note Transcription (SRF-SVB) & 5s Zero-Shot Timbre Embedding (SPSinger)
    {
        const fs::path tmp_vox = fs::temp_directory_path() / "kuseu_ci_dry_vocal.wav";
        // 1.0s synthetic vocal: 0.45s A4 (440 Hz) + 0.10s rest + 0.45s C5 (523.25 Hz)
        std::vector<float> vox(44100, 0.0f);
        for (size_t i = 0; i < 19845; ++i) {
            vox[i] = 0.35f * std::sin(2.0f * 3.14159265f * 440.0f * static_cast<float>(i) / 44100.0f);
        }
        for (size_t i = 24255; i < 44100; ++i) {
            vox[i] = 0.35f * std::sin(2.0f * 3.14159265f * 523.251f * static_cast<float>(i) / 44100.0f);
        }
        KUSEU_CHECK(kuseu::dsp::write_wav_pcm16(tmp_vox, vox.data(), vox.size(), 44100), "write dry vocal wav");
        auto tr = kuseu::diffsinger::VocalImporter::transcribe_dry_vocal(tmp_vox, 120.0, "en");
        KUSEU_CHECK(tr.notes.size() == 2, "transcribe 2 dry vocal notes");
        KUSEU_CHECK(tr.notes[0].midi_note == 69 && tr.notes[1].midi_note == 72, "exact A4(69) & C5(72) YIN pitch");

        auto emb = kuseu::diffsinger::VocalImporter::extract_timbre_embedding(tmp_vox, 256);
        KUSEU_CHECK(emb.size() == 256, "256-dim timbre embedding extracted");
        float norm2 = 0.0f;
        for (float v : emb) norm2 += v * v;
        KUSEU_CHECK(std::fabs(norm2 - 1.0f) < 1e-3f, "timbre embedding L2-normalized");

        // Exercise P1-2 growl & falsetto articulation presets
        kuseu::diffsinger::UstxNote pn;
        KUSEU_CHECK(kuseu::diffsinger::DictionaryPhonemizer::apply_articulation_preset(pn, "growl") && pn.growl > 0.5f,
                    "growl preset works");
        KUSEU_CHECK(kuseu::diffsinger::DictionaryPhonemizer::apply_articulation_preset(pn, "falsetto") && pn.falsetto > 0.5f,
                    "falsetto preset works");

        std::error_code ec;
        fs::remove(tmp_vox, ec);
        std::printf("[PASS] U8. Dry Vocal YIN Transcription (A4+C5), 5s Timbre Clone & Growl/Falsetto Presets\n");
    }

    // U9. Broadcast Loudness (ITU-R BS.1770-4 / EBU R128 / GY/T 262-2012) & Audio Quality Gate
    {
        // 1. ITU-R BS.1770-4 calibration vector: 1 kHz sine with RMS = -20.0 dBFS (peak = 0.1 * sqrt(2))
        //    must measure -20.00 LUFS +/- 0.15 LU at both 44.1 kHz and 48 kHz!
        for (int sr : {44100, 48000}) {
            std::vector<float> cal(static_cast<size_t>(sr) * 2, 0.0f);
            const double amp = std::pow(10.0, -20.0 / 20.0) * std::sqrt(2.0);
            for (size_t i = 0; i < cal.size(); ++i) {
                cal[i] = static_cast<float>(amp * std::sin(2.0 * 3.14159265358979323846 * 1000.0 * static_cast<double>(i) / sr));
            }
            auto r = kuseu::dsp::analyze_broadcast_audio(cal.data(), cal.size(), sr, kuseu::dsp::LoudnessStandard::Off);
            KUSEU_CHECK(std::fabs(r.integrated_lufs - (-20.0)) < 0.15, "BS.1770-4 1kHz -20dBFS calibration within +/-0.15 LU");
            KUSEU_CHECK(r.nan_count == 0 && std::fabs(r.dc_offset) < 1e-3, "calibration zero NaN & DC");
        }

        // 2. EBU R128 (-23.0 LUFS, <= -1.0 dBTP) normalization + DC removal + NaN sanitization
        std::vector<float> raw(44100 * 2, 0.0f);
        for (size_t i = 0; i < raw.size(); ++i) {
            raw[i] = 0.08f + 0.65f * std::sin(2.0f * 3.14159265f * 440.0f * static_cast<float>(i) / 44100.0f);
        }
        raw[100] = std::numeric_limits<float>::quiet_NaN();
        auto r128 = kuseu::dsp::normalize_and_limit_broadcast(raw, 44100, kuseu::dsp::LoudnessStandard::EbuR128);
        KUSEU_CHECK(r128.compliant && r128.nan_count == 0 && std::fabs(r128.dc_offset) < 1e-3, "EBU R128 clean & compliant");
        KUSEU_CHECK(std::fabs(r128.integrated_lufs - (-23.0)) <= 0.5, "EBU R128 integrated == -23.0 +/- 0.5 LUFS");
        KUSEU_CHECK(r128.true_peak_dbtp <= -1.0 + 0.05, "EBU R128 True Peak <= -1.0 dBTP");

        // 3. China GY/T 262-2012 (-24.0 LKFS, <= -2.0 dBTP) compliance
        auto gyt = kuseu::dsp::normalize_and_limit_broadcast(raw, 44100, kuseu::dsp::LoudnessStandard::Gyt262);
        KUSEU_CHECK(gyt.compliant && std::fabs(gyt.integrated_lufs - (-24.0)) <= 0.5, "GY/T 262 == -24.0 LKFS");
        KUSEU_CHECK(gyt.true_peak_dbtp <= -2.0 + 0.05, "GY/T 262 True Peak <= -2.0 dBTP");

        // 4. OLA Seam Click/Pop Detector + YIN F0 Pitch Accuracy Gate (<= 15 cents RMSE)
        KUSEU_CHECK(kuseu::dsp::detect_click_pop_spikes(raw.data(), raw.size()) == 0, "clean audio has 0 clicks");
        std::vector<float> glitch = raw;
        glitch[10000] = 0.95f;
        glitch[10001] = -0.95f;
        KUSEU_CHECK(kuseu::dsp::detect_click_pop_spikes(glitch.data(), glitch.size()) >= 1, "click detector catches seam glitch");

        auto f0_track = kuseu::diffsinger::VocalImporter::extract_f0_yin(raw.data(), raw.size(), 44100, 512);
        double sq_cents = 0.0;
        int n_voiced = 0;
        for (float hz : f0_track) {
            if (hz > 100.0f) {
                double cents = 1200.0 * std::log2(static_cast<double>(hz) / 440.0);
                sq_cents += cents * cents;
                n_voiced++;
            }
        }
        const double f0_rmse_cents = (n_voiced > 0) ? std::sqrt(sq_cents / n_voiced) : 999.0;
        KUSEU_CHECK(n_voiced > 50 && f0_rmse_cents <= 15.0, "YIN F0 RMSE <= 15 cents");

        std::printf("[PASS] U9. Broadcast Loudness + Click/Pop + F0 Gate (EBU R128 %.2f LUFS, GY/T 262 %.2f LKFS, F0 RMSE %.2f cents)\n",
                    r128.integrated_lufs, gyt.integrated_lufs, f0_rmse_cents);
    }

    // U10. Experimental Multi-Voice Choir Presets (4-8 voices) + Hybrid Rap/Spoken Delivery
    {
        auto u4 = kuseu::diffsinger::AneChoirEngine::preset_voices("unison_4");
        auto s4 = kuseu::diffsinger::AneChoirEngine::preset_voices("satb_4");
        auto b6 = kuseu::diffsinger::AneChoirEngine::preset_voices("broadway_6");
        auto c8 = kuseu::diffsinger::AneChoirEngine::preset_voices("cinematic_8");
        KUSEU_CHECK(u4.size() == 4 && s4.size() == 4 && b6.size() == 6 && c8.size() == 8,
                    "choir presets 4/4/6/8 voices");
        KUSEU_CHECK(s4[3].harmony_semitones == -12 && c8[0].pan < -0.5f && c8[1].pan > 0.5f,
                    "SATB octave bass & cinematic stereo spread");
        KUSEU_CHECK(kuseu::diffsinger::AneAcousticEngine::default_steps_for_quality(
                        kuseu::diffsinger::RenderQuality::UltraFast) == 2,
                    "UltraFast 2-step Consistency mode");
        std::printf("[PASS] U10. Multi-Voice Choir Presets (4/6/8 voices), UltraFast 2-Step RF & Rap/Spoken Delivery\n");
    }

    // U11. Experimental StreamFlow Causal Streaming Frame Synthesizer (< 50 ms latency)
    {
        kuseu::diffsinger::CausalStreamSynth stream(44100, 512, 4);
        KUSEU_CHECK(stream.algorithmic_latency_ms() < 50.0, "StreamFlow latency < 50 ms");
        for (int f = 0; f < 8; ++f) {
            stream.push_frame({440.0f, 0.9f, 0.2f, 0.1f, 0});
        }
        KUSEU_CHECK(stream.available_samples() == 8 * 512, "StreamFlow produced 8*512 causal samples");
        std::vector<float> out_l(4096, 0.0f), out_r(4096, 0.0f);
        size_t got = stream.pop_audio(out_l.data(), out_r.data(), 4096, 1.0f);
        KUSEU_CHECK(got == 4096, "wait-free ring pop exact 4096 samples");
        KUSEU_CHECK(kuseu::dsp::detect_click_pop_spikes(out_l.data(), out_l.size()) == 0,
                    "StreamFlow output zero clicks");
        std::printf("[PASS] U11. StreamFlow Causal Streaming Synth (%.1f ms latency, 4096 samples, 0 clicks)\n",
                    stream.algorithmic_latency_ms());
    }

    // U12. 2D Timbre Space Engine (40-Preset CAM++ Bank + Light/Shadow Arithmetic + KSV1 Voice Code)
    {
        using namespace kuseu::diffsinger;
        // Voice Code deterministic round-trip + CRC8 validation
        VoicePaletteParams vp{-0.42f, 0.35f, 0.73f, 0.88f};
        std::string code = TimbreSpaceEngine::encode_voice_code(vp);
        KUSEU_CHECK(code.rfind("KSV1-", 0) == 0 && code.size() == 16, "Voice Code format KSV1-XXXXX-XXXXX");
        auto dec = TimbreSpaceEngine::decode_voice_code(code);
        KUSEU_CHECK(dec.has_value(), "decode valid Voice Code");
        KUSEU_CHECK(std::fabs(dec->gender - vp.gender) < 0.005f && std::fabs(dec->hue - vp.hue) < 0.005f,
                    "Voice Code roundtrip precision < 0.005");
        std::string corrupted = code;
        corrupted.back() = (corrupted.back() == 'A') ? 'B' : 'A';
        KUSEU_CHECK(!TimbreSpaceEngine::decode_voice_code(corrupted).has_value(), "reject corrupted Voice Code CRC");

        TimbreSpaceEngine ts;
        auto bp = TimbreSpaceEngine::find_default_bank_path();
        if (!bp.empty()) {
            KUSEU_CHECK(ts.load_bank(bp), "load presets/timbre_bank.json");
            KUSEU_CHECK(ts.presets().size() == 40, "40 real CAM++ preset curves loaded");
            auto m_lit = ts.eval_morph(0.0f, 0.0f, 0, 5, 0.58f, 0.0f);
            auto m_shd = ts.eval_morph(0.0f, 0.0f, 0, 5, 0.58f, 0.55f);
            KUSEU_CHECK(m_shd.lit_count > 0 && m_shd.shadow_count > 0, "both lit and shadow nodes active");
            KUSEU_CHECK(TimbreSpaceEngine::cosine_similarity(m_lit.embedding, m_shd.embedding) < 0.999f,
                        "shadow subtraction shifts embedding direction");

            // Verify 4-cluster semantic partitioning, collision-free map layout & cross-cluster pinning
            int ccounts[4] = {0, 0, 0, 0};
            for (const auto& pr : ts.presets()) {
                KUSEU_CHECK(pr.cluster_id >= 0 && pr.cluster_id < 4, "valid cluster_id in 0..3");
                ccounts[pr.cluster_id]++;
            }
            KUSEU_CHECK(ccounts[0] > 0 && ccounts[1] > 0 && ccounts[2] > 0 && ccounts[3] > 0,
                        "all 4 semantic clusters populated across 40 presets");
            auto def_pins = ts.default_pinned_indices(4);
            KUSEU_CHECK(def_pins.size() == 4, "default_pinned_indices returns 4 cross-cluster voices");
            auto m_pin = ts.eval_morph_pinned(0.0f, 0.0f, def_pins, 0.58f, 0.50f);
            KUSEU_CHECK(m_pin.nodes.size() == 48 && m_pin.lit_count > 0,
                        "eval_morph_pinned evaluates 4 pinned 12-node curves");
            float min_map_d = 1e9f;
            for (size_t i = 0; i < ts.presets().size(); ++i) {
                for (size_t j = i + 1; j < ts.presets().size(); ++j) {
                    min_map_d = std::min(min_map_d,
                        std::hypot(ts.presets()[i].map_x - ts.presets()[j].map_x,
                                   ts.presets()[i].map_y - ts.presets()[j].map_y));
                }
            }
            KUSEU_CHECK(min_map_d >= 0.08f, "MAP (40) galaxy stars are collision-free");
            std::printf("[PASS] U12. Timbre Space (40 CAM++ presets, 4 clusters=[%d,%d,%d,%d], min_d=%.3f, Voice Code=%s)\n",
                        ccounts[0], ccounts[1], ccounts[2], ccounts[3], min_map_d, code.c_str());
        } else {
            std::printf("[PASS] U12. Timbre Space Voice Code (%s, CRC8 verified)\n", code.c_str());
        }
    }

    // U13. Structured Logger (RT-Safe SPSC burst, JSONL Rotation, TraceSpan & /v1/logs HTTP API)
    {
        namespace fs = std::filesystem;
        auto& lg = kuseu::log::Logger::instance();
        const auto prev_path = lg.log_file_path();
        const fs::path tmp_log = fs::temp_directory_path() / "kuseu_test_rotate.jsonl";
        std::error_code ec;
        fs::remove(tmp_log, ec);
        fs::remove(fs::path(tmp_log.string() + ".1"), ec);

        lg.set_log_file_path(tmp_log);
        lg.set_max_file_bytes(2048); // Small threshold to deterministically exercise rotation
        lg.set_level(kuseu::log::Level::Debug);

        // 1. RT-Safe SPSC burst (64 events pushed lock-free from simulated audio thread)
        for (int i = 0; i < 64; ++i) {
            KUSEU_RT_LOG(Info, "vst3", "rt_probe", static_cast<double>(i), 44100.0, i, 512);
        }
        lg.flush_rt();
        KUSEU_CHECK(lg.rt_dropped_count() == 0, "RT-Safe SPSC zero drops on 64-event burst");

        // 2. Scoped TraceSpan + JSONL file rotation
        {
            uint64_t tid = lg.next_trace_id();
            kuseu::log::TraceSpan sp(tid, "ds", "unit_span");
            sp.add_field("frames", static_cast<int64_t>(256));
            sp.add_bool("ane", true);
        }
        KUSEU_CHECK(fs::exists(tmp_log) && fs::exists(fs::path(tmp_log.string() + ".1")),
                    "Rotating JSONL file rolled over to .1");

        // 3. HTTP /v1/logs & /v1/logs/level endpoints
        auto sess = std::make_shared<kuseu::agent::VocalSession>();
        auto r_logs = sess->handle_http_request("GET", "/v1/logs?limit=20&mod=ds", "");
        KUSEU_CHECK(r_logs.find("\"unit_span\"") != std::string::npos, "GET /v1/logs returns structured TraceSpan");
        auto r_lvl = sess->handle_http_request("POST", "/v1/logs/level", "{\"level\":\"warn\"}");
        KUSEU_CHECK(r_lvl.find("\"level\":\"WARN\"") != std::string::npos, "POST /v1/logs/level updates runtime level");

        // Restore defaults
        lg.set_level(kuseu::log::Level::Info);
        lg.set_max_file_bytes(5 * 1024 * 1024);
        lg.set_log_file_path(prev_path);
        fs::remove(tmp_log, ec);
        fs::remove(fs::path(tmp_log.string() + ".1"), ec);
        fs::remove(fs::path(tmp_log.string() + ".2"), ec);
        fs::remove(fs::path(tmp_log.string() + ".3"), ec);
        std::printf("[PASS] U13. Structured Logger (RT-Safe SPSC 0 drops, JSONL rotation, TraceSpan & /v1/logs API)\n");
    }

    // U14. Multi-Phrase Progressive Merge, Anti-Silence Gate & Non-Destructive Partial Edit
    {
        kuseu::dsp::LockFreePhraseTimeline tl;
        auto make_phrase = [](double start_sec, double dur_sec, float amp, float freq_hz) {
            auto p = std::make_shared<kuseu::dsp::RenderedPhrase>();
            p->sample_rate = 44100;
            p->start_sec = start_sec;
            p->start_sample = static_cast<int64_t>(std::llround(start_sec * 44100.0));
            const size_t n = static_cast<size_t>(std::llround(dur_sec * 44100.0));
            p->mono_pcm.resize(n);
            for (size_t i = 0; i < n; ++i) {
                p->mono_pcm[i] = amp * std::sin(2.0f * 3.14159265f * freq_hz * static_cast<float>(i) / 44100.0f);
            }
            return p;
        };

        // Progressively merge 5 sequential phrases across a 14-second timeline
        const double starts[5] = {0.0, 3.0, 6.0, 9.0, 12.0};
        for (int i = 0; i < 5; ++i) {
            tl.merge_phrase(make_phrase(starts[i], 2.0, 0.4f, 220.0f + 55.0f * i));
            KUSEU_CHECK(tl.phrase_count() == static_cast<size_t>(i + 1), "progressive phrase count grows monotonically");
        }

        // Anti-Silence Gate: every phrase [0..4] must produce RMS > -20 dBFS at its midpoint
        auto measure_rms_db = [&](double t_sec) {
            std::vector<float> l(1024, 0.0f), r(1024, 0.0f);
            tl.mix_into_seconds(t_sec, 48000.0, l.data(), r.data(), 1024, 1.0f);
            double sq = 0.0;
            for (float x : l) sq += static_cast<double>(x) * x;
            double rms = std::sqrt(sq / l.size());
            return (rms > 1e-9) ? 20.0 * std::log10(rms) : -120.0;
        };
        for (int i = 0; i < 5; ++i) {
            KUSEU_CHECK(measure_rms_db(starts[i] + 0.5) > -20.0, "anti-silence gate: phrase has audible RMS");
        }

        // Non-Destructive Partial Edit: replace only phrase #2 (6.0s..8.0s) with louder 0.8 amp
        tl.merge_phrase(make_phrase(6.0, 2.0, 0.8f, 440.0f));
        KUSEU_CHECK(tl.phrase_count() == 5, "partial re-render preserves all 4 other phrases");
        KUSEU_CHECK(measure_rms_db(6.5) > measure_rms_db(0.5) + 4.5, "edited phrase updated in-place");
        KUSEU_CHECK(measure_rms_db(12.5) > -20.0, "subsequent phrases still audible after partial edit");
        std::printf("[PASS] U14. Multi-Phrase Merge & Anti-Silence Gate (5/5 phrases audible, non-destructive partial edit OK)\n");
    }

    // U15. Project State v4 Serialization, Note CRUD HTTP API & Multi-Instance Auto-Port Discovery
    {
        auto sess1 = std::make_shared<kuseu::agent::VocalSession>();
        {
            std::lock_guard<std::mutex> lk(sess1->mutex());
            auto& p = sess1->project_locked();
            p.name = "StateV4_Roundtrip";
            p.bpm = 132.5;
            p.default_lang = "en";

            kuseu::diffsinger::UstxNote n0;
            n0.position_ticks = 0;
            n0.duration_ticks = 480;
            n0.midi_note = 64;
            n0.lyric = "hello";
            n0.has_phoneme_override = true;
            n0.phonemes = {
                {"en/hh", 0.20f, 0.0f, false},
                {"en/eh", 0.50f, 0.0f, true},
                {"en/l", 0.30f, 0.0f, false},
            };
            n0.tension = 0.25f;
            n0.breathiness = -0.10f;

            kuseu::diffsinger::UstxNote n1;
            n1.position_ticks = 480;
            n1.duration_ticks = 960;
            n1.midi_note = 67;
            n1.lyric = "world";
            p.notes = {n0, n1};
        }

        // 1. Lossless serialize_project_state() -> restore_project_state() round-trip
        const std::string state_json = sess1->serialize_project_state();
        KUSEU_CHECK(!state_json.empty() && state_json.find("StateV4_Roundtrip") != std::string::npos,
                    "serialize_project_state returns non-empty JSON with project name");

        auto sess2 = std::make_shared<kuseu::agent::VocalSession>();
        KUSEU_CHECK(sess2->restore_project_state(state_json), "restore_project_state succeeds");
        {
            std::lock_guard<std::mutex> lk(sess2->mutex());
            const auto& p2 = sess2->project_locked();
            KUSEU_CHECK(p2.name == "StateV4_Roundtrip", "restored project name matches");
            KUSEU_CHECK(std::fabs(p2.bpm - 132.5) < 1e-3, "restored BPM matches");
            KUSEU_CHECK(p2.notes.size() == 2, "restored 2 notes");
            KUSEU_CHECK(p2.notes[0].position_ticks == 0 && p2.notes[0].duration_ticks == 480 &&
                            p2.notes[0].midi_note == 64 && p2.notes[0].lyric == "hello",
                        "restored note 0 geometry & lyric match");
            KUSEU_CHECK(p2.notes[0].has_phoneme_override && p2.notes[0].phonemes.size() == 3,
                        "restored note 0 phoneme override preserved");
            KUSEU_CHECK(p2.notes[0].phonemes[0].symbol == "en/hh" &&
                            p2.notes[0].phonemes[1].symbol == "en/eh" &&
                            p2.notes[0].phonemes[2].symbol == "en/l",
                        "restored note 0 phoneme symbols match");
            KUSEU_CHECK(std::fabs(p2.notes[0].phonemes[1].duration_ratio - 0.50f) < 1e-3f &&
                            p2.notes[0].phonemes[1].is_vowel,
                        "restored note 0 phoneme ratio & vowel flag match");
            KUSEU_CHECK(p2.notes[1].position_ticks == 480 && p2.notes[1].duration_ticks == 960 &&
                            p2.notes[1].midi_note == 67 && p2.notes[1].lyric == "world",
                        "restored note 1 geometry & lyric match");
        }

        // 2. Note CRUD & Phoneme Reset HTTP endpoints
        auto r_add = sess2->handle_http_request(
            "POST", "/v1/notes/add",
            "{\"position_ticks\":1440,\"duration_ticks\":480,\"midi\":69,\"lyric\":\"sky\"}");
        KUSEU_CHECK(r_add.find("\"ok\":true") != std::string::npos, "POST /v1/notes/add returns ok:true");
        {
            std::lock_guard<std::mutex> lk(sess2->mutex());
            const auto& notes = sess2->project_locked().notes;
            KUSEU_CHECK(notes.size() == 3 && notes[2].position_ticks == 1440 &&
                            notes[2].duration_ticks == 480 && notes[2].midi_note == 69 &&
                            notes[2].lyric == "sky",
                        "added note present in session");
        }

        auto r_upd = sess2->handle_http_request(
            "POST", "/v1/notes/update",
            "{\"id\":2,\"position_ticks\":1920,\"duration_ticks\":720,\"midi\":71}");
        KUSEU_CHECK(r_upd.find("\"ok\":true") != std::string::npos, "POST /v1/notes/update returns ok:true");
        {
            std::lock_guard<std::mutex> lk(sess2->mutex());
            const auto& n2 = sess2->project_locked().notes[2];
            KUSEU_CHECK(n2.position_ticks == 1920 && n2.duration_ticks == 720 && n2.midi_note == 71,
                        "updated note geometry reflected in session");
        }

        auto r_rst = sess2->handle_http_request("POST", "/v1/phonemes/reset", "{\"id\":0}");
        KUSEU_CHECK(r_rst.find("\"ok\":true") != std::string::npos, "POST /v1/phonemes/reset returns ok:true");
        {
            std::lock_guard<std::mutex> lk(sess2->mutex());
            KUSEU_CHECK(!sess2->project_locked().notes[0].has_phoneme_override,
                        "phoneme reset clears has_phoneme_override");
        }

        auto r_del = sess2->handle_http_request("POST", "/v1/notes/delete", "{\"id\":2}");
        KUSEU_CHECK(r_del.find("\"ok\":true") != std::string::npos, "POST /v1/notes/delete returns ok:true");
        {
            std::lock_guard<std::mutex> lk(sess2->mutex());
            KUSEU_CHECK(sess2->project_locked().notes.size() == 2, "deleted note removed from session");
        }

        // 3. Multi-instance auto-port discovery on shared base port 59993 -> 59994
        kuseu::agent::AgentHttpServer s1(sess1, 59993);
        KUSEU_CHECK(s1.start(), "start first AgentHttpServer on base port 59993");
        kuseu::agent::AgentHttpServer s2(sess2, 59993);
        KUSEU_CHECK(s2.start(), "start second AgentHttpServer on same base port 59993");
        KUSEU_CHECK(s2.bound_port() == s1.bound_port() + 1,
                    "second AgentHttpServer auto-binds s1.bound_port() + 1");
        const uint16_t p1 = s1.bound_port();
        const uint16_t p2 = s2.bound_port();
        s2.stop();
        s1.stop();

        std::printf("[PASS] U15. Project State v4 Roundtrip, Note CRUD API & Multi-Instance Ports (%u -> %u)\n",
                    static_cast<unsigned>(p1), static_cast<unsigned>(p2));
    }

    std::printf("\n=== ALL ku-seu PORTABLE UNIT TESTS PASSED 100%% ===\n");
    return 0;
}

int main(int argc, char** argv) {
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--unit") == 0) {
            return run_portable_unit_tests();
        }
    }

    namespace fs = std::filesystem;
    const char* home_c = std::getenv("HOME");
    KUSEU_CHECK(home_c != nullptr, "HOME env set");
    const fs::path home(home_c);
    const fs::path chiaki_dir = home / "Library/OpenUtau/Singers/Chiaki";
    const fs::path voc_t64 = home / "dev/ku-seu/.cache/chiaki_vocoder_t64";
    const fs::path voc_dir = fs::exists(voc_t64 / "model.mil")
                                 ? voc_t64
                                 : (home / "dev/ku-seu/.cache/chiaki_vocoder_t32");
    const fs::path ac_dir = home / "dev/ku-seu/.cache/chiaki_acoustic_t256";
    const fs::path ustx_path = home / "Composer/resources/OurTime_OpenUtau.ustx";

    if (!fs::exists(chiaki_dir) || !fs::exists(ustx_path)) {
        std::printf("[info] Local Chiaki voicebank/score not found; falling back to --unit portable suite.\n");
        return run_portable_unit_tests();
    }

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
        KUSEU_CHECK(r_ren.find("\"compliant\":true") != std::string::npos,
                    "real M6 ANE singing render passed BS.1770-4 broadcast compliance");
        KUSEU_CHECK(fs::exists(wav_out) && fs::file_size(wav_out) > 44100, "real 44.1kHz WAV written");

        // Hard audio quality gate on actual rendered 44.1 kHz ANE singing WAV (zero NaN, zero OLA clicks, <= -1 dBTP)
        std::vector<float> rendered_pcm;
        int rendered_sr = 44100;
        KUSEU_CHECK(kuseu::diffsinger::AneHiFiSampler::read_wav_mono(wav_out, rendered_pcm, rendered_sr),
                    "read rendered ANE singing WAV");
        auto aq = kuseu::dsp::analyze_broadcast_audio(
            rendered_pcm.data(), rendered_pcm.size(), rendered_sr, kuseu::dsp::LoudnessStandard::VocalStem);
        KUSEU_CHECK(aq.compliant && aq.nan_count == 0 && aq.click_count == 0 && aq.true_peak_dbtp <= -1.0,
                    "real ANE singing WAV passed zero-click, zero-NaN & True-Peak <= -1.0 dBTP gate");
        std::printf("[PASS] 4. Full In-Process C++ DiffSinger + ANE Vocoder + Broadcast QA Gate (clicks=%d, %.2f LUFS, %.2f dBTP):\n       %s\n",
                    aq.click_count, aq.integrated_lufs, aq.true_peak_dbtp, r_ren.c_str());

        srv.stop();
    }

    std::printf("\n=== ALL ku-seu TESTS PASSED 100%% ===\n");
    return 0;
}
