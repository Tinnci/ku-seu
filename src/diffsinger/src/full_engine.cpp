#include "kuseu/diffsinger/full_engine.hpp"
#include "kuseu/log/logger.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <fstream>

#ifdef KUSEU_HAS_ONNXRUNTIME
#include <onnxruntime_cxx_api.h>
#endif

namespace kuseu::diffsinger {

struct FullDiffSingerEngine::OrtImpl {
#ifdef KUSEU_HAS_ONNXRUNTIME
    Ort::Env env{ORT_LOGGING_LEVEL_WARNING, "ku-seu"};
    std::unique_ptr<Ort::Session> acoustic_sess;
    std::unique_ptr<Ort::Session> frontend_sess;
    std::unique_ptr<Ort::Session> dur_sess;
    std::unique_ptr<Ort::Session> pitch_sess;
    std::unique_ptr<Ort::Session> variance_sess;
#endif
};

FullDiffSingerEngine::FullDiffSingerEngine() : ort_(std::make_unique<OrtImpl>()) {}
FullDiffSingerEngine::~FullDiffSingerEngine() = default;

bool FullDiffSingerEngine::load(const std::filesystem::path& voicebank_dir,
                                const std::filesystem::path& compiled_ane_vocoder_dir,
                                const std::filesystem::path& compiled_ane_acoustic_dir) {
    namespace fs = std::filesystem;
    auto vb_opt = load_voicebank(voicebank_dir);
    if (!vb_opt) {
        KUSEU_LOG(Error, "ds", "voicebank_load_failed", voicebank_dir.string());
        return false;
    }
    vb_ = std::move(*vb_opt);

    if (!phonemizer_.load_from_voicebank(vb_)) {
        KUSEU_LOG(Error, "ds", "dictionary_load_failed", voicebank_dir.string());
        return false;
    }

    // Auto-discover all speaker / Voice Color embeddings (*.emb) in voicebank/embeds/
    voice_color_embeds_.clear();
    const auto embeds_dir = voicebank_dir / "embeds";
    if (fs::exists(embeds_dir) && fs::is_directory(embeds_dir)) {
        for (const auto& entry : fs::directory_iterator(embeds_dir)) {
            if (!entry.is_regular_file() || entry.path().extension() != ".emb") continue;
            std::ifstream in(entry.path(), std::ios::binary | std::ios::ate);
            if (!in) continue;
            const auto sz = in.tellg();
            if (sz <= 0) continue;
            std::vector<float> emb(static_cast<size_t>(sz) / sizeof(float));
            in.seekg(0, std::ios::beg);
            in.read(reinterpret_cast<char*>(emb.data()),
                    static_cast<std::streamsize>(emb.size() * sizeof(float)));
            voice_color_embeds_[entry.path().stem().string()] = std::move(emb);
        }
    }
    if (auto it = voice_color_embeds_.find("chiaki"); it != voice_color_embeds_.end()) {
        spk_embed_ = it->second;
    } else if (!voice_color_embeds_.empty()) {
        spk_embed_ = voice_color_embeds_.begin()->second;
    } else {
        spk_embed_.assign(static_cast<size_t>(vb_.hidden_size), 0.0f);
    }
    if (!voice_color_embeds_.count("default")) {
        voice_color_embeds_["default"] = spk_embed_;
    }

    // Resolve ANE acoustic directory (auto-discover sibling chiaki_acoustic_t256 if omitted)
    fs::path ac_ane_dir = compiled_ane_acoustic_dir;
    if (ac_ane_dir.empty() && !compiled_ane_vocoder_dir.empty()) {
        fs::path cand = compiled_ane_vocoder_dir.parent_path() / "chiaki_acoustic_t256";
        if (fs::exists(cand / "model.mil") && fs::exists(cand / "frontend.onnx")) {
            ac_ane_dir = cand;
        }
    }

#ifdef KUSEU_HAS_ONNXRUNTIME
    try {
        Ort::SessionOptions opts;
        opts.SetIntraOpNumThreads(4);
        opts.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);

        // P2-A: Load fast trimmed acoustic frontend.onnx + ANE 6L LynxNet2 denoiser if available
        if (!ac_ane_dir.empty() && fs::exists(ac_ane_dir / "frontend.onnx") &&
            fs::exists(ac_ane_dir / "model.mil")) {
            ort_->frontend_sess = std::make_unique<Ort::Session>(
                ort_->env, (ac_ane_dir / "frontend.onnx").c_str(), opts);
            ane_acoustic_.load(ac_ane_dir);
        }

        // Load full acoustic.onnx as fallback (or if user disables ANE acoustic)
        if (!ane_acoustic_.is_loaded() && fs::exists(vb_.acoustic_model)) {
            ort_->acoustic_sess = std::make_unique<Ort::Session>(
                ort_->env, vb_.acoustic_model.c_str(), opts);
        }

        // P2-B: Load optional OpenUtau neural predictors (dsdur / dspitch / dsvariance)
        if (!vb_.dur_model.empty() && fs::exists(vb_.dur_model)) {
            ort_->dur_sess = std::make_unique<Ort::Session>(ort_->env, vb_.dur_model.c_str(), opts);
        }
        if (!vb_.pitch_model.empty() && fs::exists(vb_.pitch_model)) {
            ort_->pitch_sess = std::make_unique<Ort::Session>(ort_->env, vb_.pitch_model.c_str(), opts);
        }
        if (!vb_.variance_model.empty() && fs::exists(vb_.variance_model)) {
            ort_->variance_sess = std::make_unique<Ort::Session>(ort_->env, vb_.variance_model.c_str(), opts);
        }
    } catch (const std::exception& ex) {
        KUSEU_LOG(Error, "ds", "ort_session_error", ex.what());
        return false;
    }
#endif

    if (!compiled_ane_vocoder_dir.empty() && fs::exists(compiled_ane_vocoder_dir / "model.mil")) {
        if (!ane_vocoder_.load(compiled_ane_vocoder_dir)) {
            KUSEU_LOG(Error, "ds", "ane_vocoder_load_failed", compiled_ane_vocoder_dir.string());
            return false;
        }
    }
    KUSEU_LOG_KV(Info, "ds", "engine_loaded", vb_.name, 0,
                 std::string("\"ane_acoustic\":") + (ane_acoustic_.is_loaded() ? "true" : "false")
                     + ",\"ane_vocoder\":" + (ane_vocoder_.is_loaded() ? "true" : "false")
                     + ",\"voice_colors\":" + std::to_string(voice_color_embeds_.size()));
    return is_loaded();
}

bool FullDiffSingerEngine::is_loaded() const noexcept {
#ifdef KUSEU_HAS_ONNXRUNTIME
    const bool has_ac = (ort_ && ((ort_->frontend_sess && ane_acoustic_.is_loaded()) || ort_->acoustic_sess));
    return has_ac && ane_vocoder_.is_loaded();
#else
    return ane_vocoder_.is_loaded();
#endif
}

std::vector<std::string> FullDiffSingerEngine::voice_colors() const {
    std::vector<std::string> names;
    names.reserve(voice_color_embeds_.size());
    for (const auto& [k, _] : voice_color_embeds_) names.push_back(k);
    std::sort(names.begin(), names.end());
    return names;
}

void FullDiffSingerEngine::set_custom_speaker_embed(const std::string& name, std::vector<float> emb) {
    if (emb.empty()) return;
    if (emb.size() != spk_embed_.size() && !spk_embed_.empty()) {
        emb.resize(spk_embed_.size(), 0.0f);
    }
    voice_color_embeds_[name] = emb;
    spk_embed_ = std::move(emb);
}

std::shared_ptr<const dsp::RenderedPhrase> FullDiffSingerEngine::synthesize_notes(
    std::vector<UstxNote> notes,
    const GlobalSynthParams& params,
    FullSynthStats* out_stats) {
    if (!is_loaded() || notes.empty()) return nullptr;

    const uint64_t trace_id = kuseu::log::Logger::instance().next_trace_id();
    kuseu::log::TraceSpan synth_span(trace_id, "ds", "render_phrase");
    synth_span.add_field("notes", static_cast<int64_t>(notes.size()));
    const auto t_all0 = std::chrono::steady_clock::now();

    const auto t_ph0 = std::chrono::steady_clock::now();
    phonemizer_.phonemize_notes(notes, "en");
    const double phonemize_ms = std::chrono::duration<double, std::milli>(
                                    std::chrono::steady_clock::now() - t_ph0).count();

    std::sort(notes.begin(), notes.end(),
              [](const UstxNote& a, const UstxNote& b) { return a.position_ticks < b.position_ticks; });

    dsp::TempoMap tmap(params.bpm);
    if (params.has_tempo_map && !params.tempo_map.events().empty()) {
        tmap = params.tempo_map;
    }
    const double frames_per_sec = static_cast<double>(vb_.sample_rate) / static_cast<double>(vb_.hop_size);
    const int64_t phrase_start_tick = notes.front().position_ticks;
    const double phrase_start_sec = tmap.ticks_to_seconds(static_cast<double>(phrase_start_tick));

    std::vector<int64_t> tokens;
    std::vector<int64_t> langs;
    std::vector<int64_t> durs;
    std::vector<float> f0_frames;
    std::vector<float> f0_voc;
    std::vector<float> tension_frames;
    std::vector<float> breath_frames;
    std::vector<float> gender_frames;
    std::vector<float> vel_frames;

    auto push_silence = [&](int frames, int ref_midi) {
        if (frames <= 0) return;
        tokens.push_back(phonemizer_.phoneme_id("SP"));
        langs.push_back(0);
        durs.push_back(frames);
        const float hz = 440.0f * std::pow(2.0f, (static_cast<float>(ref_midi) + params.pitch_shift_semitones - 69.0f) / 12.0f);
        for (int f = 0; f < frames; ++f) {
            f0_frames.push_back(hz);
            f0_voc.push_back(0.0f);
            tension_frames.push_back(params.tension_offset);
            breath_frames.push_back(params.breathiness_offset);
            gender_frames.push_back(params.gender_offset);
            vel_frames.push_back(params.velocity_scale);
        }
    };

    auto is_unvoiced_consonant = [](const std::string& sym) -> bool {
        auto sl = sym.find('/');
        std::string core = (sl != std::string::npos) ? sym.substr(sl + 1) : sym;
        static const char* kUnvoiced[] = {
            "p", "t", "k", "f", "s", "sh", "th", "ch", "hh", "h",
            "ts", "q", "x", "c", "cl", "ph", "kh", "tsh"
        };
        for (const char* u : kUnvoiced) {
            if (core == u) return true;
        }
        return false;
    };

    const int lead_pad_frames = 8;
    push_silence(lead_pad_frames, notes.front().midi_note);

    int cur_frame = lead_pad_frames;
    float prev_midi_f = static_cast<float>(notes.front().midi_note) + params.pitch_shift_semitones;
    bool has_prev_note = false;

    for (const auto& note : notes) {
        // Absolute-target frame scheduling via piecewise TempoMap:
        // guarantees ZERO cumulative rounding drift across long phrases & multi-movement tempo switches!
        const double note_start_sec = tmap.ticks_to_seconds(static_cast<double>(note.position_ticks));
        const double note_end_sec = tmap.ticks_to_seconds(static_cast<double>(note.position_ticks + note.duration_ticks));
        const int target_start_f = lead_pad_frames +
            static_cast<int>(std::llround((note_start_sec - phrase_start_sec) * frames_per_sec));
        const int target_end_f = lead_pad_frames +
            static_cast<int>(std::llround((note_end_sec - phrase_start_sec) * frames_per_sec));

        if (target_start_f > cur_frame) {
            const int gap_f = target_start_f - cur_frame;
            push_silence(gap_f, note.midi_note);
            cur_frame += gap_f;
        } else if (has_prev_note && !durs.empty() && durs.back() >= 7 &&
                   !note.lyric.empty() && note.lyric[0] != '+' && note.lyric != "-") {
            // Word-boundary micro-separation: borrow 2 frames (23.2 ms) from previous note's tail
            // to insert a crisp SP boundary without shifting timeline alignment (net drift = 0 frames!)
            constexpr int kSep = 2;
            durs.back() -= kSep;
            f0_frames.resize(f0_frames.size() - kSep);
            f0_voc.resize(f0_voc.size() - kSep);
            tension_frames.resize(tension_frames.size() - kSep);
            breath_frames.resize(breath_frames.size() - kSep);
            gender_frames.resize(gender_frames.size() - kSep);
            vel_frames.resize(vel_frames.size() - kSep);
            push_silence(kSep, note.midi_note);
        }

        const int note_frames = std::max(4, target_end_f - cur_frame);
        cur_frame += note_frames;
        auto slots = note.phonemes;
        if (slots.empty()) slots.push_back(PhonemeSlot{"en/ah", 1.0f, 0.0f, true});

        // Allocate phoneme frames with consonant clarity floor (>= 4 frames / 46 ms when note allows)
        std::vector<int> slot_frames(slots.size(), 1);
        float rsum = 0.0f;
        int n_vowels = 0;
        for (const auto& s : slots) {
            rsum += std::max(0.01f, s.duration_ratio);
            if (s.is_vowel) ++n_vowels;
        }
        int assigned = 0;
        const int min_vowel_reserve = std::max(4, (note_frames * 45) / 100);
        const int cons_floor = (note_frames >= 12) ? 4 : ((note_frames >= 8) ? 3 : 2);
        for (size_t i = 0; i < slots.size(); ++i) {
            int pf = (i + 1 == slots.size())
                         ? std::max(1, note_frames - assigned)
                         : std::max(1, static_cast<int>(std::lround(
                               note_frames * (std::max(0.01f, slots[i].duration_ratio) / rsum))));
            if (!slots[i].is_vowel && n_vowels > 0 && pf < cons_floor) {
                int max_cons = std::max(1, note_frames - min_vowel_reserve);
                pf = std::min(cons_floor, max_cons);
            }
            if (i + 1 < slots.size() && assigned + pf >= note_frames) {
                pf = std::max(1, note_frames - assigned - static_cast<int>(slots.size() - 1 - i));
            }
            slot_frames[i] = pf;
            assigned += pf;
        }
        // Rebalance any slight over/under allocation onto the primary vowel
        if (assigned != note_frames) {
            size_t primary_v = slots.size() - 1;
            for (size_t i = 0; i < slots.size(); ++i) {
                if (slots[i].is_vowel) { primary_v = i; break; }
            }
            slot_frames[primary_v] = std::max(1, slot_frames[primary_v] + (note_frames - assigned));
        }

        const float target_midi = static_cast<float>(note.midi_note) + note.pitch_offset + params.pitch_shift_semitones;
        bool seen_vowel = false;

        for (size_t i = 0; i < slots.size(); ++i) {
            const int pf = slot_frames[i];
            const std::string& sym = slots[i].symbol;
            tokens.push_back(phonemizer_.phoneme_id(sym));
            auto sl = sym.find('/');
            std::string lcode = (sl != std::string::npos) ? sym.substr(0, sl) : "";
            langs.push_back(lcode.empty() ? 0 : phonemizer_.language_id(lcode));
            durs.push_back(pf);

            const bool is_sp = (sym == "SP" || sym == "AP");
            const bool is_unvoiced = is_sp || is_unvoiced_consonant(sym);
            const bool is_first_vowel = slots[i].is_vowel && !seen_vowel;
            if (slots[i].is_vowel) seen_vowel = true;

            const float growl_v = std::clamp(note.growl + params.growl_offset, 0.0f, 1.0f);
            const float fals_v = std::clamp(note.falsetto + params.falsetto_offset, 0.0f, 1.0f);
            const float voic_v = std::clamp(note.voicing * params.voicing_scale, 0.0f, 1.0f);
            const float fmt_v = std::clamp(note.formant_shift + params.formant_shift_semitones, -12.0f, 12.0f);

            const float t_val = std::clamp(note.tension + params.tension_offset + 0.45f * growl_v - 0.40f * fals_v, -1.0f, 1.0f);
            const float b_val = std::clamp(note.breathiness + params.breathiness_offset + 0.55f * fals_v + 0.65f * (1.0f - voic_v), -1.0f, 1.0f);
            const float g_val = std::clamp(note.gender + params.gender_offset + (fmt_v / 12.0f) - 0.22f * fals_v, -1.0f, 1.0f);
            const float v_val = std::clamp(note.velocity * params.velocity_scale, 0.25f, 2.0f);

            for (int f = 0; f < pf; ++f) {
                const float frac = static_cast<float>(f) / static_cast<float>(std::max(1, pf));
                const float time_sec = static_cast<float>(f) / static_cast<float>(frames_per_sec);
                float midi_f = target_midi;
                if (note.delivery == VocalDelivery::Spoken || note.delivery == VocalDelivery::Rap) {
                    const float decl = (note.delivery == VocalDelivery::Spoken) ? -2.4f : -1.6f;
                    const float accent = (slots[i].is_vowel) ? (0.9f * std::sin(3.14159265f * frac)) : 0.0f;
                    midi_f = target_midi + decl * frac + accent;
                } else {
                    // Crisp 2-frame onset glide on first vowel + natural human micro-prosody
                    // (subtle slow pitch drift + gentle glottal micro-jitter breaks robotic flatness!)
                    float glide_w = (is_first_vowel && f < 2) ? (static_cast<float>(f + 1) / 2.0f) : 1.0f;
                    float smooth_midi = prev_midi_f + glide_w * (target_midi - prev_midi_f);
                    const float vib_env = (slots[i].is_vowel && pf >= 14) ? std::max(0.0f, (frac - 0.25f) / 0.75f) : 0.0f;
                    const float micro_prosody = slots[i].is_vowel
                        ? (0.045f * std::sin(6.2831853f * 1.7f * time_sec + static_cast<float>(tokens.size()) * 0.7f)
                           + 0.025f * std::sin(6.2831853f * 11.3f * time_sec + static_cast<float>(f) * 0.31f))
                        : 0.0f;
                    const float growl_mod = (slots[i].is_vowel && growl_v > 0.01f)
                                                ? (growl_v * 0.42f * std::sin(6.2831853f * 28.0f * time_sec))
                                                : 0.0f;
                    midi_f = smooth_midi + micro_prosody + vib_env * note.vibrato_depth *
                             std::sin(6.2831853f * note.vibrato_rate_hz * time_sec) + growl_mod;
                }
                const float hz = 440.0f * std::pow(2.0f, (midi_f - 69.0f) / 12.0f);
                f0_frames.push_back(hz);
                // Unvoiced consonants MUST receive 0.0f harmonic excitation for crisp word separation!
                f0_voc.push_back((is_unvoiced || voic_v < 0.15f) ? 0.0f : hz);
                tension_frames.push_back(t_val);
                breath_frames.push_back(b_val);
                gender_frames.push_back(g_val);
                vel_frames.push_back(v_val);
            }
        }
        prev_midi_f = target_midi;
        has_prev_note = true;
    }

    push_silence(10, notes.back().midi_note);

    const int num_frames = static_cast<int>(f0_frames.size());
    const int num_tokens = static_cast<int>(tokens.size());

    std::vector<float> mel_rm(static_cast<size_t>(num_frames) * 128, -6.0f);
    double frontend_ms = 0.0;
    double acoustic_ms = 0.0;
    bool used_ane_ac = false;

#ifdef KUSEU_HAS_ONNXRUNTIME
    {
        Ort::MemoryInfo mem = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
        // P0-2: Frame-level Voice Color speaker-embedding morphing (smooth linear interpolation)
        const std::vector<float>* emb_a = &spk_embed_;
        const std::vector<float>* emb_b = &spk_embed_;
        if (!params.voice_color_a.empty()) {
            if (auto it = voice_color_embeds_.find(params.voice_color_a); it != voice_color_embeds_.end()) {
                emb_a = &it->second;
            }
        }
        if (!params.voice_color_b.empty()) {
            if (auto it = voice_color_embeds_.find(params.voice_color_b); it != voice_color_embeds_.end()) {
                emb_b = &it->second;
            }
        }
        const float mix = std::clamp(params.voice_color_mix, 0.0f, 1.0f);
        const size_t emb_dim = spk_embed_.size();
        std::vector<float> spk_seq(static_cast<size_t>(num_frames) * emb_dim);
        for (int f = 0; f < num_frames; ++f) {
            float* dst = spk_seq.data() + static_cast<size_t>(f) * emb_dim;
            if (emb_a == emb_b || mix <= 1e-4f) {
                std::copy(emb_a->begin(), emb_a->end(), dst);
            } else if (mix >= 1.0f - 1e-4f) {
                std::copy(emb_b->begin(), emb_b->end(), dst);
            } else {
                const float w0 = 1.0f - mix;
                for (size_t d = 0; d < emb_dim; ++d) {
                    dst[d] = w0 * (*emb_a)[d] + mix * (*emb_b)[d];
                }
            }
        }
        float depth_val = params.depth;
        int64_t steps_val = std::clamp(
            params.diffusion_steps > 0 ? params.diffusion_steps
                                       : AneAcousticEngine::default_steps_for_quality(params.quality),
            1, 100);
        const int64_t tok_shape[2] = {1, num_tokens};
        const int64_t frm_shape[2] = {1, num_frames};
        const int64_t spk_shape[3] = {1, num_frames, static_cast<int64_t>(spk_embed_.size())};

        if (params.use_ane_acoustic && ort_->frontend_sess && ane_acoustic_.is_loaded()) {
            // FAST PATH (P2-A): frontend.onnx (~10ms) + Apple M6 ANE 20-step LynxNet2 (~50ms)!
            const auto t_fe0 = std::chrono::steady_clock::now();
            std::vector<Ort::Value> fe_in;
            fe_in.push_back(Ort::Value::CreateTensor<int64_t>(mem, tokens.data(), tokens.size(), tok_shape, 2));
            fe_in.push_back(Ort::Value::CreateTensor<int64_t>(mem, langs.data(), langs.size(), tok_shape, 2));
            fe_in.push_back(Ort::Value::CreateTensor<int64_t>(mem, durs.data(), durs.size(), tok_shape, 2));
            fe_in.push_back(Ort::Value::CreateTensor<float>(mem, f0_frames.data(), f0_frames.size(), frm_shape, 2));
            fe_in.push_back(Ort::Value::CreateTensor<float>(mem, tension_frames.data(), tension_frames.size(), frm_shape, 2));
            fe_in.push_back(Ort::Value::CreateTensor<float>(mem, breath_frames.data(), breath_frames.size(), frm_shape, 2));
            fe_in.push_back(Ort::Value::CreateTensor<float>(mem, gender_frames.data(), gender_frames.size(), frm_shape, 2));
            fe_in.push_back(Ort::Value::CreateTensor<float>(mem, vel_frames.data(), vel_frames.size(), frm_shape, 2));
            fe_in.push_back(Ort::Value::CreateTensor<float>(mem, spk_seq.data(), spk_seq.size(), spk_shape, 3));
            fe_in.push_back(Ort::Value::CreateTensor<float>(mem, &depth_val, 1, nullptr, 0));

            const char* fe_names[] = {
                "tokens", "languages", "durations", "f0",
                "tension", "breathiness", "gender", "velocity",
                "spk_embed", "depth"
            };
            const char* fe_outs[] = {"/diffusion/backbone/cache.0", "/diffusion/If_1_output_0"};
            auto fe_res = ort_->frontend_sess->Run(
                Ort::RunOptions{nullptr}, fe_names, fe_in.data(), 10, fe_outs, 2);
            frontend_ms = std::chrono::duration<double, std::milli>(
                              std::chrono::steady_clock::now() - t_fe0).count();

            const float* cond_ptr = fe_res[0].GetTensorData<float>();   // [1, 768, num_frames]
            const float* xinit_ptr = fe_res[1].GetTensorData<float>();  // [1, 1, 128, num_frames]

            AneAcousticEngine::DiffusionStats dstats{};
            mel_rm = ane_acoustic_.sample_mel_arbitrary(
                cond_ptr, xinit_ptr, num_frames, static_cast<int>(steps_val),
                depth_val, 42, &dstats, params.solver);
            acoustic_ms = dstats.total_ms;
            used_ane_ac = true;
        } else if (ort_->acoustic_sess) {
            // FALLBACK PATH: full acoustic.onnx on ORT CPU
            const auto t_ac0 = std::chrono::steady_clock::now();
            std::vector<Ort::Value> ort_in;
            ort_in.push_back(Ort::Value::CreateTensor<int64_t>(mem, tokens.data(), tokens.size(), tok_shape, 2));
            ort_in.push_back(Ort::Value::CreateTensor<int64_t>(mem, langs.data(), langs.size(), tok_shape, 2));
            ort_in.push_back(Ort::Value::CreateTensor<int64_t>(mem, durs.data(), durs.size(), tok_shape, 2));
            ort_in.push_back(Ort::Value::CreateTensor<float>(mem, f0_frames.data(), f0_frames.size(), frm_shape, 2));
            ort_in.push_back(Ort::Value::CreateTensor<float>(mem, tension_frames.data(), tension_frames.size(), frm_shape, 2));
            ort_in.push_back(Ort::Value::CreateTensor<float>(mem, breath_frames.data(), breath_frames.size(), frm_shape, 2));
            ort_in.push_back(Ort::Value::CreateTensor<float>(mem, gender_frames.data(), gender_frames.size(), frm_shape, 2));
            ort_in.push_back(Ort::Value::CreateTensor<float>(mem, vel_frames.data(), vel_frames.size(), frm_shape, 2));
            ort_in.push_back(Ort::Value::CreateTensor<float>(mem, spk_seq.data(), spk_seq.size(), spk_shape, 3));
            ort_in.push_back(Ort::Value::CreateTensor<float>(mem, &depth_val, 1, nullptr, 0));
            ort_in.push_back(Ort::Value::CreateTensor<int64_t>(mem, &steps_val, 1, nullptr, 0));

            const char* in_names[] = {
                "tokens", "languages", "durations", "f0",
                "tension", "breathiness", "gender", "velocity",
                "spk_embed", "depth", "steps"
            };
            const char* out_names[] = {"mel"};
            auto ort_out = ort_->acoustic_sess->Run(
                Ort::RunOptions{nullptr}, in_names, ort_in.data(), 11, out_names, 1);
            const float* mel_ptr = ort_out[0].GetTensorData<float>();
            std::copy(mel_ptr, mel_ptr + mel_rm.size(), mel_rm.begin());
            acoustic_ms = std::chrono::duration<double, std::milli>(
                              std::chrono::steady_clock::now() - t_ac0).count();
        }
    }
#endif

    // 3. Run Apple M6 ANE Overlap-Add NSF-HiFiGAN Vocoder (131x RT)
    AneVocoder::SynthStats vstats{};
    auto pcm = ane_vocoder_.synthesize(mel_rm.data(), f0_voc.data(), num_frames, &vstats);
    if (pcm.empty()) return nullptr;

    // 4. ITU-R BS.1770-4 / EBU R128 / GY/T 262 broadcast loudness normalization & True-Peak soft limiter
    const auto aq = dsp::normalize_and_limit_broadcast(pcm, vb_.sample_rate, params.loudness_standard);

    auto phrase = std::make_shared<dsp::RenderedPhrase>();
    const int64_t lead_samples = static_cast<int64_t>(lead_pad_frames) * vb_.hop_size;
    const int64_t start_sample = static_cast<int64_t>(std::llround(phrase_start_sec * vb_.sample_rate));
    if (start_sample < lead_samples) {
        // Trim excess leading silence pad when phrase starts near tick 0 so alignment error is 0 samples
        const size_t trim = std::min(pcm.size(), static_cast<size_t>(lead_samples - start_sample));
        pcm.erase(pcm.begin(), pcm.begin() + static_cast<ptrdiff_t>(trim));
        phrase->start_sample = 0;
        phrase->start_sec = 0.0;
    } else {
        phrase->start_sample = start_sample - lead_samples;
        phrase->start_sec = phrase_start_sec - static_cast<double>(lead_samples) / static_cast<double>(vb_.sample_rate);
    }
    phrase->sample_rate = vb_.sample_rate;
    phrase->musical_start_sec = phrase_start_sec;
    const auto& last_note = notes.back();
    const double last_end_ticks = static_cast<double>(last_note.position_ticks + last_note.duration_ticks);
    phrase->musical_end_sec = tmap.ticks_to_seconds(last_end_ticks);
    phrase->mono_pcm = std::move(pcm);

    synth_span.add_field("phonemize_ms", phonemize_ms);
    synth_span.add_field("frontend_ms", frontend_ms);
    synth_span.add_field("acoustic_ms", acoustic_ms);
    synth_span.add_field("nsf_ms", vstats.nsf_ms);
    synth_span.add_field("vocoder_ms", vstats.ane_ms);
    synth_span.add_field("frames", static_cast<int64_t>(num_frames));
    synth_span.add_field("samples", static_cast<int64_t>(phrase->mono_pcm.size()));
    synth_span.add_field("lufs", aq.integrated_lufs);
    synth_span.add_field("true_peak_dbtp", aq.true_peak_dbtp);
    synth_span.add_field("clicks", static_cast<int64_t>(aq.click_count));
    synth_span.add_bool("ane_acoustic", used_ane_ac);
    synth_span.add_bool("compliant", aq.compliant);

    if (out_stats) {
        out_stats->phonemize_ms = phonemize_ms;
        out_stats->frontend_ms = frontend_ms;
        out_stats->acoustic_ms = acoustic_ms;
        out_stats->nsf_ms = vstats.nsf_ms;
        out_stats->ane_vocoder_ms = vstats.ane_ms;
        out_stats->total_ms = std::chrono::duration<double, std::milli>(
                                  std::chrono::steady_clock::now() - t_all0).count();
        out_stats->num_frames = num_frames;
        out_stats->num_samples = static_cast<int>(phrase->mono_pcm.size());
        out_stats->num_phonemes = num_tokens;
        out_stats->used_ane_acoustic = used_ane_ac;
#ifdef KUSEU_HAS_ONNXRUNTIME
        out_stats->has_dur_predictor = (ort_ && ort_->dur_sess != nullptr);
        out_stats->has_pitch_predictor = (ort_ && ort_->pitch_sess != nullptr);
        out_stats->has_variance_predictor = (ort_ && ort_->variance_sess != nullptr);
#endif
        out_stats->audio_quality = aq;
    }
    return phrase;
}

} // namespace kuseu::diffsinger
