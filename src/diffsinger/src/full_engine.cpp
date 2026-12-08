#include "kuseu/diffsinger/full_engine.hpp"
#include "kuseu/log/logger.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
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
    std::unique_ptr<Ort::Session> dur_ling_sess;
    std::unique_ptr<Ort::Session> dur_sess;
    std::unique_ptr<Ort::Session> pitch_ling_sess;
    std::unique_ptr<Ort::Session> pitch_sess;
    std::unique_ptr<Ort::Session> variance_ling_sess;
    std::unique_ptr<Ort::Session> variance_sess;
    std::vector<float> dur_spk_embed;
    std::vector<float> pitch_spk_embed;
    std::vector<float> variance_spk_embed;
#endif
};

namespace {

std::vector<float> load_submodel_speaker_embed(const std::filesystem::path& subdir,
                                               const std::vector<float>& fallback) {
    namespace fs = std::filesystem;
    const fs::path embeds_dir = subdir / "embeds";
    if (!fs::exists(embeds_dir) || !fs::is_directory(embeds_dir)) return fallback;

    fs::path chosen;
    if (fs::exists(embeds_dir / "chiaki.emb")) {
        chosen = embeds_dir / "chiaki.emb";
    } else {
        for (const auto& entry : fs::directory_iterator(embeds_dir)) {
            if (entry.is_regular_file() && entry.path().extension() == ".emb") {
                chosen = entry.path();
                break;
            }
        }
    }
    if (chosen.empty()) return fallback;
    std::ifstream in(chosen, std::ios::binary | std::ios::ate);
    if (!in) return fallback;
    const auto sz = in.tellg();
    if (sz <= 0 || static_cast<size_t>(sz) % sizeof(float) != 0) return fallback;
    std::vector<float> emb(static_cast<size_t>(sz) / sizeof(float));
    in.seekg(0, std::ios::beg);
    in.read(reinterpret_cast<char*>(emb.data()), static_cast<std::streamsize>(sz));
    return emb.empty() ? fallback : emb;
}

std::filesystem::path resolve_linguistic_onnx(const std::filesystem::path& subdir,
                                              const std::filesystem::path& predictor_model) {
    namespace fs = std::filesystem;
    const fs::path cfg = subdir / "dsconfig.yaml";
    if (fs::exists(cfg)) {
        std::ifstream in(cfg);
        std::string line;
        while (std::getline(in, line)) {
            auto hash = line.find('#');
            if (hash != std::string::npos) line = line.substr(0, hash);
            auto colon = line.find(':');
            if (colon == std::string::npos) continue;
            auto trim = [](std::string s) {
                auto not_sp = [](unsigned char c) { return !std::isspace(c); };
                s.erase(s.begin(), std::find_if(s.begin(), s.end(), not_sp));
                s.erase(std::find_if(s.rbegin(), s.rend(), not_sp).base(), s.end());
                if (s.size() >= 2 && ((s.front() == '\'' && s.back() == '\'') ||
                                      (s.front() == '"' && s.back() == '"'))) {
                    s = s.substr(1, s.size() - 2);
                }
                return s;
            };
            if (trim(line.substr(0, colon)) == "linguistic") {
                std::string val = trim(line.substr(colon + 1));
                if (!val.empty()) {
                    fs::path cand = fs::weakly_canonical(subdir / val);
                    if (fs::exists(cand)) return cand;
                }
            }
        }
    }
    if (!predictor_model.empty()) {
        fs::path sib = predictor_model.parent_path() / ("linguistic-" + predictor_model.filename().string());
        if (fs::exists(sib)) return sib;
    }
    return {};
}

// Deterministic 64-bit FNV-1a hash over phrase note topology & timing for predictor caching.
// Intentionally excludes live-tweakable global knobs (params.*_offset, pitch_shift_semitones,
// diffusion_steps, solver, voice_color_*) so knob/Timbre-Space tweaks hit the cache 100%.
uint64_t compute_predictor_cache_key(const std::vector<UstxNote>& notes,
                                     const GlobalSynthParams& params,
                                     const dsp::TempoMap& tmap) {
    uint64_t h = 14695981039346656037ULL;
    auto mix_bytes = [&](const void* data, size_t len) {
        const auto* p = static_cast<const uint8_t*>(data);
        for (size_t i = 0; i < len; ++i) {
            h ^= static_cast<uint64_t>(p[i]);
            h *= 1099511628211ULL;
        }
    };
    auto mix_u64 = [&](uint64_t v) { mix_bytes(&v, sizeof(v)); };
    auto mix_i64 = [&](int64_t v) { mix_bytes(&v, sizeof(v)); };
    auto mix_i32 = [&](int32_t v) { mix_bytes(&v, sizeof(v)); };
    auto mix_bool = [&](bool v) {
        const uint8_t b = v ? 1u : 0u;
        mix_bytes(&b, sizeof(b));
    };
    auto mix_f32 = [&](float v) {
        if (v == 0.0f) v = 0.0f; // canonicalize -0.0f
        uint32_t bits = 0;
        std::memcpy(&bits, &v, sizeof(bits));
        mix_bytes(&bits, sizeof(bits));
    };
    auto mix_f64 = [&](double v) {
        if (v == 0.0) v = 0.0; // canonicalize -0.0
        uint64_t bits = 0;
        std::memcpy(&bits, &v, sizeof(bits));
        mix_bytes(&bits, sizeof(bits));
    };
    auto mix_str = [&](const std::string& s) {
        mix_u64(static_cast<uint64_t>(s.size()));
        if (!s.empty()) mix_bytes(s.data(), s.size());
    };

    mix_f64(params.bpm);
    mix_bool(params.has_tempo_map);
    if (params.has_tempo_map) {
        const auto& evs = tmap.events();
        mix_u64(static_cast<uint64_t>(evs.size()));
        for (const auto& e : evs) {
            mix_i64(e.position_ticks);
            mix_f64(e.bpm);
        }
    }

    mix_u64(static_cast<uint64_t>(notes.size()));
    for (const auto& n : notes) {
        mix_i64(n.position_ticks);
        mix_i64(n.duration_ticks);
        mix_i32(static_cast<int32_t>(n.midi_note));
        mix_str(n.lyric);
        mix_bool(n.has_phoneme_override);
        mix_u64(static_cast<uint64_t>(n.phonemes.size()));
        for (const auto& ph : n.phonemes) {
            mix_str(ph.symbol);
            mix_f32(ph.duration_ratio);
            mix_f32(ph.offset_ms);
            mix_bool(ph.is_vowel);
        }
        mix_i32(static_cast<int32_t>(n.delivery));
        mix_f32(n.pitch_offset);
        mix_f32(n.vibrato_depth);
        mix_f32(n.vibrato_rate_hz);
        mix_f32(n.tension);
        mix_f32(n.breathiness);
        mix_f32(n.gender);
        mix_f32(n.velocity);
    }
    return h;
}

} // namespace

FullDiffSingerEngine::FullDiffSingerEngine() : ort_(std::make_unique<OrtImpl>()) {}
FullDiffSingerEngine::~FullDiffSingerEngine() = default;

bool FullDiffSingerEngine::load(const std::filesystem::path& voicebank_dir,
                                const std::filesystem::path& compiled_ane_vocoder_dir,
                                const std::filesystem::path& compiled_ane_acoustic_dir) {
    namespace fs = std::filesystem;
    {
        std::lock_guard<std::mutex> lock(pred_cache_mutex_);
        pred_cache_lru_.clear();
        pred_cache_index_.clear();
    }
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

        // P1-1: Load optional OpenUtau neural predictors (linguistic + dsdur / dspitch / dsvariance)
        // Each optional predictor is isolated in its own try/catch so missing/incompatible submodels never fail load().
        if (!vb_.dur_model.empty() && fs::exists(vb_.dur_model)) {
            try {
                const fs::path dur_dir = voicebank_dir / "dsdur";
                const fs::path ling_path = resolve_linguistic_onnx(dur_dir, vb_.dur_model);
                if (!ling_path.empty() && fs::exists(ling_path)) {
                    ort_->dur_ling_sess = std::make_unique<Ort::Session>(ort_->env, ling_path.c_str(), opts);
                    ort_->dur_sess = std::make_unique<Ort::Session>(ort_->env, vb_.dur_model.c_str(), opts);
                    ort_->dur_spk_embed = load_submodel_speaker_embed(dur_dir, spk_embed_);
                }
            } catch (const std::exception& ex) {
                KUSEU_LOG(Warn, "ds", "dur_predictor_load_skipped", ex.what());
                ort_->dur_ling_sess.reset();
                ort_->dur_sess.reset();
            }
        }
        if (!vb_.pitch_model.empty() && fs::exists(vb_.pitch_model)) {
            try {
                const fs::path pitch_dir = voicebank_dir / "dspitch";
                const fs::path ling_path = resolve_linguistic_onnx(pitch_dir, vb_.pitch_model);
                if (!ling_path.empty() && fs::exists(ling_path)) {
                    ort_->pitch_ling_sess = std::make_unique<Ort::Session>(ort_->env, ling_path.c_str(), opts);
                    ort_->pitch_sess = std::make_unique<Ort::Session>(ort_->env, vb_.pitch_model.c_str(), opts);
                    ort_->pitch_spk_embed = load_submodel_speaker_embed(pitch_dir, spk_embed_);
                }
            } catch (const std::exception& ex) {
                KUSEU_LOG(Warn, "ds", "pitch_predictor_load_skipped", ex.what());
                ort_->pitch_ling_sess.reset();
                ort_->pitch_sess.reset();
            }
        }
        if (!vb_.variance_model.empty() && fs::exists(vb_.variance_model)) {
            try {
                const fs::path var_dir = voicebank_dir / "dsvariance";
                const fs::path ling_path = resolve_linguistic_onnx(var_dir, vb_.variance_model);
                if (!ling_path.empty() && fs::exists(ling_path)) {
                    ort_->variance_ling_sess = std::make_unique<Ort::Session>(ort_->env, ling_path.c_str(), opts);
                    ort_->variance_sess = std::make_unique<Ort::Session>(ort_->env, vb_.variance_model.c_str(), opts);
                    ort_->variance_spk_embed = load_submodel_speaker_embed(var_dir, spk_embed_);
                }
            } catch (const std::exception& ex) {
                KUSEU_LOG(Warn, "ds", "variance_predictor_load_skipped", ex.what());
                ort_->variance_ling_sess.reset();
                ort_->variance_sess.reset();
            }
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

    auto lang_id_for_sym = [&](const std::string& sym) -> int64_t {
        auto sl = sym.find('/');
        std::string lcode = (sl != std::string::npos) ? sym.substr(0, sl) : "";
        return lcode.empty() ? 0 : phonemizer_.language_id(lcode);
    };

    struct PhraseWord {
        bool is_silence = false;
        int note_index = -1;
        int total_frames = 0;
        float target_midi = 60.0f;
        std::vector<PhonemeSlot> slots;
        std::vector<int> slot_frames;
    };

    const bool dur_predictor_ready =
#ifdef KUSEU_HAS_ONNXRUNTIME
        params.use_neural_predictors && ort_ && ort_->dur_ling_sess && ort_->dur_sess;
#else
        false;
#endif

    std::vector<PhraseWord> words;
    words.reserve(notes.size() * 2 + 2);

    const int lead_pad_frames = 8;
    const float first_midi_f = static_cast<float>(notes.front().midi_note) + params.pitch_shift_semitones;
    words.push_back(PhraseWord{true, -1, lead_pad_frames, first_midi_f, {PhonemeSlot{"SP", 1.0f, 0.0f, false}}, {lead_pad_frames}});

    int cur_frame = lead_pad_frames;
    bool has_prev_note = false;

    for (size_t ni = 0; ni < notes.size(); ++ni) {
        const auto& note = notes[ni];
        // Absolute-target frame scheduling via piecewise TempoMap:
        // guarantees ZERO cumulative rounding drift across long phrases & multi-movement tempo switches!
        const double note_start_sec = tmap.ticks_to_seconds(static_cast<double>(note.position_ticks));
        const double note_end_sec = tmap.ticks_to_seconds(static_cast<double>(note.position_ticks + note.duration_ticks));
        const int target_start_f = lead_pad_frames +
            static_cast<int>(std::llround((note_start_sec - phrase_start_sec) * frames_per_sec));
        const int target_end_f = lead_pad_frames +
            static_cast<int>(std::llround((note_end_sec - phrase_start_sec) * frames_per_sec));
        const float target_midi = static_cast<float>(note.midi_note) + note.pitch_offset + params.pitch_shift_semitones;

        if (target_start_f > cur_frame) {
            const int gap_f = target_start_f - cur_frame;
            words.push_back(PhraseWord{true, -1, gap_f, target_midi, {PhonemeSlot{"SP", 1.0f, 0.0f, false}}, {gap_f}});
            cur_frame += gap_f;
        } else if (!dur_predictor_ready && has_prev_note && !words.empty() && !words.back().is_silence &&
                   !words.back().slot_frames.empty() && words.back().slot_frames.back() >= 7 &&
                   !note.lyric.empty() && note.lyric[0] != '+' && note.lyric != "-") {
            // Heuristic fallback word-boundary micro-separation when dsdur is absent
            constexpr int kSep = 2;
            words.back().slot_frames.back() -= kSep;
            words.back().total_frames -= kSep;
            words.push_back(PhraseWord{true, -1, kSep, target_midi, {PhonemeSlot{"SP", 1.0f, 0.0f, false}}, {kSep}});
        }

        const int note_frames = std::max(4, target_end_f - cur_frame);
        cur_frame += note_frames;
        auto slots = note.phonemes;
        if (slots.empty()) slots.push_back(PhonemeSlot{"en/ah", 1.0f, 0.0f, true});

        // Heuristic consonant-floor allocation (used for phoneme overrides and as fallback if dsdur is absent/fails)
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
        if (assigned != note_frames) {
            size_t primary_v = slots.size() - 1;
            for (size_t i = 0; i < slots.size(); ++i) {
                if (slots[i].is_vowel) { primary_v = i; break; }
            }
            slot_frames[primary_v] = std::max(1, slot_frames[primary_v] + (note_frames - assigned));
        }

        words.push_back(PhraseWord{false, static_cast<int>(ni), note_frames, target_midi, std::move(slots), std::move(slot_frames)});
        has_prev_note = true;
    }

    const float last_midi_f = static_cast<float>(notes.back().midi_note) + params.pitch_shift_semitones;
    words.push_back(PhraseWord{true, -1, 10, last_midi_f, {PhonemeSlot{"SP", 1.0f, 0.0f, false}}, {10}});

    bool used_dur_pred = false;
    bool used_pitch_pred = false;
    bool used_var_pred = false;
    bool pred_cache_hit = false;
    double dur_pred_ms = 0.0;
    double pitch_pred_ms = 0.0;
    double var_pred_ms = 0.0;

#ifdef KUSEU_HAS_ONNXRUNTIME
    const bool pitch_predictor_loaded =
        params.use_neural_predictors && ort_ && ort_->pitch_ling_sess && ort_->pitch_sess;
    const bool var_predictor_loaded =
        params.use_neural_predictors && ort_ && ort_->variance_ling_sess && ort_->variance_sess;
    const bool any_predictor_enabled = dur_predictor_ready || pitch_predictor_loaded || var_predictor_loaded;

    uint64_t pred_cache_key = 0;
    PredictorCacheEntry cached_pred{};
    bool cache_entry_dirty = false;
    if (any_predictor_enabled) {
        pred_cache_key = compute_predictor_cache_key(notes, params, tmap);
        std::lock_guard<std::mutex> lock(pred_cache_mutex_);
        if (auto it = pred_cache_index_.find(pred_cache_key); it != pred_cache_index_.end()) {
            pred_cache_lru_.splice(pred_cache_lru_.begin(), pred_cache_lru_, it->second);
            cached_pred = it->second->second;
            pred_cache_hit = true;
        }
    }

    // Helper to apply raw dsdur phoneme duration predictions while preserving exact TempoMap note_frames
    auto apply_dur_pred = [&](const float* pred, size_t pred_n) -> bool {
        size_t expected_tok = 0;
        for (const auto& w : words) expected_tok += w.slots.size();
        bool all_finite = (pred_n == expected_tok);
        for (size_t i = 0; all_finite && i < pred_n; ++i) {
            if (!std::isfinite(pred[i])) all_finite = false;
        }
        if (!all_finite) return false;
        size_t tok_off = 0;
        for (auto& w : words) {
            const size_t k = w.slots.size();
            if (!w.is_silence && w.note_index >= 0 &&
                !notes[static_cast<size_t>(w.note_index)].has_phoneme_override && k > 1) {
                std::vector<float> weights(k, 1.0f);
                float wsum = 0.0f;
                for (size_t i = 0; i < k; ++i) {
                    weights[i] = std::max(0.5f, pred[tok_off + i]);
                    wsum += weights[i];
                }
                if (wsum > 1e-4f) {
                    std::vector<int> nf(k, 1);
                    int sum_nf = 0;
                    for (size_t i = 0; i < k; ++i) {
                        nf[i] = std::max(1, static_cast<int>(std::lround(w.total_frames * (weights[i] / wsum))));
                        sum_nf += nf[i];
                    }
                    size_t primary_v = k - 1;
                    for (size_t i = 0; i < k; ++i) {
                        if (w.slots[i].is_vowel) { primary_v = i; break; }
                    }
                    // Rebalance rounding delta while keeping every phoneme >= 1 frame
                    while (sum_nf < w.total_frames) {
                        nf[primary_v] += 1;
                        sum_nf += 1;
                    }
                    while (sum_nf > w.total_frames) {
                        size_t best = primary_v;
                        if (nf[best] <= 1) {
                            for (size_t i = 0; i < k; ++i) {
                                if (nf[i] > nf[best]) best = i;
                            }
                        }
                        if (nf[best] <= 1) break;
                        nf[best] -= 1;
                        sum_nf -= 1;
                    }
                    if (sum_nf == w.total_frames) {
                        w.slot_frames = std::move(nf);
                    }
                }
            }
            tok_off += k;
        }
        return true;
    };

    // P1-1 Stage 1: Neural Phoneme Duration Predictor (linguistic-dur.onnx + dur.onnx)
    // Normalizes predicted phoneme durations per note to preserve EXACT TempoMap note_frames (ZERO timeline drift).
    if (dur_predictor_ready) {
        if (pred_cache_hit && cached_pred.has_dur &&
            apply_dur_pred(cached_pred.dur_pred.data(), cached_pred.dur_pred.size())) {
            used_dur_pred = true;
            dur_pred_ms = 0.0;
        } else {
            try {
                const auto t_d0 = std::chrono::steady_clock::now();
                Ort::MemoryInfo mem = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
                std::vector<int64_t> d_toks, d_langs, d_midi, w_div, w_dur;
                for (const auto& w : words) {
                    w_div.push_back(static_cast<int64_t>(w.slots.size()));
                    w_dur.push_back(static_cast<int64_t>(w.total_frames));
                    for (const auto& s : w.slots) {
                        d_toks.push_back(phonemizer_.phoneme_id(s.symbol));
                        d_langs.push_back(lang_id_for_sym(s.symbol));
                        const bool is_rest = w.is_silence || s.symbol == "SP" || s.symbol == "AP";
                        const int64_t m = is_rest ? 0 : std::clamp<int64_t>(
                            static_cast<int64_t>(std::llround(w.target_midi)), 1, 127);
                        d_midi.push_back(m);
                    }
                }
                const int64_t n_tok = static_cast<int64_t>(d_toks.size());
                const int64_t n_w = static_cast<int64_t>(w_div.size());
                const int64_t tok_s[2] = {1, n_tok};
                const int64_t w_s[2] = {1, n_w};

                std::vector<Ort::Value> ling_in;
                ling_in.push_back(Ort::Value::CreateTensor<int64_t>(mem, d_toks.data(), d_toks.size(), tok_s, 2));
                ling_in.push_back(Ort::Value::CreateTensor<int64_t>(mem, d_langs.data(), d_langs.size(), tok_s, 2));
                ling_in.push_back(Ort::Value::CreateTensor<int64_t>(mem, w_div.data(), w_div.size(), w_s, 2));
                ling_in.push_back(Ort::Value::CreateTensor<int64_t>(mem, w_dur.data(), w_dur.size(), w_s, 2));
                const char* ling_in_names[] = {"tokens", "languages", "word_div", "word_dur"};
                const char* ling_out_names[] = {"encoder_out", "x_masks"};
                auto ling_out = ort_->dur_ling_sess->Run(
                    Ort::RunOptions{nullptr}, ling_in_names, ling_in.data(), 4, ling_out_names, 2);

                const auto& emb = ort_->dur_spk_embed.empty() ? spk_embed_ : ort_->dur_spk_embed;
                const size_t emb_dim = emb.size();
                std::vector<float> dur_spk(static_cast<size_t>(n_tok) * emb_dim);
                for (int64_t t = 0; t < n_tok; ++t) {
                    std::copy(emb.begin(), emb.end(), dur_spk.begin() + static_cast<size_t>(t) * emb_dim);
                }
                const int64_t spk_s[3] = {1, n_tok, static_cast<int64_t>(emb_dim)};
                std::vector<Ort::Value> dur_in;
                dur_in.push_back(std::move(ling_out[0]));
                dur_in.push_back(std::move(ling_out[1]));
                dur_in.push_back(Ort::Value::CreateTensor<int64_t>(mem, d_midi.data(), d_midi.size(), tok_s, 2));
                dur_in.push_back(Ort::Value::CreateTensor<float>(mem, dur_spk.data(), dur_spk.size(), spk_s, 3));
                const char* dur_in_names[] = {"encoder_out", "x_masks", "ph_midi", "spk_embed"};
                const char* dur_out_names[] = {"ph_dur_pred"};
                auto dur_out = ort_->dur_sess->Run(
                    Ort::RunOptions{nullptr}, dur_in_names, dur_in.data(), 4, dur_out_names, 1);

                const float* pred = dur_out[0].GetTensorData<float>();
                const size_t pred_n = dur_out[0].GetTensorTypeAndShapeInfo().GetElementCount();
                if (apply_dur_pred(pred, pred_n)) {
                    cached_pred.dur_pred.assign(pred, pred + pred_n);
                    cached_pred.has_dur = true;
                    cache_entry_dirty = true;
                    used_dur_pred = true;
                }
                dur_pred_ms = std::chrono::duration<double, std::milli>(
                                  std::chrono::steady_clock::now() - t_d0).count();
            } catch (const std::exception& ex) {
                KUSEU_LOG(Warn, "ds", "dur_predictor_fallback", ex.what());
            }
        }
    }
#endif

    // Flatten scheduled words & phoneme durations into frame-level baseline curves
    std::vector<int64_t> tokens;
    std::vector<int64_t> langs;
    std::vector<int64_t> durs;
    std::vector<float> note_midi_vec;
    std::vector<int64_t> note_dur_vec;
    std::vector<float> f0_frames;
    std::vector<float> f0_voc;
    std::vector<float> base_midi_frames;
    std::vector<float> active_midi_frames;
    std::vector<float> vib_growl_offsets;
    std::vector<uint8_t> unvoiced_frames;
    std::vector<uint8_t> allow_pitch_pred;
    std::vector<float> tension_frames;
    std::vector<float> breath_frames;
    std::vector<float> user_tension_offsets;
    std::vector<float> user_breath_offsets;
    std::vector<float> gender_frames;
    std::vector<float> vel_frames;

    float prev_midi_f = first_midi_f;
    for (const auto& w : words) {
        note_midi_vec.push_back(w.target_midi);
        note_dur_vec.push_back(static_cast<int64_t>(w.total_frames));

        if (w.is_silence) {
            tokens.push_back(phonemizer_.phoneme_id("SP"));
            langs.push_back(0);
            durs.push_back(w.total_frames);
            const float hz = 440.0f * std::pow(2.0f, (w.target_midi - 69.0f) / 12.0f);
            const float sil_b_db = std::clamp(-58.0f + params.breathiness_offset * 18.0f, -96.0f, -20.0f);
            for (int f = 0; f < w.total_frames; ++f) {
                f0_frames.push_back(hz);
                f0_voc.push_back(0.0f);
                base_midi_frames.push_back(w.target_midi);
                active_midi_frames.push_back(w.target_midi);
                vib_growl_offsets.push_back(0.0f);
                unvoiced_frames.push_back(1);
                allow_pitch_pred.push_back(0);
                tension_frames.push_back(params.tension_offset);
                breath_frames.push_back(sil_b_db);
                user_tension_offsets.push_back(params.tension_offset);
                user_breath_offsets.push_back(params.breathiness_offset);
                gender_frames.push_back(params.gender_offset);
                vel_frames.push_back(params.velocity_scale);
            }
            continue;
        }

        const auto& note = notes[static_cast<size_t>(w.note_index)];
        const float target_midi = w.target_midi;
        bool seen_vowel = false;

        for (size_t i = 0; i < w.slots.size(); ++i) {
            const int pf = w.slot_frames[i];
            const std::string& sym = w.slots[i].symbol;
            tokens.push_back(phonemizer_.phoneme_id(sym));
            langs.push_back(lang_id_for_sym(sym));
            durs.push_back(pf);

            const bool is_sp = (sym == "SP" || sym == "AP");
            const bool is_unvoiced = is_sp || is_unvoiced_consonant(sym);
            const bool is_first_vowel = w.slots[i].is_vowel && !seen_vowel;
            if (w.slots[i].is_vowel) seen_vowel = true;

            const float growl_v = std::clamp(note.growl + params.growl_offset, 0.0f, 1.0f);
            const float fals_v = std::clamp(note.falsetto + params.falsetto_offset, 0.0f, 1.0f);
            const float voic_v = std::clamp(note.voicing * params.voicing_scale, 0.0f, 1.0f);
            const float fmt_v = std::clamp(note.formant_shift + params.formant_shift_semitones, -12.0f, 12.0f);

            const float t_val = std::clamp(note.tension + params.tension_offset + 0.45f * growl_v - 0.40f * fals_v, -1.0f, 1.0f);
            const float b_val = std::clamp(note.breathiness + params.breathiness_offset + 0.55f * fals_v + 0.65f * (1.0f - voic_v), -1.0f, 1.0f);
            const float b_db = std::clamp(-58.0f + b_val * 18.0f, -96.0f, -20.0f);
            const float g_val = std::clamp(note.gender + params.gender_offset + (fmt_v / 12.0f) - 0.22f * fals_v, -1.0f, 1.0f);
            const float v_val = std::clamp(note.velocity * params.velocity_scale, 0.25f, 2.0f);
            const bool is_sung = (note.delivery != VocalDelivery::Spoken && note.delivery != VocalDelivery::Rap);
            const uint8_t uv_flag = (is_unvoiced || voic_v < 0.15f) ? 1 : 0;

            for (int f = 0; f < pf; ++f) {
                const float frac = static_cast<float>(f) / static_cast<float>(std::max(1, pf));
                const float time_sec = static_cast<float>(f) / static_cast<float>(frames_per_sec);
                float midi_f = target_midi;
                float base_m = target_midi;
                float extra_vib_growl = 0.0f;
                if (!is_sung) {
                    const float decl = (note.delivery == VocalDelivery::Spoken) ? -2.4f : -1.6f;
                    const float accent = (w.slots[i].is_vowel) ? (0.9f * std::sin(3.14159265f * frac)) : 0.0f;
                    midi_f = target_midi + decl * frac + accent;
                    base_m = midi_f;
                } else {
                    float glide_w = (is_first_vowel && f < 2) ? (static_cast<float>(f + 1) / 2.0f) : 1.0f;
                    float smooth_midi = prev_midi_f + glide_w * (target_midi - prev_midi_f);
                    const float vib_env = (w.slots[i].is_vowel && pf >= 14) ? std::max(0.0f, (frac - 0.25f) / 0.75f) : 0.0f;
                    const float micro_prosody = w.slots[i].is_vowel
                        ? (0.045f * std::sin(6.2831853f * 1.7f * time_sec + static_cast<float>(tokens.size()) * 0.7f)
                           + 0.025f * std::sin(6.2831853f * 11.3f * time_sec + static_cast<float>(f) * 0.31f))
                        : 0.0f;
                    const float growl_mod = (w.slots[i].is_vowel && growl_v > 0.01f)
                                                ? (growl_v * 0.42f * std::sin(6.2831853f * 28.0f * time_sec))
                                                : 0.0f;
                    extra_vib_growl = vib_env * note.vibrato_depth *
                                      std::sin(6.2831853f * note.vibrato_rate_hz * time_sec) + growl_mod;
                    midi_f = smooth_midi + micro_prosody + extra_vib_growl;
                }
                const float hz = 440.0f * std::pow(2.0f, (midi_f - 69.0f) / 12.0f);
                f0_frames.push_back(hz);
                f0_voc.push_back(uv_flag ? 0.0f : hz);
                base_midi_frames.push_back(base_m);
                active_midi_frames.push_back(midi_f);
                vib_growl_offsets.push_back(extra_vib_growl);
                unvoiced_frames.push_back(uv_flag);
                allow_pitch_pred.push_back((is_sung && !is_sp) ? 1 : 0);
                tension_frames.push_back(t_val);
                breath_frames.push_back(b_db);
                user_tension_offsets.push_back(t_val);
                user_breath_offsets.push_back(b_val);
                gender_frames.push_back(g_val);
                vel_frames.push_back(v_val);
            }
        }
        prev_midi_f = target_midi;
    }

    const int num_frames = static_cast<int>(f0_frames.size());
    const int num_tokens = static_cast<int>(tokens.size());

#ifdef KUSEU_HAS_ONNXRUNTIME
    static_assert(sizeof(bool) == sizeof(uint8_t), "ORT bool tensor assumes 1-byte bool");
    // P1-1 Stage 2: Neural Pitch Predictor (linguistic-pitch.onnx + pitch.onnx)
    if (pitch_predictor_loaded && num_frames > 0) {
        if (pred_cache_hit && cached_pred.has_pitch &&
            cached_pred.pitch_delta.size() == static_cast<size_t>(num_frames)) {
            for (int f = 0; f < num_frames; ++f) {
                const size_t idx = static_cast<size_t>(f);
                if (!allow_pitch_pred[idx]) continue;
                const float midi_f = std::clamp(
                    base_midi_frames[idx] + cached_pred.pitch_delta[idx] + vib_growl_offsets[idx], 24.0f, 108.0f);
                active_midi_frames[idx] = midi_f;
                const float hz = 440.0f * std::pow(2.0f, (midi_f - 69.0f) / 12.0f);
                f0_frames[idx] = hz;
                f0_voc[idx] = unvoiced_frames[idx] ? 0.0f : hz;
            }
            used_pitch_pred = true;
            pitch_pred_ms = 0.0;
        } else {
            try {
                const auto t_p0 = std::chrono::steady_clock::now();
                Ort::MemoryInfo mem = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
                const int64_t tok_s[2] = {1, num_tokens};
                const int64_t frm_s[2] = {1, num_frames};
                const int64_t note_s[2] = {1, static_cast<int64_t>(note_midi_vec.size())};

                std::vector<Ort::Value> ling_in;
                ling_in.push_back(Ort::Value::CreateTensor<int64_t>(mem, tokens.data(), tokens.size(), tok_s, 2));
                ling_in.push_back(Ort::Value::CreateTensor<int64_t>(mem, langs.data(), langs.size(), tok_s, 2));
                ling_in.push_back(Ort::Value::CreateTensor<int64_t>(mem, durs.data(), durs.size(), tok_s, 2));
                const char* ling_in_names[] = {"tokens", "languages", "ph_dur"};
                const char* ling_out_names[] = {"encoder_out", "x_masks"};
                auto ling_out = ort_->pitch_ling_sess->Run(
                    Ort::RunOptions{nullptr}, ling_in_names, ling_in.data(), 3, ling_out_names, 2);

                std::vector<float> expr_frames(static_cast<size_t>(num_frames), 0.0f);
                std::vector<uint8_t> retake_pitch(static_cast<size_t>(num_frames), 0);
                for (int f = 0; f < num_frames; ++f) {
                    if (allow_pitch_pred[static_cast<size_t>(f)]) {
                        expr_frames[static_cast<size_t>(f)] = 0.85f;
                        retake_pitch[static_cast<size_t>(f)] = 1;
                    }
                }
                const auto& emb = ort_->pitch_spk_embed.empty() ? spk_embed_ : ort_->pitch_spk_embed;
                const size_t emb_dim = emb.size();
                std::vector<float> p_spk(static_cast<size_t>(num_frames) * emb_dim);
                for (int f = 0; f < num_frames; ++f) {
                    std::copy(emb.begin(), emb.end(), p_spk.begin() + static_cast<size_t>(f) * emb_dim);
                }
                const int64_t spk_s[3] = {1, num_frames, static_cast<int64_t>(emb_dim)};
                int64_t p_steps = 6;

                std::vector<Ort::Value> p_in;
                p_in.push_back(std::move(ling_out[0]));
                p_in.push_back(Ort::Value::CreateTensor<int64_t>(mem, durs.data(), durs.size(), tok_s, 2));
                p_in.push_back(Ort::Value::CreateTensor<float>(mem, note_midi_vec.data(), note_midi_vec.size(), note_s, 2));
                p_in.push_back(Ort::Value::CreateTensor<int64_t>(mem, note_dur_vec.data(), note_dur_vec.size(), note_s, 2));
                p_in.push_back(Ort::Value::CreateTensor<float>(mem, base_midi_frames.data(), base_midi_frames.size(), frm_s, 2));
                p_in.push_back(Ort::Value::CreateTensor<float>(mem, expr_frames.data(), expr_frames.size(), frm_s, 2));
                p_in.push_back(Ort::Value::CreateTensor<bool>(
                    mem, reinterpret_cast<bool*>(retake_pitch.data()), retake_pitch.size(), frm_s, 2));
                p_in.push_back(Ort::Value::CreateTensor<float>(mem, p_spk.data(), p_spk.size(), spk_s, 3));
                p_in.push_back(Ort::Value::CreateTensor<int64_t>(mem, &p_steps, 1, nullptr, 0));

                const char* p_in_names[] = {
                    "encoder_out", "ph_dur", "note_midi", "note_dur",
                    "pitch", "expr", "retake", "spk_embed", "steps"
                };
                const char* p_out_names[] = {"pitch_pred"};
                auto p_out = ort_->pitch_sess->Run(
                    Ort::RunOptions{nullptr}, p_in_names, p_in.data(), 9, p_out_names, 1);

                const float* p_pred = p_out[0].GetTensorData<float>();
                const size_t p_n = p_out[0].GetTensorTypeAndShapeInfo().GetElementCount();
                bool valid = (p_n == static_cast<size_t>(num_frames));
                for (size_t i = 0; valid && i < p_n; ++i) {
                    if (!std::isfinite(p_pred[i])) valid = false;
                }
                if (valid) {
                    cached_pred.pitch_delta.assign(static_cast<size_t>(num_frames), 0.0f);
                    for (int f = 0; f < num_frames; ++f) {
                        const size_t idx = static_cast<size_t>(f);
                        if (!allow_pitch_pred[idx]) continue;
                        const float delta = std::clamp(p_pred[idx] - base_midi_frames[idx], -6.0f, 6.0f);
                        cached_pred.pitch_delta[idx] = delta;
                        const float midi_f = std::clamp(base_midi_frames[idx] + delta + vib_growl_offsets[idx], 24.0f, 108.0f);
                        active_midi_frames[idx] = midi_f;
                        const float hz = 440.0f * std::pow(2.0f, (midi_f - 69.0f) / 12.0f);
                        f0_frames[idx] = hz;
                        f0_voc[idx] = unvoiced_frames[idx] ? 0.0f : hz;
                    }
                    cached_pred.has_pitch = true;
                    cache_entry_dirty = true;
                    used_pitch_pred = true;
                }
                pitch_pred_ms = std::chrono::duration<double, std::milli>(
                                    std::chrono::steady_clock::now() - t_p0).count();
            } catch (const std::exception& ex) {
                KUSEU_LOG(Warn, "ds", "pitch_predictor_fallback", ex.what());
            }
        }
    }

    // P1-1 Stage 3: Neural Variance Predictor (linguistic-variance.onnx + variance.onnx)
    // Predicts frame-level breathiness (dB, [-96..-20]) and tension ([-10..10]) blended with user offsets.
    if (var_predictor_loaded && num_frames > 0) {
        if (pred_cache_hit && cached_pred.has_var &&
            cached_pred.breath_pred.size() == static_cast<size_t>(num_frames) &&
            cached_pred.tension_pred.size() == static_cast<size_t>(num_frames)) {
            for (int f = 0; f < num_frames; ++f) {
                const size_t idx = static_cast<size_t>(f);
                breath_frames[idx] = std::clamp(
                    cached_pred.breath_pred[idx] + user_breath_offsets[idx] * 18.0f, -96.0f, -20.0f);
                tension_frames[idx] = std::clamp(
                    cached_pred.tension_pred[idx] + user_tension_offsets[idx] * 5.0f, -10.0f, 10.0f);
            }
            used_var_pred = true;
            var_pred_ms = 0.0;
        } else {
            try {
                const auto t_v0 = std::chrono::steady_clock::now();
                Ort::MemoryInfo mem = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
                const int64_t tok_s[2] = {1, num_tokens};
                const int64_t frm_s[2] = {1, num_frames};
                const int64_t ret_s[3] = {1, num_frames, 2};

                std::vector<Ort::Value> ling_in;
                ling_in.push_back(Ort::Value::CreateTensor<int64_t>(mem, tokens.data(), tokens.size(), tok_s, 2));
                ling_in.push_back(Ort::Value::CreateTensor<int64_t>(mem, langs.data(), langs.size(), tok_s, 2));
                ling_in.push_back(Ort::Value::CreateTensor<int64_t>(mem, durs.data(), durs.size(), tok_s, 2));
                const char* ling_in_names[] = {"tokens", "languages", "ph_dur"};
                const char* ling_out_names[] = {"encoder_out", "x_masks"};
                auto ling_out = ort_->variance_ling_sess->Run(
                    Ort::RunOptions{nullptr}, ling_in_names, ling_in.data(), 3, ling_out_names, 2);

                std::vector<float> base_breath(static_cast<size_t>(num_frames), -58.0f);
                std::vector<float> base_tension(static_cast<size_t>(num_frames), 0.0f);
                std::vector<uint8_t> retake_var(static_cast<size_t>(num_frames) * 2, 1);

                const auto& emb = ort_->variance_spk_embed.empty() ? spk_embed_ : ort_->variance_spk_embed;
                const size_t emb_dim = emb.size();
                std::vector<float> v_spk(static_cast<size_t>(num_frames) * emb_dim);
                for (int f = 0; f < num_frames; ++f) {
                    std::copy(emb.begin(), emb.end(), v_spk.begin() + static_cast<size_t>(f) * emb_dim);
                }
                const int64_t spk_s[3] = {1, num_frames, static_cast<int64_t>(emb_dim)};
                int64_t v_steps = 6;

                std::vector<Ort::Value> v_in;
                v_in.push_back(std::move(ling_out[0]));
                v_in.push_back(Ort::Value::CreateTensor<int64_t>(mem, durs.data(), durs.size(), tok_s, 2));
                v_in.push_back(Ort::Value::CreateTensor<float>(mem, active_midi_frames.data(), active_midi_frames.size(), frm_s, 2));
                v_in.push_back(Ort::Value::CreateTensor<float>(mem, base_breath.data(), base_breath.size(), frm_s, 2));
                v_in.push_back(Ort::Value::CreateTensor<float>(mem, base_tension.data(), base_tension.size(), frm_s, 2));
                v_in.push_back(Ort::Value::CreateTensor<bool>(
                    mem, reinterpret_cast<bool*>(retake_var.data()), retake_var.size(), ret_s, 3));
                v_in.push_back(Ort::Value::CreateTensor<float>(mem, v_spk.data(), v_spk.size(), spk_s, 3));
                v_in.push_back(Ort::Value::CreateTensor<int64_t>(mem, &v_steps, 1, nullptr, 0));

                const char* v_in_names[] = {
                    "encoder_out", "ph_dur", "pitch", "breathiness",
                    "tension", "retake", "spk_embed", "steps"
                };
                const char* v_out_names[] = {"breathiness_pred", "tension_pred"};
                auto v_out = ort_->variance_sess->Run(
                    Ort::RunOptions{nullptr}, v_in_names, v_in.data(), 8, v_out_names, 2);

                const float* b_pred = v_out[0].GetTensorData<float>();
                const float* t_pred = v_out[1].GetTensorData<float>();
                const size_t bn = v_out[0].GetTensorTypeAndShapeInfo().GetElementCount();
                const size_t tn = v_out[1].GetTensorTypeAndShapeInfo().GetElementCount();
                bool valid = (bn == static_cast<size_t>(num_frames) && tn == static_cast<size_t>(num_frames));
                for (size_t i = 0; valid && i < bn; ++i) {
                    if (!std::isfinite(b_pred[i]) || !std::isfinite(t_pred[i])) valid = false;
                }
                if (valid) {
                    cached_pred.breath_pred.assign(b_pred, b_pred + bn);
                    cached_pred.tension_pred.assign(t_pred, t_pred + tn);
                    cached_pred.has_var = true;
                    cache_entry_dirty = true;
                    for (int f = 0; f < num_frames; ++f) {
                        const size_t idx = static_cast<size_t>(f);
                        breath_frames[idx] = std::clamp(b_pred[idx] + user_breath_offsets[idx] * 18.0f, -96.0f, -20.0f);
                        tension_frames[idx] = std::clamp(t_pred[idx] + user_tension_offsets[idx] * 5.0f, -10.0f, 10.0f);
                    }
                    used_var_pred = true;
                }
                var_pred_ms = std::chrono::duration<double, std::milli>(
                                  std::chrono::steady_clock::now() - t_v0).count();
            } catch (const std::exception& ex) {
                KUSEU_LOG(Warn, "ds", "variance_predictor_fallback", ex.what());
            }
        }
    }

    if (any_predictor_enabled && cache_entry_dirty &&
        (cached_pred.has_dur || cached_pred.has_pitch || cached_pred.has_var)) {
        std::lock_guard<std::mutex> lock(pred_cache_mutex_);
        if (auto it = pred_cache_index_.find(pred_cache_key); it != pred_cache_index_.end()) {
            it->second->second = std::move(cached_pred);
            pred_cache_lru_.splice(pred_cache_lru_.begin(), pred_cache_lru_, it->second);
        } else {
            pred_cache_lru_.emplace_front(pred_cache_key, std::move(cached_pred));
            pred_cache_index_[pred_cache_key] = pred_cache_lru_.begin();
            while (pred_cache_lru_.size() > kMaxPredCacheEntries) {
                const uint64_t evict_key = pred_cache_lru_.back().first;
                pred_cache_index_.erase(evict_key);
                pred_cache_lru_.pop_back();
            }
        }
    }
#endif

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
        const float effective_depth = std::clamp(std::min(params.depth, vb_.max_depth), 0.05f, 1.0f);
        float depth_val = effective_depth;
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
    synth_span.add_field("dur_pred_ms", dur_pred_ms);
    synth_span.add_field("pitch_pred_ms", pitch_pred_ms);
    synth_span.add_field("var_pred_ms", var_pred_ms);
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
    synth_span.add_bool("used_dur_pred", used_dur_pred);
    synth_span.add_bool("used_pitch_pred", used_pitch_pred);
    synth_span.add_bool("used_var_pred", used_var_pred);
    synth_span.add_bool("pred_cache_hit", pred_cache_hit);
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
        out_stats->has_dur_predictor = used_dur_pred || (ort_ && ort_->dur_ling_sess && ort_->dur_sess);
        out_stats->has_pitch_predictor = used_pitch_pred || (ort_ && ort_->pitch_ling_sess && ort_->pitch_sess);
        out_stats->has_variance_predictor = used_var_pred || (ort_ && ort_->variance_ling_sess && ort_->variance_sess);
#endif
        out_stats->pred_cache_hit = pred_cache_hit;
        out_stats->audio_quality = aq;
    }
    return phrase;
}

} // namespace kuseu::diffsinger
