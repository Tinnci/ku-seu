#include "kuseu/diffsinger/full_engine.hpp"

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
#endif
};

FullDiffSingerEngine::FullDiffSingerEngine() : ort_(std::make_unique<OrtImpl>()) {}
FullDiffSingerEngine::~FullDiffSingerEngine() = default;

bool FullDiffSingerEngine::load(const std::filesystem::path& voicebank_dir,
                                const std::filesystem::path& compiled_ane_vocoder_dir) {
    auto vb_opt = load_voicebank(voicebank_dir);
    if (!vb_opt) {
        std::fprintf(stderr, "[kuseu::ds] Failed to load voicebank at %s\n", voicebank_dir.c_str());
        return false;
    }
    vb_ = std::move(*vb_opt);

    if (!phonemizer_.load_from_voicebank(vb_)) {
        std::fprintf(stderr, "[kuseu::ds] Failed to load dictionaries from %s\n", voicebank_dir.c_str());
        return false;
    }

    // Load speaker embedding (e.g. embeds/chiaki.emb)
    const auto emb_path = voicebank_dir / "embeds/chiaki.emb";
    if (std::filesystem::exists(emb_path)) {
        std::ifstream in(emb_path, std::ios::binary | std::ios::ate);
        const auto sz = in.tellg();
        spk_embed_.resize(static_cast<size_t>(sz) / sizeof(float));
        in.seekg(0, std::ios::beg);
        in.read(reinterpret_cast<char*>(spk_embed_.data()),
                static_cast<std::streamsize>(spk_embed_.size() * sizeof(float)));
    } else {
        spk_embed_.assign(static_cast<size_t>(vb_.hidden_size), 0.0f);
    }

#ifdef KUSEU_HAS_ONNXRUNTIME
    try {
        Ort::SessionOptions opts;
        opts.SetIntraOpNumThreads(4);
        opts.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
        ort_->acoustic_sess = std::make_unique<Ort::Session>(
            ort_->env, vb_.acoustic_model.c_str(), opts);
    } catch (const std::exception& ex) {
        std::fprintf(stderr, "[kuseu::ds] Failed to load acoustic.onnx: %s\n", ex.what());
        return false;
    }
#endif

    if (!compiled_ane_vocoder_dir.empty() &&
        std::filesystem::exists(compiled_ane_vocoder_dir / "model.mil")) {
        if (!ane_vocoder_.load(compiled_ane_vocoder_dir)) {
            std::fprintf(stderr, "[kuseu::ds] Warning: ANE vocoder failed to load from %s\n",
                         compiled_ane_vocoder_dir.c_str());
            return false;
        }
    }
    return is_loaded();
}

bool FullDiffSingerEngine::is_loaded() const noexcept {
#ifdef KUSEU_HAS_ONNXRUNTIME
    return ort_ && ort_->acoustic_sess && ane_vocoder_.is_loaded();
#else
    return ane_vocoder_.is_loaded();
#endif
}

std::shared_ptr<const dsp::RenderedPhrase> FullDiffSingerEngine::synthesize_notes(
    std::vector<UstxNote> notes,
    const GlobalSynthParams& params,
    FullSynthStats* out_stats) {
    if (!is_loaded() || notes.empty()) return nullptr;

    const auto t_all0 = std::chrono::steady_clock::now();

    // 1. Phonemize notes (respects overrides + '+' multi-syllable splitting)
    const auto t_ph0 = std::chrono::steady_clock::now();
    phonemizer_.phonemize_notes(notes, "en");
    const double phonemize_ms = std::chrono::duration<double, std::milli>(
                                    std::chrono::steady_clock::now() - t_ph0).count();

    // Sort by position
    std::sort(notes.begin(), notes.end(),
              [](const UstxNote& a, const UstxNote& b) { return a.position_ticks < b.position_ticks; });

    const double sec_per_tick = (60.0 / params.bpm) / 480.0;
    const double frames_per_sec = static_cast<double>(vb_.sample_rate) / static_cast<double>(vb_.hop_size);

    const int64_t phrase_start_tick = notes.front().position_ticks;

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
            f0_voc.push_back(0.0f); // unvoiced silence for NSF source
            tension_frames.push_back(params.tension_offset);
            breath_frames.push_back(params.breathiness_offset);
            gender_frames.push_back(params.gender_offset);
            vel_frames.push_back(params.velocity_scale);
        }
    };

    // Leading silence pad (8 frames ≈ 93 ms) for clean attack
    const int lead_pad_frames = 8;
    push_silence(lead_pad_frames, notes.front().midi_note);

    int64_t cur_tick = phrase_start_tick;
    for (const auto& note : notes) {
        if (note.position_ticks > cur_tick) {
            int gap_f = static_cast<int>(std::llround((note.position_ticks - cur_tick) * sec_per_tick * frames_per_sec));
            if (gap_f >= 3) {
                push_silence(gap_f, note.midi_note);
            }
        }

        const int note_frames = std::max(4, static_cast<int>(std::llround(
            note.duration_ticks * sec_per_tick * frames_per_sec)));
        auto slots = note.phonemes;
        if (slots.empty()) {
            slots.push_back(PhonemeSlot{"en/ah", 1.0f, 0.0f, true});
        }

        // Normalize ratios
        float rsum = 0.0f;
        for (const auto& s : slots) rsum += std::max(0.01f, s.duration_ratio);
        int assigned = 0;
        for (size_t i = 0; i < slots.size(); ++i) {
            int pf = (i + 1 == slots.size())
                         ? std::max(1, note_frames - assigned)
                         : std::max(1, static_cast<int>(std::lround(
                               note_frames * (std::max(0.01f, slots[i].duration_ratio) / rsum))));
            if (i + 1 < slots.size() && assigned + pf >= note_frames) {
                pf = std::max(1, note_frames - assigned - static_cast<int>(slots.size() - 1 - i));
            }
            assigned += pf;

            const std::string& sym = slots[i].symbol;
            tokens.push_back(phonemizer_.phoneme_id(sym));
            auto sl = sym.find('/');
            std::string lcode = (sl != std::string::npos) ? sym.substr(0, sl) : "";
            langs.push_back(lcode.empty() ? 0 : phonemizer_.language_id(lcode));
            durs.push_back(pf);

            const bool is_sp = (sym == "SP" || sym == "AP");
            const float base_midi = static_cast<float>(note.midi_note) + note.pitch_offset + params.pitch_shift_semitones;
            const float t_val = std::clamp(note.tension + params.tension_offset, -1.0f, 1.0f);
            const float b_val = std::clamp(note.breathiness + params.breathiness_offset, -1.0f, 1.0f);
            const float g_val = std::clamp(note.gender + params.gender_offset, -1.0f, 1.0f);
            const float v_val = std::clamp(note.velocity * params.velocity_scale, 0.25f, 2.0f);

            for (int f = 0; f < pf; ++f) {
                const float frac = static_cast<float>(f) / static_cast<float>(std::max(1, pf));
                const float time_sec = static_cast<float>(f) / static_cast<float>(frames_per_sec);
                const float vib_env = (slots[i].is_vowel && pf >= 14) ? std::max(0.0f, (frac - 0.25f) / 0.75f) : 0.0f;
                const float midi_f = base_midi + vib_env * note.vibrato_depth *
                                     std::sin(6.2831853f * note.vibrato_rate_hz * time_sec);
                const float hz = 440.0f * std::pow(2.0f, (midi_f - 69.0f) / 12.0f);
                f0_frames.push_back(hz);
                f0_voc.push_back(is_sp ? 0.0f : hz);
                tension_frames.push_back(t_val);
                breath_frames.push_back(b_val);
                gender_frames.push_back(g_val);
                vel_frames.push_back(v_val);
            }
        }
        cur_tick = std::max(cur_tick, note.position_ticks + note.duration_ticks);
    }

    // Trailing silence pad (10 frames) for natural decay
    push_silence(10, notes.back().midi_note);

    const int num_frames = static_cast<int>(f0_frames.size());
    const int num_tokens = static_cast<int>(tokens.size());

    // 2. Run DiffSinger acoustic.onnx (produces [1, num_frames, 128] mel)
    std::vector<float> mel_rm(static_cast<size_t>(num_frames) * 128, -6.0f);
    double acoustic_ms = 0.0;

#ifdef KUSEU_HAS_ONNXRUNTIME
    {
        const auto t_ac0 = std::chrono::steady_clock::now();
        Ort::MemoryInfo mem = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);

        std::vector<float> spk_seq(static_cast<size_t>(num_frames) * spk_embed_.size());
        for (int f = 0; f < num_frames; ++f) {
            std::copy(spk_embed_.begin(), spk_embed_.end(),
                      spk_seq.begin() + static_cast<ptrdiff_t>(static_cast<size_t>(f) * spk_embed_.size()));
        }
        float depth_val = params.depth;
        int64_t steps_val = std::clamp(params.diffusion_steps, 1, 100);

        const int64_t tok_shape[2] = {1, num_tokens};
        const int64_t frm_shape[2] = {1, num_frames};
        const int64_t spk_shape[3] = {1, num_frames, static_cast<int64_t>(spk_embed_.size())};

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
#endif

    // 3. Run Apple M6 ANE Overlap-Add NSF-HiFiGAN Vocoder (131x RT)
    AneVocoder::SynthStats vstats{};
    auto pcm = ane_vocoder_.synthesize(mel_rm.data(), f0_voc.data(), num_frames, &vstats);
    if (pcm.empty()) return nullptr;

    auto phrase = std::make_shared<dsp::RenderedPhrase>();
    const int64_t lead_samples = static_cast<int64_t>(lead_pad_frames) * vb_.hop_size;
    const int64_t start_sample = static_cast<int64_t>(std::llround(phrase_start_tick * sec_per_tick * vb_.sample_rate));
    phrase->start_sample = std::max<int64_t>(0, start_sample - lead_samples);
    phrase->sample_rate = vb_.sample_rate;
    phrase->mono_pcm = std::move(pcm);

    if (out_stats) {
        out_stats->phonemize_ms = phonemize_ms;
        out_stats->acoustic_ms = acoustic_ms;
        out_stats->nsf_ms = vstats.nsf_ms;
        out_stats->ane_vocoder_ms = vstats.ane_ms;
        out_stats->total_ms = std::chrono::duration<double, std::milli>(
                                  std::chrono::steady_clock::now() - t_all0).count();
        out_stats->num_frames = num_frames;
        out_stats->num_samples = static_cast<int>(phrase->mono_pcm.size());
        out_stats->num_phonemes = num_tokens;
    }
    return phrase;
}

} // namespace kuseu::diffsinger
