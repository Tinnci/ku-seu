#include "kuseu_processor.hpp"

#include "kuseu/ane/ane_runtime.hpp"
#include "kuseu/log/logger.hpp"
#include "base/source/fstreamer.h"
#include "pluginterfaces/vst/ivstevents.h"
#include "pluginterfaces/vst/ivstparameterchanges.h"
#include "pluginterfaces/vst/ivstprocesscontext.h"

#include <cmath>
#include <cstdlib>
#include <filesystem>

namespace kuseu::vst3 {

using namespace Steinberg;
using namespace Steinberg::Vst;

KuSeuProcessor::KuSeuProcessor() : session_(agent::global_session()) {
    setControllerClass(FUID(kControllerUid[0], kControllerUid[1], kControllerUid[2], kControllerUid[3]));
}

KuSeuProcessor::~KuSeuProcessor() {
    stop_worker_.store(true, std::memory_order_release);
    if (session_) session_->cancel_renders();
    if (agent_server_) agent_server_->stop();
    if (ane_worker_.joinable()) ane_worker_.join();
}

tresult PLUGIN_API KuSeuProcessor::initialize(FUnknown* context) {
    tresult res = AudioEffect::initialize(context);
    if (res != kResultOk) return res;

    addAudioInput(STR16("Stereo In"), SpeakerArr::kStereo);
    addAudioOutput(STR16("Stereo Out"), SpeakerArr::kStereo);
    addEventInput(STR16("MIDI In"), 16);

    // Start embedded Agentic HTTP/JSON Server (auto-probes port..port+9 for multi-instance DAW tracks)
    agent_server_ = std::make_unique<agent::AgentHttpServer>(session_, KUSEU_DEFAULT_AGENT_PORT);
    agent_server_->start();
    const uint16_t actual_port = agent_server_->bound_port() ? agent_server_->bound_port()
                                                             : static_cast<uint16_t>(KUSEU_DEFAULT_AGENT_PORT);
    KUSEU_LOG_KV(Info, "vst3", "processor_init", "ku-seu VST3 initialized", 0,
                 "\"agent_port\":" + std::to_string(actual_port));

    // Non-blocking background initialization of Chiaki voicebank + ANE vocoder + initial phrase render
    ane_worker_ = std::thread([this]() {
        namespace fs = std::filesystem;
        const char* home = std::getenv("HOME");
        if (!home) return;
        const fs::path vb_dir = fs::path(home) / "Library/OpenUtau/Singers/Chiaki";
        fs::path voc_dir = fs::path(home) / "dev/ku-seu/.cache/chiaki_vocoder_t64";
        if (!fs::exists(voc_dir / "model.mil")) {
            voc_dir = fs::path(home) / "dev/ku-seu/.cache/chiaki_vocoder_t32";
        }
        const fs::path ustx_path = fs::path(home) / "Composer/resources/OurTime_OpenUtau.ustx";

        if (session_->init(vb_dir, voc_dir, ustx_path)) {
            // Progressively render ALL phrases of the loaded score via C++ DiffSinger + M6 ANE Vocoder
            // (Phrase 1 is published in ~230 ms; remaining phrases stream into timeline in ~3-5 s)
            if (session_->timeline().phrase_count() == 0) {
                session_->handle_http_request("POST", "/v1/render", "{\"start_note\":0,\"count\":9999,\"steps\":20}");
            }
            ane_ready_.store(true, std::memory_order_release);
        }

        // Watch RT-safe atomic parameter changes from Ableton knobs -> 350ms debounced ANE re-render
        uint64_t seen_gen = param_gen_.load(std::memory_order_acquire);
        while (!stop_worker_.load(std::memory_order_acquire)) {
            std::this_thread::sleep_for(std::chrono::milliseconds(50));
            uint64_t cur_gen = param_gen_.load(std::memory_order_acquire);
            if (cur_gen == seen_gen) continue;
            // Debounce 350ms while user is actively turning a knob in Ableton
            int quiet_ms = 0;
            while (!stop_worker_.load(std::memory_order_acquire) && quiet_ms < 350) {
                std::this_thread::sleep_for(std::chrono::milliseconds(50));
                uint64_t next_gen = param_gen_.load(std::memory_order_acquire);
                if (next_gen != cur_gen) {
                    cur_gen = next_gen;
                    quiet_ms = 0;
                } else {
                    quiet_ms += 50;
                }
            }
            if (stop_worker_.load(std::memory_order_acquire)) break;
            seen_gen = cur_gen;
            if (!ane_ready_.load(std::memory_order_acquire)) continue;

            char body[320];
            std::snprintf(body, sizeof(body),
                          "{\"start_note\":0,\"count\":9999,\"steps\":%d,\"breathiness\":%.3f,\"tension\":%.3f,"
                          "\"pitch_shift\":%.3f,\"growl\":%.3f,\"falsetto\":%.3f,\"voicing\":%.3f}",
                          std::clamp(p_steps_.load(std::memory_order_relaxed), 2, 50),
                          p_breath_.load(std::memory_order_relaxed),
                          p_tension_.load(std::memory_order_relaxed),
                          p_pitch_.load(std::memory_order_relaxed),
                          p_growl_.load(std::memory_order_relaxed),
                          p_falsetto_.load(std::memory_order_relaxed),
                          p_voicing_.load(std::memory_order_relaxed));
            KUSEU_LOG_KV(Info, "vst3", "param_autorender", "Ableton knob change -> ANE re-render", 0,
                         "\"gen\":" + std::to_string(seen_gen));
            session_->handle_http_request("POST", "/v1/render", body);
        }
    });

    return kResultOk;
}

tresult PLUGIN_API KuSeuProcessor::terminate() {
    stop_worker_.store(true, std::memory_order_release);
    if (session_) session_->cancel_renders();
    if (agent_server_) agent_server_->stop();
    if (ane_worker_.joinable()) ane_worker_.join();
    return AudioEffect::terminate();
}

tresult PLUGIN_API KuSeuProcessor::setActive(TBool state) {
    if (!state) {
        active_note_ = -1;
        active_vel_ = 0.0f;
        phase_ = 0.0;
    }
    return AudioEffect::setActive(state);
}

tresult PLUGIN_API KuSeuProcessor::setupProcessing(ProcessSetup& newSetup) {
    sample_rate_ = newSetup.sampleRate > 0.0 ? newSetup.sampleRate : 44100.0;
    KUSEU_LOG_KV(Info, "vst3", "setup_processing", "", 0,
                 "\"sample_rate\":" + std::to_string(sample_rate_)
                     + ",\"max_block\":" + std::to_string(newSetup.maxSamplesPerBlock));
    return AudioEffect::setupProcessing(newSetup);
}

tresult PLUGIN_API KuSeuProcessor::canProcessSampleSize(int32 symbolicSampleSize) {
    return (symbolicSampleSize == kSample32) ? kResultTrue : kResultFalse;
}

tresult PLUGIN_API KuSeuProcessor::process(ProcessData& data) {
    if (data.inputParameterChanges) {
        int32 num_params = data.inputParameterChanges->getParameterCount();
        for (int32 i = 0; i < num_params; ++i) {
            if (auto* q = data.inputParameterChanges->getParameterData(i)) {
                ParamValue val = 0.0;
                int32 offset = 0;
                int32 npts = q->getPointCount();
                if (npts > 0 && q->getPoint(npts - 1, offset, val) == kResultTrue) {
                    bool synth_changed = false;
                    switch (q->getParameterId()) {
                        case kParamGain:           gain_ = static_cast<float>(val); break;
                        case kParamExpression:     expression_ = static_cast<float>(val); break;
                        case kParamBreathiness: {
                            float nv = static_cast<float>(val * 2.0 - 1.0);
                            if (std::fabs(nv - breathiness_) > 0.01f) { breathiness_ = nv; p_breath_.store(nv, std::memory_order_relaxed); synth_changed = true; }
                            break;
                        }
                        case kParamTension: {
                            float nv = static_cast<float>(val * 2.0 - 1.0);
                            if (std::fabs(nv - tension_) > 0.01f) { tension_ = nv; p_tension_.store(nv, std::memory_order_relaxed); synth_changed = true; }
                            break;
                        }
                        case kParamPitchShift: {
                            float nv = static_cast<float>(val * 24.0 - 12.0);
                            if (std::fabs(nv - pitch_shift_) > 0.05f) { pitch_shift_ = nv; p_pitch_.store(nv, std::memory_order_relaxed); synth_changed = true; }
                            break;
                        }
                        case kParamDiffusionSteps: {
                            int ns = static_cast<int>(1 + val * 49.0);
                            if (ns != diffusion_steps_) { diffusion_steps_ = ns; p_steps_.store(ns, std::memory_order_relaxed); synth_changed = true; }
                            break;
                        }
                        case kParamGrowl: {
                            float nv = static_cast<float>(val);
                            if (std::fabs(nv - growl_) > 0.01f) { growl_ = nv; p_growl_.store(nv, std::memory_order_relaxed); synth_changed = true; }
                            break;
                        }
                        case kParamFalsetto: {
                            float nv = static_cast<float>(val);
                            if (std::fabs(nv - falsetto_) > 0.01f) { falsetto_ = nv; p_falsetto_.store(nv, std::memory_order_relaxed); synth_changed = true; }
                            break;
                        }
                        case kParamVoicing: {
                            float nv = static_cast<float>(val);
                            if (std::fabs(nv - voicing_) > 0.01f) { voicing_ = nv; p_voicing_.store(nv, std::memory_order_relaxed); synth_changed = true; }
                            break;
                        }
                        default: break;
                    }
                    if (synth_changed) {
                        param_gen_.fetch_add(1, std::memory_order_release);
                        if (session_) {
                            session_->cancel_renders();
                        }
                    }
                }
            }
        }
    }

    if (data.inputEvents) {
        int32 count = data.inputEvents->getEventCount();
        for (int32 i = 0; i < count; ++i) {
            Event ev{};
            if (data.inputEvents->getEvent(i, ev) == kResultOk) {
                if (ev.type == Event::kNoteOnEvent && ev.noteOn.velocity > 0.0f) {
                    active_note_ = ev.noteOn.pitch;
                    active_vel_ = ev.noteOn.velocity;
                } else if (ev.type == Event::kNoteOffEvent ||
                           (ev.type == Event::kNoteOnEvent && ev.noteOn.velocity == 0.0f)) {
                    if (ev.noteOff.pitch == active_note_ || ev.noteOn.pitch == active_note_) {
                        active_note_ = -1;
                        active_vel_ = 0.0f;
                    }
                }
            }
        }
    }

    if (data.numOutputs == 0 || data.numSamples <= 0) return kResultOk;

    float* out_l = data.outputs[0].channelBuffers32[0];
    float* out_r = (data.outputs[0].numChannels > 1) ? data.outputs[0].channelBuffers32[1] : nullptr;

    const float* in_l = (data.numInputs > 0 && data.inputs[0].numChannels > 0) ? data.inputs[0].channelBuffers32[0] : nullptr;
    const float* in_r = (data.numInputs > 0 && data.inputs[0].numChannels > 1) ? data.inputs[0].channelBuffers32[1] : in_l;

    // Pass through dry vocal input (when inserted as an audio effect on an audio track)
    // attenuated gently when ANE synthesized vocal is also active.
    const float dry_mix = (in_l != nullptr) ? (1.0f - 0.5f * expression_) : 0.0f;
    for (int32 i = 0; i < data.numSamples; ++i) {
        if (out_l) out_l[i] = in_l ? (in_l[i] * dry_mix) : 0.0f;
        if (out_r) out_r[i] = in_r ? (in_r[i] * dry_mix) : 0.0f;
    }

    const bool daw_playing = data.processContext && (data.processContext->state & ProcessContext::kPlaying);
    static bool s_prev_playing = false;
    if (daw_playing != s_prev_playing) {
        s_prev_playing = daw_playing;
        const double beat = data.processContext ? data.processContext->projectTimeMusic : 0.0;
        const double bpm = data.processContext ? data.processContext->tempo : 0.0;
        KUSEU_RT_LOG(Info, "vst3", daw_playing ? "transport_play" : "transport_stop",
                     beat, bpm, static_cast<int64_t>(data.numSamples), static_cast<int64_t>(sample_rate_));
    }
    if (session_ && daw_playing) {
        // Tempo-change-safe playhead in seconds:
        // 1. If a multi-movement TempoMap is published and projectTimeMusic is valid, integrate piecewise TempoMap.
        // 2. Otherwise use projectTimeSamples / sample_rate_ (true elapsed host samples — NEVER jumps on tempo changes!).
        double playhead_sec = 0.0;
        auto tmap = session_->timeline().load_tempo_map();
        if (tmap && (data.processContext->state & ProcessContext::kProjectTimeMusicValid)) {
            playhead_sec = tmap->beats_to_seconds(data.processContext->projectTimeMusic);
        } else {
            playhead_sec = static_cast<double>(data.processContext->projectTimeSamples) / sample_rate_;
        }
        session_->timeline().mix_into_seconds(
            playhead_sec, sample_rate_, out_l, out_r, data.numSamples, gain_ * expression_);
    }

    // Only play live sine audition monitor when DAW transport is stopped,
    // so MIDI notes placed on the DAW track for visual display never bleed over ANE vocal playback.
    if (!daw_playing && active_note_ >= 0 && active_vel_ > 0.0f) {
        const double midi = static_cast<double>(active_note_) + static_cast<double>(pitch_shift_);
        const double freq = 440.0 * std::pow(2.0, (midi - 69.0) / 12.0);
        const double inc = 2.0 * 3.14159265358979323846 * freq / sample_rate_;
        const float amp = 0.18f * active_vel_ * gain_ * expression_;
        for (int32 i = 0; i < data.numSamples; ++i) {
            const float s = amp * static_cast<float>(
                0.70 * std::sin(phase_) +
                0.22 * std::sin(2.0 * phase_) +
                0.08 * std::sin(3.0 * phase_));
            phase_ += inc;
            if (phase_ > 6.28318530717958647692) phase_ -= 6.28318530717958647692;
            if (out_l) out_l[i] += s;
            if (out_r) out_r[i] += s;
        }
    }

    if (session_) {
        float peak_l = 0.0f;
        float peak_r = 0.0f;
        for (int32 i = 0; i < data.numSamples; ++i) {
            if (out_l) peak_l = std::max(peak_l, std::fabs(out_l[i]));
            if (out_r) peak_r = std::max(peak_r, std::fabs(out_r[i]));
        }
        const bool playing = data.processContext && (data.processContext->state & ProcessContext::kPlaying);
        const double bpm = (data.processContext && (data.processContext->state & ProcessContext::kTempoValid) &&
                            data.processContext->tempo > 0.0)
                               ? data.processContext->tempo
                               : 0.0;
        const double beat = (data.processContext && (data.processContext->state & ProcessContext::kProjectTimeMusicValid))
                                ? data.processContext->projectTimeMusic
                                : 0.0;
        session_->update_daw_telemetry(playing, beat, bpm, peak_l, out_r ? peak_r : peak_l);
    }

    data.outputs[0].silenceFlags = 0;
    return kResultOk;
}

tresult PLUGIN_API KuSeuProcessor::getState(IBStream* state) {
    if (!state) return kResultFalse;
    IBStreamer streamer(state, kLittleEndian);
    streamer.writeInt32(4); // state version 4 (v3 params + self-contained JSON project state)
    streamer.writeFloat(gain_);
    streamer.writeFloat(expression_);
    streamer.writeFloat(breathiness_);
    streamer.writeFloat(tension_);
    streamer.writeFloat(pitch_shift_);
    streamer.writeInt32(diffusion_steps_);
    streamer.writeFloat(growl_);
    streamer.writeFloat(falsetto_);
    streamer.writeFloat(voicing_);

    const std::string json_state = session_ ? session_->serialize_project_state() : std::string{};
    const uint32 state_len = static_cast<uint32>(json_state.size());
    streamer.writeInt32u(state_len);
    if (state_len > 0) {
        streamer.writeRaw(json_state.data(), static_cast<TSize>(state_len));
    }
    return kResultOk;
}

tresult PLUGIN_API KuSeuProcessor::setState(IBStream* state) {
    if (!state) return kResultFalse;
    IBStreamer streamer(state, kLittleEndian);
    int32 ver = 0;
    if (!streamer.readInt32(ver) || (ver < 1 || ver > 4)) return kResultFalse;
    streamer.readFloat(gain_);
    streamer.readFloat(expression_);
    streamer.readFloat(breathiness_);
    streamer.readFloat(tension_);
    streamer.readFloat(pitch_shift_);
    streamer.readInt32(diffusion_steps_);
    if (ver >= 3) {
        streamer.readFloat(growl_);
        streamer.readFloat(falsetto_);
        streamer.readFloat(voicing_);
    }

    // Keep atomic mirrors in sync with restored DAW parameters
    p_breath_.store(breathiness_, std::memory_order_relaxed);
    p_tension_.store(tension_, std::memory_order_relaxed);
    p_pitch_.store(pitch_shift_, std::memory_order_relaxed);
    p_steps_.store(diffusion_steps_, std::memory_order_relaxed);
    p_growl_.store(growl_, std::memory_order_relaxed);
    p_falsetto_.store(falsetto_, std::memory_order_relaxed);
    p_voicing_.store(voicing_, std::memory_order_relaxed);

    if (session_) {
        if (ver >= 4) {
            constexpr uint32 kMaxStateBytes = 4u * 1024u * 1024u; // 4 MB sanity limit
            uint32 state_len = 0;
            if (streamer.readInt32u(state_len) && state_len > 0 && state_len <= kMaxStateBytes) {
                std::string payload(state_len, '\0');
                const TSize got = streamer.readRaw(payload.data(), static_cast<TSize>(state_len));
                if (got == static_cast<TSize>(state_len)) {
                    session_->restore_project_state(payload);
                }
            }
        } else {
            // Backward compatibility for v1 / v2 / v3 binary state streams
            std::string saved_name, saved_singer, saved_lang;
            if (ver >= 2) {
                if (char* s = streamer.readStr8()) { saved_name = s; delete[] s; }
                if (char* s = streamer.readStr8()) { saved_singer = s; delete[] s; }
                if (char* s = streamer.readStr8()) { saved_lang = s; delete[] s; }
                if (char* s = streamer.readStr8()) { delete[] s; } // saved build version
            }
            double bpm = 135.0;
            int32 n_notes = 0;
            if (streamer.readDouble(bpm) && streamer.readInt32(n_notes) && n_notes >= 0 && n_notes < 10000) {
                std::lock_guard<std::mutex> lk(session_->mutex());
                auto& proj = session_->project_locked();
                if (!saved_name.empty()) proj.name = std::move(saved_name);
                if (!saved_singer.empty()) proj.singer = std::move(saved_singer);
                if (!saved_lang.empty()) proj.default_lang = std::move(saved_lang);
                proj.bpm = bpm;
                proj.notes.clear();
                proj.notes.reserve(static_cast<size_t>(n_notes));
                for (int32 i = 0; i < n_notes; ++i) {
                    diffsinger::UstxNote n{};
                    n.id = i;
                    int32 ov = 0, n_ph = 0;
                    streamer.readInt64(n.position_ticks);
                    streamer.readInt64(n.duration_ticks);
                    streamer.readInt32(n.midi_note);
                    streamer.readFloat(n.pitch_offset);
                    streamer.readFloat(n.tension);
                    streamer.readFloat(n.breathiness);
                    streamer.readInt32(ov);
                    n.has_phoneme_override = (ov != 0);
                    if (char* lyr = streamer.readStr8()) { n.lyric = lyr; delete[] lyr; }
                    streamer.readInt32(n_ph);
                    for (int32 p = 0; p < n_ph && p < 32; ++p) {
                        diffsinger::PhonemeSlot slot{};
                        if (char* sym = streamer.readStr8()) { slot.symbol = sym; delete[] sym; }
                        streamer.readFloat(slot.duration_ratio);
                        slot.is_vowel = diffsinger::DictionaryPhonemizer::is_vowel(slot.symbol);
                        n.phonemes.push_back(std::move(slot));
                    }
                    proj.notes.push_back(std::move(n));
                }
            }
        }
    }
    return kResultOk;
}

} // namespace kuseu::vst3
