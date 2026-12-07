#include "kuseu_processor.hpp"

#include "kuseu/ane/ane_runtime.hpp"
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
    if (agent_server_) agent_server_->stop();
    if (ane_worker_.joinable()) ane_worker_.join();
}

tresult PLUGIN_API KuSeuProcessor::initialize(FUnknown* context) {
    tresult res = AudioEffect::initialize(context);
    if (res != kResultOk) return res;

    addAudioOutput(STR16("Stereo Out"), SpeakerArr::kStereo);
    addEventInput(STR16("MIDI In"), 16);

    // Start embedded Agentic HTTP/JSON Server on 127.0.0.1:59990 for kuseu-cli & AI agents
    agent_server_ = std::make_unique<agent::AgentHttpServer>(session_, 59990);
    agent_server_->start();

    // Non-blocking background initialization of Chiaki voicebank + ANE vocoder + initial phrase render
    ane_worker_ = std::thread([this]() {
        namespace fs = std::filesystem;
        const char* home = std::getenv("HOME");
        if (!home) return;
        const fs::path vb_dir = fs::path(home) / "Library/OpenUtau/Singers/Chiaki";
        const fs::path voc_dir = fs::path(home) / "dev/ku-seu/.cache/chiaki_vocoder_t32";
        const fs::path ustx_path = fs::path(home) / "Composer/resources/OurTime_OpenUtau.ustx";

        if (session_->init(vb_dir, voc_dir, ustx_path)) {
            // Pre-render opening 12 notes of Our Time via full C++ DiffSinger + M6 ANE Vocoder
            session_->handle_http_request("POST", "/v1/render", "{\"start_note\":0,\"count\":12,\"steps\":20}");
            ane_ready_.store(true, std::memory_order_release);
        }
    });

    return kResultOk;
}

tresult PLUGIN_API KuSeuProcessor::terminate() {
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
                    switch (q->getParameterId()) {
                        case kParamGain:           gain_ = static_cast<float>(val); break;
                        case kParamExpression:     expression_ = static_cast<float>(val); break;
                        case kParamBreathiness:    breathiness_ = static_cast<float>(val * 2.0 - 1.0); break;
                        case kParamTension:        tension_ = static_cast<float>(val * 2.0 - 1.0); break;
                        case kParamPitchShift:     pitch_shift_ = static_cast<float>(val * 24.0 - 12.0); break;
                        case kParamDiffusionSteps: diffusion_steps_ = static_cast<int>(1 + val * 49.0); break;
                        default: break;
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

    for (int32 i = 0; i < data.numSamples; ++i) {
        if (out_l) out_l[i] = 0.0f;
        if (out_r) out_r[i] = 0.0f;
    }

    if (session_ && data.processContext && (data.processContext->state & ProcessContext::kPlaying)) {
        const double bpm = (data.processContext->state & ProcessContext::kTempoValid && data.processContext->tempo > 0.0)
                               ? data.processContext->tempo
                               : 135.0;
        const int64_t playhead_44k = (data.processContext->state & ProcessContext::kProjectTimeMusicValid)
                                         ? static_cast<int64_t>(data.processContext->projectTimeMusic * (60.0 / bpm) * 44100.0)
                                         : data.processContext->projectTimeSamples;
        session_->timeline().mix_into(playhead_44k, out_l, out_r, data.numSamples, gain_ * expression_);
    }

    if (active_note_ >= 0 && active_vel_ > 0.0f) {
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

    data.outputs[0].silenceFlags = 0;
    return kResultOk;
}

} // namespace kuseu::vst3
