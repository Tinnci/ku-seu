#include "kuseu_processor.hpp"

#include "kuseu/ane/ane_runtime.hpp"
#include "pluginterfaces/vst/ivstevents.h"
#include "pluginterfaces/vst/ivstparameterchanges.h"
#include "pluginterfaces/vst/ivstprocesscontext.h"

#include <cmath>

namespace kuseu::vst3 {

using namespace Steinberg;
using namespace Steinberg::Vst;

KuSeuProcessor::KuSeuProcessor() {
    setControllerClass(FUID(kControllerUid[0], kControllerUid[1], kControllerUid[2], kControllerUid[3]));
}

tresult PLUGIN_API KuSeuProcessor::initialize(FUnknown* context) {
    tresult res = AudioEffect::initialize(context);
    if (res != kResultOk) return res;

    addAudioOutput(STR16("Stereo Out"), SpeakerArr::kStereo);
    addEventInput(STR16("MIDI In"), 16);

    // Warm-init private ANE runtime in-process (non-blocking)
    ane::AneRuntime::instance().init();
    return kResultOk;
}

tresult PLUGIN_API KuSeuProcessor::terminate() {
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
    // 1. Apply parameter changes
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

    // 2. Process incoming MIDI events (for instant auditioning)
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

    // 3. Mix lock-free ANE-rendered phrase timeline synced to DAW transport
    if (data.processContext && (data.processContext->state & ProcessContext::kPlaying)) {
        timeline_.mix_into(data.processContext->projectTimeSamples, out_l, out_r,
                           data.numSamples, gain_ * expression_);
    }

    // 4. Mix subtle zero-latency vocal-formant audition monitor if MIDI note is held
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
