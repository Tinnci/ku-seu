#pragma once

#include "kuseu/dsp/phrase_buffer.hpp"
#include "kuseu/vst3/plugin_ids.hpp"
#include "public.sdk/source/vst/vstaudioeffect.h"

#include <atomic>
#include <thread>

namespace kuseu::vst3 {

class KuSeuProcessor : public Steinberg::Vst::AudioEffect {
public:
    KuSeuProcessor();
    ~KuSeuProcessor() override;

    static Steinberg::FUnknown* createInstance(void*) {
        return static_cast<Steinberg::Vst::IAudioProcessor*>(new KuSeuProcessor());
    }

    Steinberg::tresult PLUGIN_API initialize(Steinberg::FUnknown* context) SMTG_OVERRIDE;
    Steinberg::tresult PLUGIN_API terminate() SMTG_OVERRIDE;
    Steinberg::tresult PLUGIN_API setActive(Steinberg::TBool state) SMTG_OVERRIDE;
    Steinberg::tresult PLUGIN_API setupProcessing(Steinberg::Vst::ProcessSetup& newSetup) SMTG_OVERRIDE;
    Steinberg::tresult PLUGIN_API canProcessSampleSize(Steinberg::int32 symbolicSampleSize) SMTG_OVERRIDE;
    Steinberg::tresult PLUGIN_API process(Steinberg::Vst::ProcessData& data) SMTG_OVERRIDE;

private:
    dsp::LockFreePhraseTimeline timeline_;
    double sample_rate_ = 44100.0;

    // Real-time parameters
    float gain_ = 0.85f;
    float expression_ = 1.0f;
    float breathiness_ = 0.0f;
    float tension_ = 0.0f;
    float pitch_shift_ = 0.0f;
    int diffusion_steps_ = 20;

    // Lightweight MIDI monitor voice (zero-latency auditioning while ANE renders)
    int active_note_ = -1;
    float active_vel_ = 0.0f;
    double phase_ = 0.0;

    // Background ANE synthesis worker (never blocks DAW audio/UI thread)
    std::thread ane_worker_;
    std::atomic<bool> ane_ready_{false};
};

} // namespace kuseu::vst3
