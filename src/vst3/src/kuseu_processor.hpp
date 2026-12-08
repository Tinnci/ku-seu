#pragma once

#include "kuseu/agent/agent_server.hpp"
#include "kuseu/vst3/plugin_ids.hpp"
#include "public.sdk/source/vst/vstaudioeffect.h"

#include <atomic>
#include <memory>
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
    Steinberg::uint32 PLUGIN_API getLatencySamples() SMTG_OVERRIDE { return 0; }
    Steinberg::tresult PLUGIN_API setState(Steinberg::IBStream* state) SMTG_OVERRIDE;
    Steinberg::tresult PLUGIN_API getState(Steinberg::IBStream* state) SMTG_OVERRIDE;

private:
    std::shared_ptr<agent::VocalSession> session_;
    std::unique_ptr<agent::AgentHttpServer> agent_server_;
    double sample_rate_ = 44100.0;

    // Real-time parameters
    float gain_ = 0.85f;
    float expression_ = 1.0f;
    float breathiness_ = 0.0f;
    float tension_ = 0.0f;
    float pitch_shift_ = 0.0f;
    int diffusion_steps_ = 20;
    float growl_ = 0.0f;
    float falsetto_ = 0.0f;
    float voicing_ = 1.0f;

    // Lightweight MIDI monitor voice
    int active_note_ = -1;
    float active_vel_ = 0.0f;
    double phase_ = 0.0;

    // Background ANE synthesis worker + RT-safe atomic parameter-change bridge
    std::thread ane_worker_;
    std::atomic<bool> ane_ready_{false};
    std::atomic<bool> stop_worker_{false};
    std::atomic<uint64_t> param_gen_{0};
    std::atomic<float> p_breath_{0.0f};
    std::atomic<float> p_tension_{0.0f};
    std::atomic<float> p_pitch_{0.0f};
    std::atomic<int> p_steps_{20};
    std::atomic<float> p_growl_{0.0f};
    std::atomic<float> p_falsetto_{0.0f};
    std::atomic<float> p_voicing_{1.0f};
};

} // namespace kuseu::vst3
