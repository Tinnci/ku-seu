// Native in-process VST3 AudioEffect skeleton for ku-seu.
// Build with: cmake -B build -G Ninja -DKUSEU_BUILD_VST3=ON -DVST3_SDK_ROOT=/path/to/vst3sdk

#include "kuseu/dsp/phrase_buffer.hpp"
#include "kuseu/vst3/plugin_ids.hpp"

#include <atomic>

#ifdef KUSEU_HAS_VST3_SDK
#include "public.sdk/source/vst/vstaudioeffect.h"
#include "pluginterfaces/vst/ivstprocesscontext.h"
#endif

namespace kuseu::vst3 {

class KuSeuAudioEngine {
public:
    dsp::LockFreePhraseTimeline& timeline() noexcept { return timeline_; }

    // Called from Steinberg::Vst::AudioEffect::process(ProcessData& data) on the DAW audio thread.
    void process_block(int64_t project_time_samples, float* out_l, float* out_r, int32_t num_samples) noexcept {
        if (out_l) {
            for (int32_t i = 0; i < num_samples; ++i) out_l[i] = 0.0f;
        }
        if (out_r) {
            for (int32_t i = 0; i < num_samples; ++i) out_r[i] = 0.0f;
        }
        timeline_.mix_into(project_time_samples, out_l, out_r, num_samples, gain_.load(std::memory_order_relaxed));
    }

    void set_gain(float g) noexcept { gain_.store(g, std::memory_order_relaxed); }

private:
    dsp::LockFreePhraseTimeline timeline_;
    std::atomic<float> gain_{1.0f};
};

} // namespace kuseu::vst3
