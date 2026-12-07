#pragma once

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <memory>
#include <vector>

namespace kuseu::dsp {

// Immutable rendered phrase buffer swapped atomically between background ANE worker
// and real-time VST3 IAudioProcessor::process() audio thread (zero locks on audio thread).
struct RenderedPhrase {
    int64_t start_sample = 0;
    int32_t sample_rate = 44100;
    std::vector<float> mono_pcm;
};

class LockFreePhraseTimeline {
public:
    using PhraseList = std::vector<std::shared_ptr<const RenderedPhrase>>;

    // Called from background ANE render worker thread after vocoder finishes a phrase.
    void publish(PhraseList next) {
        auto snapshot = std::make_shared<PhraseList>(std::move(next));
        std::atomic_store_explicit(&active_, std::move(snapshot), std::memory_order_release);
    }

    // Called on real-time DAW audio thread — wait-free read, zero allocations.
    void mix_into(int64_t playhead_sample, float* out_l, float* out_r, int32_t num_samples, float gain = 1.0f) const noexcept {
        auto snapshot = std::atomic_load_explicit(&active_, std::memory_order_acquire);
        if (!snapshot) return;

        const int64_t block_end = playhead_sample + num_samples;
        for (const auto& phrase : *snapshot) {
            if (!phrase || phrase->mono_pcm.empty()) continue;
            const int64_t p_start = phrase->start_sample;
            const int64_t p_end = p_start + static_cast<int64_t>(phrase->mono_pcm.size());
            if (p_end <= playhead_sample || p_start >= block_end) continue;

            const int64_t overlap_start = std::max(playhead_sample, p_start);
            const int64_t overlap_end = std::min(block_end, p_end);
            for (int64_t s = overlap_start; s < overlap_end; ++s) {
                const float v = phrase->mono_pcm[static_cast<size_t>(s - p_start)] * gain;
                const auto idx = static_cast<size_t>(s - playhead_sample);
                if (out_l) out_l[idx] += v;
                if (out_r) out_r[idx] += v;
            }
        }
    }

private:
    std::shared_ptr<PhraseList> active_;
};

} // namespace kuseu::dsp
