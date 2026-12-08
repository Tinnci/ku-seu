#pragma once

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <memory>
#include <vector>

namespace kuseu::dsp {

struct TempoEvent {
    int64_t position_ticks = 0; // 480 TPQ
    double bpm = 120.0;
};

// Piecewise-constant tempo map supporting multi-movement tempo changes (e.g. 120 -> 90 -> 140 BPM)
// with exact continuous tick/beat <-> seconds integration (zero playhead jump across tempo changes).
class TempoMap {
public:
    explicit TempoMap(double initial_bpm = 120.0) {
        events_.push_back({0, std::max(10.0, initial_bpm)});
    }

    void set_events(std::vector<TempoEvent> evs) {
        if (evs.empty()) {
            events_ = {{0, 120.0}};
            return;
        }
        std::sort(evs.begin(), evs.end(), [](const TempoEvent& a, const TempoEvent& b) {
            return a.position_ticks < b.position_ticks;
        });
        events_.clear();
        for (const auto& e : evs) {
            double clamped = std::max(10.0, e.bpm);
            if (!events_.empty() && events_.back().position_ticks == e.position_ticks) {
                events_.back().bpm = clamped;
            } else {
                events_.push_back({std::max<int64_t>(0, e.position_ticks), clamped});
            }
        }
        if (events_.front().position_ticks > 0) {
            events_.insert(events_.begin(), {0, events_.front().bpm});
        }
    }

    const std::vector<TempoEvent>& events() const noexcept { return events_; }

    double bpm_at_tick(int64_t tick) const noexcept {
        if (events_.empty()) return 120.0;
        double cur = events_.front().bpm;
        for (const auto& e : events_) {
            if (e.position_ticks > tick) break;
            cur = e.bpm;
        }
        return cur;
    }

    // Exact piecewise integral of ticks (480 TPQ) -> seconds from beat 0.
    double ticks_to_seconds(double ticks) const noexcept {
        if (ticks <= 0.0) return 0.0;
        if (events_.empty()) return (ticks / 480.0) * (60.0 / 120.0);
        double sec = 0.0;
        for (size_t i = 0; i < events_.size(); ++i) {
            const double seg_start = static_cast<double>(events_[i].position_ticks);
            const double seg_end = (i + 1 < events_.size())
                                       ? static_cast<double>(events_[i + 1].position_ticks)
                                       : ticks;
            if (ticks <= seg_start) break;
            const double dt = std::min(ticks, seg_end) - seg_start;
            if (dt > 0.0) {
                sec += (dt / 480.0) * (60.0 / events_[i].bpm);
            }
            if (ticks <= seg_end) break;
        }
        return sec;
    }

    double beats_to_seconds(double beats) const noexcept {
        return ticks_to_seconds(beats * 480.0);
    }

private:
    std::vector<TempoEvent> events_;
};

// Immutable rendered phrase buffer swapped atomically between background ANE worker
// and real-time VST3 IAudioProcessor::process() audio thread (zero locks on audio thread).
struct RenderedPhrase {
    int64_t start_sample = 0;   // At phrase->sample_rate (44.1 kHz)
    double start_sec = 0.0;     // Exact timeline anchor in seconds (including lead pad)
    double musical_start_sec = 0.0; // Musical note span start (without lead/tail pad)
    double musical_end_sec = 0.0;   // Musical note span end (without lead/tail pad)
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

    // Merge/replace a single rendered phrase into the active timeline without wiping other phrases.
    // Overlap is tested on the musical note span [musical_start_sec, musical_end_sec] (when set)
    // so adjacent phrases' silent lead/tail pads never evict each other!
    void merge_phrase(std::shared_ptr<const RenderedPhrase> phrase) {
        if (!phrase || phrase->mono_pcm.empty()) return;
        const auto span_of = [](const RenderedPhrase& r) -> std::pair<double, double> {
            if (r.musical_end_sec > r.musical_start_sec) {
                return {r.musical_start_sec, r.musical_end_sec};
            }
            const double dur = static_cast<double>(r.mono_pcm.size()) / std::max(1, r.sample_rate);
            return {r.start_sec, r.start_sec + dur};
        };
        const auto [p_start, p_end] = span_of(*phrase);
        PhraseList next;
        if (auto cur = std::atomic_load_explicit(&active_, std::memory_order_acquire)) {
            next.reserve(cur->size() + 1);
            for (const auto& existing : *cur) {
                if (!existing || existing->mono_pcm.empty()) continue;
                const auto [e_start, e_end] = span_of(*existing);
                // Keep non-overlapping phrases (0.02s tolerance for exact note boundary adjacency)
                if (e_end <= p_start + 0.02 || e_start >= p_end - 0.02) {
                    next.push_back(existing);
                }
            }
        }
        next.push_back(std::move(phrase));
        std::sort(next.begin(), next.end(), [](const auto& a, const auto& b) {
            return a->start_sec < b->start_sec;
        });
        publish(std::move(next));
    }

    size_t phrase_count() const noexcept {
        auto cur = std::atomic_load_explicit(&active_, std::memory_order_acquire);
        return cur ? cur->size() : 0;
    }

    void publish_tempo_map(TempoMap map) {
        auto snapshot = std::make_shared<const TempoMap>(std::move(map));
        std::atomic_store_explicit(&tempo_map_, std::move(snapshot), std::memory_order_release);
    }

    std::shared_ptr<const TempoMap> load_tempo_map() const noexcept {
        return std::atomic_load_explicit(&tempo_map_, std::memory_order_acquire);
    }

    // Wait-free real-time audio mixer with automatic host sample-rate resampling (44.1 / 48 / 96 kHz).
    void mix_into_seconds(double playhead_sec,
                          double host_sample_rate,
                          float* out_l,
                          float* out_r,
                          int32_t num_samples,
                          float gain = 1.0f) const noexcept {
        auto snapshot = std::atomic_load_explicit(&active_, std::memory_order_acquire);
        if (!snapshot || host_sample_rate <= 0.0 || num_samples <= 0) return;

        const double block_dur = static_cast<double>(num_samples) / host_sample_rate;
        const double block_end = playhead_sec + block_dur;

        for (const auto& phrase : *snapshot) {
            if (!phrase || phrase->mono_pcm.empty() || phrase->sample_rate <= 0) continue;
            const double p_sr = static_cast<double>(phrase->sample_rate);
            const double p_start = (phrase->start_sec > 0.0 || phrase->start_sample == 0)
                                       ? phrase->start_sec
                                       : static_cast<double>(phrase->start_sample) / p_sr;
            const double p_end = p_start + static_cast<double>(phrase->mono_pcm.size()) / p_sr;
            if (p_end <= playhead_sec || p_start >= block_end) continue;

            const size_t pcm_len = phrase->mono_pcm.size();
            const float* pcm = phrase->mono_pcm.data();

            // Fast exact 1:1 path when host sample rate matches vocoder sample rate (44.1 kHz)
            if (std::fabs(host_sample_rate - p_sr) < 0.5) {
                const int64_t playhead_s = static_cast<int64_t>(std::llround(playhead_sec * p_sr));
                const int64_t p_start_s = static_cast<int64_t>(std::llround(p_start * p_sr));
                const int64_t overlap_s0 = std::max(playhead_s, p_start_s);
                const int64_t overlap_s1 = std::min(playhead_s + num_samples,
                                                    p_start_s + static_cast<int64_t>(pcm_len));
                for (int64_t s = overlap_s0; s < overlap_s1; ++s) {
                    const float v = pcm[static_cast<size_t>(s - p_start_s)] * gain;
                    const auto idx = static_cast<size_t>(s - playhead_s);
                    if (out_l) out_l[idx] += v;
                    if (out_r) out_r[idx] += v;
                }
            } else {
                // Wait-free linear interpolation resampling for 48 kHz / 88.2 kHz / 96 kHz hosts
                const double step = p_sr / host_sample_rate;
                double src_pos = (playhead_sec - p_start) * p_sr;
                for (int32_t i = 0; i < num_samples; ++i, src_pos += step) {
                    if (src_pos < 0.0) continue;
                    const size_t i0 = static_cast<size_t>(src_pos);
                    if (i0 >= pcm_len) break;
                    const size_t i1 = (i0 + 1 < pcm_len) ? (i0 + 1) : i0;
                    const float frac = static_cast<float>(src_pos - static_cast<double>(i0));
                    const float v = (pcm[i0] + frac * (pcm[i1] - pcm[i0])) * gain;
                    if (out_l) out_l[i] += v;
                    if (out_r) out_r[i] += v;
                }
            }
        }
    }

    // Legacy 44.1 kHz sample-indexed helper (forwards to mix_into_seconds).
    void mix_into(int64_t playhead_sample, float* out_l, float* out_r, int32_t num_samples, float gain = 1.0f) const noexcept {
        mix_into_seconds(static_cast<double>(playhead_sample) / 44100.0, 44100.0, out_l, out_r, num_samples, gain);
    }

private:
    std::shared_ptr<PhraseList> active_;
    std::shared_ptr<const TempoMap> tempo_map_;
};

} // namespace kuseu::dsp
