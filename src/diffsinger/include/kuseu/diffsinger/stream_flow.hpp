#pragma once

#include "kuseu/dsp/nsf_source.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <vector>

namespace kuseu::diffsinger {

// Experimental StreamFlow Causal Streaming Vocal Frame Synthesizer (NeurIPS StreamFlow paradigm):
// Accepts live MIDI / F0 / expression control frames and synthesizes low-latency causal audio
// chunks (default chunk_frames = 4 -> 46.4 ms @ 44.1 kHz / hop 512) into a lock-free SPSC ring buffer.
struct StreamControlFrame {
    float f0_hz = 0.0f;      // 0 = unvoiced / silence
    float velocity = 1.0f;   // [0..1]
    float tension = 0.0f;    // [-1..+1]
    float breathiness = 0.0f;// [-1..+1]
    int vowel_idx = 0;       // 0:a, 1:e, 2:i, 3:o, 4:u
};

class CausalStreamSynth {
public:
    explicit CausalStreamSynth(int sample_rate = 44100, int hop_size = 512, int chunk_frames = 4)
        : sr_(sample_rate), hop_(hop_size), chunk_frames_(std::max(1, chunk_frames)),
          ring_(static_cast<size_t>(sample_rate) * 2, 0.0f) {}

    double algorithmic_latency_ms() const noexcept {
        return (static_cast<double>(chunk_frames_ * hop_) / static_cast<double>(sr_)) * 1000.0;
    }

    // Push a single causal control frame; automatically synthesizes & enqueues PCM every chunk_frames_.
    void push_frame(const StreamControlFrame& frame) {
        pending_.push_back(frame);
        if (static_cast<int>(pending_.size()) >= chunk_frames_) {
            flush_chunk();
        }
    }

    // Wait-free read from DAW audio thread. Returns number of samples popped.
    size_t pop_audio(float* out_l, float* out_r, size_t num_samples, float gain = 1.0f) noexcept {
        const size_t cap = ring_.size();
        size_t r = read_pos_.load(std::memory_order_relaxed);
        const size_t w = write_pos_.load(std::memory_order_acquire);
        size_t avail = (w >= r) ? (w - r) : (cap - r + w);
        const size_t take = std::min(num_samples, avail);
        for (size_t i = 0; i < take; ++i) {
            const float s = ring_[(r + i) % cap] * gain;
            if (out_l) out_l[i] += s;
            if (out_r) out_r[i] += s;
        }
        read_pos_.store((r + take) % cap, std::memory_order_release);
        return take;
    }

    size_t available_samples() const noexcept {
        const size_t cap = ring_.size();
        const size_t r = read_pos_.load(std::memory_order_acquire);
        const size_t w = write_pos_.load(std::memory_order_acquire);
        return (w >= r) ? (w - r) : (cap - r + w);
    }

private:
    void flush_chunk() {
        const int nf = static_cast<int>(pending_.size());
        if (nf <= 0) return;

        std::vector<float> f0s(static_cast<size_t>(nf));
        float avg_vel = 0.0f;
        for (int i = 0; i < nf; ++i) {
            f0s[static_cast<size_t>(i)] = pending_[static_cast<size_t>(i)].f0_hz;
            avg_vel += pending_[static_cast<size_t>(i)].velocity;
        }
        avg_vel /= static_cast<float>(nf);

        dsp::NsfSourceConfig cfg;
        cfg.sample_rate = sr_;
        cfg.hop_size = hop_;
        cfg.mini_nsf = true;
        cfg.sine_amp = 0.25f * std::clamp(avg_vel, 0.05f, 1.0f);
        auto chunk_pcm = dsp::synthesize_nsf_source(f0s.data(), nf, cfg, ++seed_);

        // Apply gentle 2-pole vocal formant resonance filter (causal, state-preserving across chunks)
        const int vidx = std::clamp(pending_.back().vowel_idx, 0, 4);
        static constexpr float kF1[5] = {730.0f, 530.0f, 270.0f, 570.0f, 300.0f};
        const float f1 = kF1[vidx];
        const float r_pole = 0.92f;
        const float a1 = -2.0f * r_pole * std::cos(6.2831853f * f1 / static_cast<float>(sr_));
        const float a2 = r_pole * r_pole;

        const size_t cap = ring_.size();
        size_t w = write_pos_.load(std::memory_order_relaxed);
        for (float x : chunk_pcm) {
            const float y = (1.0f - r_pole) * x - a1 * z1_ - a2 * z2_;
            z2_ = z1_;
            z1_ = y;
            ring_[w] = std::clamp(y, -0.95f, 0.95f);
            w = (w + 1) % cap;
        }
        write_pos_.store(w, std::memory_order_release);
        pending_.clear();
    }

    int sr_ = 44100;
    int hop_ = 512;
    int chunk_frames_ = 4;
    uint32_t seed_ = 1;
    float z1_ = 0.0f, z2_ = 0.0f;
    std::vector<StreamControlFrame> pending_;
    std::vector<float> ring_;
    std::atomic<size_t> read_pos_{0};
    std::atomic<size_t> write_pos_{0};
};

} // namespace kuseu::diffsinger
