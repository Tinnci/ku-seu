#pragma once

#include "kuseu/diffsinger/full_engine.hpp"
#include "kuseu/diffsinger/hifisampler.hpp"
#include "kuseu/diffsinger/ustx.hpp"
#include "kuseu/diffsinger/vocal_import.hpp"
#include "kuseu/dsp/phrase_buffer.hpp"

#include <atomic>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <thread>

namespace kuseu::agent {

// Thread-safe shared vocal session state accessed by:
//   1. VST3 Processor (reads timeline lock-free on audio thread)
//   2. Metal UI (reads/edits notes, phonemes, expression lanes)
//   3. Agentic HTTP/JSON Server (allows AI agents & kuseu-cli to inspect/configure phonemes & trigger ANE renders)
class VocalSession {
public:
    bool init(const std::filesystem::path& voicebank_dir,
              const std::filesystem::path& compiled_ane_vocoder_dir,
              const std::filesystem::path& initial_ustx = {});

    std::string handle_http_request(const std::string& method,
                                    const std::string& path,
                                    const std::string& body);

    dsp::LockFreePhraseTimeline& timeline() noexcept { return timeline_; }
    diffsinger::FullDiffSingerEngine& engine() noexcept { return engine_; }

    // Revision counter incremented whenever notes/phonemes/render change (for UI auto-refresh)
    uint64_t revision() const noexcept { return revision_.load(std::memory_order_acquire); }

    // Self-contained JSON project state serialization/restoration (used by VST3 State v4)
    std::string serialize_project_state() const;
    bool restore_project_state(const std::string& json);

    // Lock-free RT-safe render preemption counter (called from VST3 audio thread on knob turns)
    uint64_t cancel_renders() noexcept { return render_gen_.fetch_add(1, std::memory_order_acq_rel) + 1; }

    std::mutex& mutex() noexcept { return mu_; }
    diffsinger::UstxProject& project_locked() noexcept { return project_; }
    const diffsinger::FullSynthStats& last_stats_locked() const noexcept { return last_stats_; }

    // Lock-free DAW transport & audio meter telemetry written by VST3 audio thread, read by Metal UI
    void update_daw_telemetry(bool playing, double beat, double bpm, float peak_l, float peak_r) noexcept {
        daw_playing_.store(playing, std::memory_order_relaxed);
        daw_beat_.store(beat, std::memory_order_relaxed);
        if (bpm > 10.0) daw_bpm_.store(bpm, std::memory_order_relaxed);
        // Hold peak until UI reads & decays, or take max
        float prev_l = daw_peak_l_.load(std::memory_order_relaxed);
        if (peak_l > prev_l) daw_peak_l_.store(peak_l, std::memory_order_relaxed);
        float prev_r = daw_peak_r_.load(std::memory_order_relaxed);
        if (peak_r > prev_r) daw_peak_r_.store(peak_r, std::memory_order_relaxed);
        daw_connected_.store(true, std::memory_order_relaxed);
    }

    bool daw_connected() const noexcept { return daw_connected_.load(std::memory_order_relaxed); }
    bool daw_playing() const noexcept { return daw_playing_.load(std::memory_order_relaxed); }
    double daw_beat() const noexcept { return daw_beat_.load(std::memory_order_relaxed); }
    double daw_bpm() const noexcept { return daw_bpm_.load(std::memory_order_relaxed); }
    float take_daw_peak_l() noexcept { return daw_peak_l_.exchange(0.0f, std::memory_order_relaxed); }
    float take_daw_peak_r() noexcept { return daw_peak_r_.exchange(0.0f, std::memory_order_relaxed); }

private:
    mutable std::mutex mu_;
    diffsinger::FullDiffSingerEngine engine_;
    diffsinger::AneHiFiSampler hifisampler_;
    diffsinger::UstxProject project_;
    diffsinger::GlobalSynthParams synth_params_{};
    diffsinger::FullSynthStats last_stats_{};
    dsp::LockFreePhraseTimeline timeline_;
    std::atomic<uint64_t> revision_{0};
    std::atomic<uint64_t> render_gen_{0};

    std::atomic<bool> daw_connected_{false};
    std::atomic<bool> daw_playing_{false};
    std::atomic<double> daw_beat_{0.0};
    std::atomic<double> daw_bpm_{135.0};
    std::atomic<float> daw_peak_l_{0.0f};
    std::atomic<float> daw_peak_r_{0.0f};
};

// Lightweight zero-dependency local HTTP/JSON server (127.0.0.1:59990) embedded in ku-seu.vst3.
class AgentHttpServer {
public:
    explicit AgentHttpServer(std::shared_ptr<VocalSession> session, uint16_t port = 59990);
    ~AgentHttpServer();

    bool start();
    void stop();
    uint16_t port() const noexcept { return port_; }
    uint16_t bound_port() const noexcept { return bound_port_.load(std::memory_order_acquire); }
    bool is_running() const noexcept { return running_.load(std::memory_order_acquire); }

private:
    void serve_loop();

    std::shared_ptr<VocalSession> session_;
    uint16_t port_ = 59990;
    std::atomic<uint16_t> bound_port_{0};
    int listen_fd_ = -1;
    std::atomic<bool> running_{false};
    std::thread worker_;
};

// Process-wide shared VocalSession so split VST3 Processor + EditController + AgentHttpServer
// share live phoneme configs, notes, and rendered ANE audio seamlessly.
std::shared_ptr<VocalSession> global_session();

} // namespace kuseu::agent
