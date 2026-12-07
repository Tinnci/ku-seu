#pragma once

#include "kuseu/diffsinger/full_engine.hpp"
#include "kuseu/diffsinger/ustx.hpp"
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

    std::mutex& mutex() noexcept { return mu_; }
    diffsinger::UstxProject& project_locked() noexcept { return project_; }
    const diffsinger::FullSynthStats& last_stats_locked() const noexcept { return last_stats_; }

private:
    std::mutex mu_;
    diffsinger::FullDiffSingerEngine engine_;
    diffsinger::UstxProject project_;
    diffsinger::GlobalSynthParams synth_params_{};
    diffsinger::FullSynthStats last_stats_{};
    dsp::LockFreePhraseTimeline timeline_;
    std::atomic<uint64_t> revision_{0};
};

// Lightweight zero-dependency local HTTP/JSON server (127.0.0.1:59990) embedded in ku-seu.vst3.
class AgentHttpServer {
public:
    explicit AgentHttpServer(std::shared_ptr<VocalSession> session, uint16_t port = 59990);
    ~AgentHttpServer();

    bool start();
    void stop();
    uint16_t port() const noexcept { return port_; }
    bool is_running() const noexcept { return running_.load(std::memory_order_acquire); }

private:
    void serve_loop();

    std::shared_ptr<VocalSession> session_;
    uint16_t port_ = 59990;
    int listen_fd_ = -1;
    std::atomic<bool> running_{false};
    std::thread worker_;
};

// Process-wide shared VocalSession so split VST3 Processor + EditController + AgentHttpServer
// share live phoneme configs, notes, and rendered ANE audio seamlessly.
std::shared_ptr<VocalSession> global_session();

} // namespace kuseu::agent
