#pragma once

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#if defined(__APPLE__)
#include <os/log.h>
#endif

namespace kuseu::log {

enum class Level : uint8_t {
    Trace = 0,
    Debug = 1,
    Info  = 2,
    Warn  = 3,
    Error = 4,
};

inline const char* level_name(Level l) {
    switch (l) {
        case Level::Trace: return "TRACE";
        case Level::Debug: return "DEBUG";
        case Level::Info:  return "INFO";
        case Level::Warn:  return "WARN";
        case Level::Error: return "ERROR";
    }
    return "INFO";
}

inline Level parse_level(const std::string& s, Level fallback = Level::Info) {
    std::string lo = s;
    for (char& c : lo) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    if (lo == "trace") return Level::Trace;
    if (lo == "debug") return Level::Debug;
    if (lo == "info")  return Level::Info;
    if (lo == "warn" || lo == "warning") return Level::Warn;
    if (lo == "error" || lo == "err") return Level::Error;
    return fallback;
}

inline std::string json_escape(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 8);
    for (unsigned char c : s) {
        switch (c) {
            case '"':  out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (c < 0x20) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", c);
                    out += buf;
                } else {
                    out.push_back(static_cast<char>(c));
                }
        }
    }
    return out;
}

// Fixed-size POD event for Real-Time Audio Thread (zero-alloc, zero-lock SPSC)
struct RtLogEvent {
    int64_t epoch_ms = 0;
    uint8_t level = static_cast<uint8_t>(Level::Info);
    char mod[15]{};
    char event[32]{};
    double v0 = 0.0;
    double v1 = 0.0;
    int64_t i0 = 0;
    int64_t i1 = 0;
};

class Logger {
public:
    static constexpr size_t kRtRingCap = 512;   // Power of 2
    static constexpr size_t kMemRingCap = 512;

    static Logger& instance() {
        static Logger s_inst;
        return s_inst;
    }

    uint64_t next_trace_id() {
        return trace_seq_.fetch_add(1, std::memory_order_relaxed);
    }

    Level level() const {
        return static_cast<Level>(min_level_.load(std::memory_order_relaxed));
    }

    void set_level(Level l) {
        min_level_.store(static_cast<uint8_t>(l), std::memory_order_relaxed);
    }

    void set_stderr_enabled(bool en) {
        stderr_enabled_.store(en, std::memory_order_relaxed);
    }

    void set_max_file_bytes(size_t bytes) {
        std::lock_guard<std::mutex> lk(mu_);
        max_file_bytes_ = std::max<size_t>(1024, bytes);
    }

    void set_log_file_path(const std::filesystem::path& p) {
        std::lock_guard<std::mutex> lk(mu_);
        if (file_.is_open()) file_.close();
        log_path_ = p;
        cur_file_bytes_ = 0;
        open_file_locked();
    }

    std::filesystem::path log_file_path() const {
        std::lock_guard<std::mutex> lk(mu_);
        return log_path_;
    }

    // Strictly Real-Time Safe (zero heap allocation, zero mutex, zero syscall, < 50 ns)
    bool rt_push(Level lvl, const char* mod, const char* event,
                 double v0 = 0.0, double v1 = 0.0, int64_t i0 = 0, int64_t i1 = 0) noexcept {
        if (static_cast<uint8_t>(lvl) < min_level_.load(std::memory_order_relaxed)) return false;
        const uint32_t head = rt_head_.load(std::memory_order_relaxed);
        const uint32_t next = (head + 1) & (kRtRingCap - 1);
        if (next == rt_tail_.load(std::memory_order_acquire)) {
            rt_dropped_.fetch_add(1, std::memory_order_relaxed);
            return false;
        }
        RtLogEvent& ev = rt_ring_[head];
        ev.epoch_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                          std::chrono::system_clock::now().time_since_epoch()).count();
        ev.level = static_cast<uint8_t>(lvl);
        std::strncpy(ev.mod, mod ? mod : "rt", sizeof(ev.mod) - 1);
        ev.mod[sizeof(ev.mod) - 1] = '\0';
        std::strncpy(ev.event, event ? event : "evt", sizeof(ev.event) - 1);
        ev.event[sizeof(ev.event) - 1] = '\0';
        ev.v0 = v0; ev.v1 = v1; ev.i0 = i0; ev.i1 = i1;
        rt_head_.store(next, std::memory_order_release);
        return true;
    }

    // Structured log entry for non-RT threads (extra_json is optional comma-separated JSON key:value pairs)
    void emit(Level lvl, const char* mod, const char* event,
              const std::string& msg = "",
              uint64_t trace_id = 0,
              const std::string& extra_json = "") {
        if (static_cast<uint8_t>(lvl) < min_level_.load(std::memory_order_relaxed)) return;

        std::ostringstream oss;
        oss << "{\"ts\":\"" << iso8601_now() << "\""
            << ",\"lvl\":\"" << level_name(lvl) << "\""
            << ",\"mod\":\"" << json_escape(mod ? mod : "core") << "\""
            << ",\"event\":\"" << json_escape(event ? event : "log") << "\"";
        if (trace_id > 0) {
            oss << ",\"trace_id\":" << trace_id;
        }
        if (!msg.empty()) {
            oss << ",\"msg\":\"" << json_escape(msg) << "\"";
        }
        if (!extra_json.empty()) {
            oss << "," << extra_json;
        }
        oss << "}";
        write_line(lvl, oss.str());
    }

    // Drain any pending RT-Safe events immediately (useful in tests or shutdown)
    void flush_rt() {
        uint32_t tail = rt_tail_.load(std::memory_order_relaxed);
        const uint32_t head = rt_head_.load(std::memory_order_acquire);
        while (tail != head) {
            const RtLogEvent ev = rt_ring_[tail];
            tail = (tail + 1) & (kRtRingCap - 1);
            rt_tail_.store(tail, std::memory_order_release);

            char extra[160];
            std::snprintf(extra, sizeof(extra),
                          "\"rt\":true,\"v0\":%.4f,\"v1\":%.4f,\"i0\":%lld,\"i1\":%lld",
                          ev.v0, ev.v1,
                          static_cast<long long>(ev.i0), static_cast<long long>(ev.i1));
            std::ostringstream oss;
            oss << "{\"ts\":\"" << iso8601_from_ms(ev.epoch_ms) << "\""
                << ",\"lvl\":\"" << level_name(static_cast<Level>(ev.level)) << "\""
                << ",\"mod\":\"" << json_escape(ev.mod) << "\""
                << ",\"event\":\"" << json_escape(ev.event) << "\","
                << extra << "}";
            write_line(static_cast<Level>(ev.level), oss.str());
        }
        std::lock_guard<std::mutex> lk(mu_);
        if (file_.is_open()) file_.flush();
    }

    uint64_t rt_dropped_count() const {
        return rt_dropped_.load(std::memory_order_relaxed);
    }

    // Return recent structured logs as a JSON array string (for GET /v1/logs)
    std::string recent_logs_json(size_t limit = 100,
                                 Level min_lvl = Level::Trace,
                                 const std::string& mod_filter = "") {
        flush_rt();
        std::lock_guard<std::mutex> lk(mu_);
        std::vector<std::string> matched;
        matched.reserve(std::min(limit, mem_count_));
        const size_t start = (mem_count_ < kMemRingCap) ? 0 : mem_head_;
        for (size_t i = 0; i < mem_count_; ++i) {
            const size_t idx = (start + i) % kMemRingCap;
            const auto& entry = mem_ring_[idx];
            if (static_cast<uint8_t>(entry.level) < static_cast<uint8_t>(min_lvl)) continue;
            if (!mod_filter.empty() && entry.line.find("\"mod\":\"" + mod_filter + "\"") == std::string::npos) {
                continue;
            }
            matched.push_back(entry.line);
        }
        size_t begin_idx = (matched.size() > limit) ? (matched.size() - limit) : 0;
        std::ostringstream oss;
        oss << "{\"level\":\"" << level_name(level()) << "\""
            << ",\"log_file\":\"" << json_escape(log_path_.string()) << "\""
            << ",\"rt_dropped\":" << rt_dropped_count()
            << ",\"count\":" << (matched.size() - begin_idx)
            << ",\"entries\":[";
        for (size_t i = begin_idx; i < matched.size(); ++i) {
            if (i > begin_idx) oss << ",";
            oss << matched[i];
        }
        oss << "]}";
        return oss.str();
    }

private:
    struct MemEntry {
        Level level = Level::Info;
        std::string line;
    };

    Logger() {
        if (const char* env_lvl = std::getenv("KUSEU_LOG_LEVEL")) {
            min_level_.store(static_cast<uint8_t>(parse_level(env_lvl)), std::memory_order_relaxed);
        }
        if (const char* env_err = std::getenv("KUSEU_LOG_STDERR")) {
            stderr_enabled_.store(std::strcmp(env_err, "0") != 0, std::memory_order_relaxed);
        }
#if defined(__APPLE__)
        os_log_handle_ = os_log_create("dev.kuseu.vst3", "runtime");
#endif
        if (const char* home = std::getenv("HOME")) {
            log_path_ = std::filesystem::path(home) / "Library/Logs/ku-seu/kuseu.jsonl";
        } else {
            log_path_ = "/tmp/kuseu.jsonl";
        }
        {
            std::lock_guard<std::mutex> lk(mu_);
            open_file_locked();
        }
        flusher_ = std::thread([this]() {
            while (!stop_flusher_.load(std::memory_order_relaxed)) {
                flush_rt();
                std::this_thread::sleep_for(std::chrono::milliseconds(50));
            }
            flush_rt();
        });
    }

    ~Logger() {
        stop_flusher_.store(true, std::memory_order_relaxed);
        if (flusher_.joinable()) flusher_.join();
        std::lock_guard<std::mutex> lk(mu_);
        if (file_.is_open()) {
            file_.flush();
            file_.close();
        }
    }

    void open_file_locked() {
        std::error_code ec;
        if (log_path_.has_parent_path()) {
            std::filesystem::create_directories(log_path_.parent_path(), ec);
        }
        if (std::filesystem::exists(log_path_, ec)) {
            cur_file_bytes_ = static_cast<size_t>(std::filesystem::file_size(log_path_, ec));
        } else {
            cur_file_bytes_ = 0;
        }
        file_.open(log_path_, std::ios::out | std::ios::app);
    }

    void rotate_file_locked() {
        if (file_.is_open()) {
            file_.flush();
            file_.close();
        }
        std::error_code ec;
        constexpr int kKeep = 3;
        for (int i = kKeep; i >= 1; --i) {
            auto dst = std::filesystem::path(log_path_.string() + "." + std::to_string(i));
            auto src = (i == 1) ? log_path_ : std::filesystem::path(log_path_.string() + "." + std::to_string(i - 1));
            if (std::filesystem::exists(src, ec)) {
                std::filesystem::rename(src, dst, ec);
            }
        }
        cur_file_bytes_ = 0;
        file_.open(log_path_, std::ios::out | std::ios::trunc);
    }

    void write_line(Level lvl, const std::string& line) {
        {
            std::lock_guard<std::mutex> lk(mu_);
            mem_ring_[mem_head_] = MemEntry{lvl, line};
            mem_head_ = (mem_head_ + 1) % kMemRingCap;
            if (mem_count_ < kMemRingCap) ++mem_count_;

            if (file_.is_open()) {
                if (cur_file_bytes_ + line.size() + 1 > max_file_bytes_) {
                    rotate_file_locked();
                }
                if (file_.is_open()) {
                    file_ << line << '\n';
                    cur_file_bytes_ += line.size() + 1;
                    if (lvl >= Level::Warn) file_.flush();
                }
            }
        }
#if defined(__APPLE__)
        if (os_log_handle_) {
            os_log_type_t t = OS_LOG_TYPE_DEFAULT;
            if (lvl == Level::Error) t = OS_LOG_TYPE_ERROR;
            else if (lvl == Level::Warn) t = OS_LOG_TYPE_FAULT;
            else if (lvl <= Level::Debug) t = OS_LOG_TYPE_DEBUG;
            os_log_with_type(os_log_handle_, t, "%{public}s", line.c_str());
        }
#endif
        if (stderr_enabled_.load(std::memory_order_relaxed) || lvl >= Level::Error) {
            std::fprintf(stderr, "%s\n", line.c_str());
            if (lvl >= Level::Warn) std::fflush(stderr);
        }
    }

    static std::string iso8601_from_ms(int64_t ms) {
        std::time_t secs = static_cast<std::time_t>(ms / 1000);
        int rem_ms = static_cast<int>(std::abs(ms % 1000));
        std::tm tm_utc{};
        gmtime_r(&secs, &tm_utc);
        char buf[32];
        std::snprintf(buf, sizeof(buf), "%04d-%02d-%02dT%02d:%02d:%02d.%03dZ",
                      tm_utc.tm_year + 1900, tm_utc.tm_mon + 1, tm_utc.tm_mday,
                      tm_utc.tm_hour, tm_utc.tm_min, tm_utc.tm_sec, rem_ms);
        return buf;
    }

    static std::string iso8601_now() {
        auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                      std::chrono::system_clock::now().time_since_epoch()).count();
        return iso8601_from_ms(ms);
    }

    std::atomic<uint8_t> min_level_{static_cast<uint8_t>(Level::Info)};
    std::atomic<bool> stderr_enabled_{false};
    std::atomic<uint64_t> trace_seq_{1};

    // Lock-free SPSC RT ring buffer
    std::array<RtLogEvent, kRtRingCap> rt_ring_{};
    std::atomic<uint32_t> rt_head_{0};
    std::atomic<uint32_t> rt_tail_{0};
    std::atomic<uint64_t> rt_dropped_{0};

    // Sink state (protected by mu_)
    mutable std::mutex mu_;
    std::filesystem::path log_path_;
    std::ofstream file_;
    size_t cur_file_bytes_ = 0;
    size_t max_file_bytes_ = 5 * 1024 * 1024; // 5 MB rotating files
    std::array<MemEntry, kMemRingCap> mem_ring_{};
    size_t mem_head_ = 0;
    size_t mem_count_ = 0;

#if defined(__APPLE__)
    os_log_t os_log_handle_ = nullptr;
#endif

    std::atomic<bool> stop_flusher_{false};
    std::thread flusher_;
};

// RAII Scoped Span for end-to-end synthesis pipeline profiling
class TraceSpan {
public:
    TraceSpan(uint64_t trace_id, const char* mod, const char* stage, Level lvl = Level::Info)
        : trace_id_(trace_id), mod_(mod), stage_(stage), lvl_(lvl),
          t0_(std::chrono::steady_clock::now()) {}

    ~TraceSpan() {
        const double ms = std::chrono::duration<double, std::milli>(
                              std::chrono::steady_clock::now() - t0_).count();
        std::ostringstream oss;
        char ms_buf[32];
        std::snprintf(ms_buf, sizeof(ms_buf), "\"ms\":%.3f", ms);
        oss << ms_buf;
        if (!extra_.empty()) oss << "," << extra_;
        Logger::instance().emit(lvl_, mod_, stage_, "", trace_id_, oss.str());
    }

    void add_field(const std::string& key, double val) {
        char buf[64];
        std::snprintf(buf, sizeof(buf), "%.4f", val);
        append_raw("\"" + json_escape(key) + "\":" + buf);
    }

    void add_field(const std::string& key, int64_t val) {
        append_raw("\"" + json_escape(key) + "\":" + std::to_string(val));
    }

    void add_field(const std::string& key, const std::string& val) {
        append_raw("\"" + json_escape(key) + "\":\"" + json_escape(val) + "\"");
    }

    void add_bool(const std::string& key, bool val) {
        append_raw("\"" + json_escape(key) + "\":" + (val ? "true" : "false"));
    }

private:
    void append_raw(const std::string& kv) {
        if (!extra_.empty()) extra_ += ",";
        extra_ += kv;
    }

    uint64_t trace_id_;
    const char* mod_;
    const char* stage_;
    Level lvl_;
    std::chrono::steady_clock::time_point t0_;
    std::string extra_;
};

} // namespace kuseu::log

#define KUSEU_LOG(lvl, mod, event, msg) \
    ::kuseu::log::Logger::instance().emit(::kuseu::log::Level::lvl, (mod), (event), (msg))

#define KUSEU_LOG_KV(lvl, mod, event, msg, tid, extra) \
    ::kuseu::log::Logger::instance().emit(::kuseu::log::Level::lvl, (mod), (event), (msg), (tid), (extra))

#define KUSEU_RT_LOG(lvl, mod, event, v0, v1, i0, i1) \
    ::kuseu::log::Logger::instance().rt_push(::kuseu::log::Level::lvl, (mod), (event), (v0), (v1), (i0), (i1))

// Per-call-site rate-limited log macro (prevents log storms on 60Hz UI/audio warnings)
#define KUSEU_LOG_THROTTLED(lvl, interval_ms, mod, event, msg)                                       \
    do {                                                                                             \
        static std::atomic<int64_t> _kuseu_last_ms{0};                                               \
        static std::atomic<uint64_t> _kuseu_suppressed{0};                                           \
        const int64_t _now_ms = std::chrono::duration_cast<std::chrono::milliseconds>(               \
                                    std::chrono::steady_clock::now().time_since_epoch()).count();    \
        int64_t _prev = _kuseu_last_ms.load(std::memory_order_relaxed);                              \
        if (_prev == 0 || (_now_ms - _prev) >= (interval_ms)) {                                      \
            if (_kuseu_last_ms.compare_exchange_strong(_prev, _now_ms, std::memory_order_relaxed)) { \
                const uint64_t _sup = _kuseu_suppressed.exchange(0, std::memory_order_relaxed);      \
                std::string _ex = _sup > 0 ? ("\"suppressed\":" + std::to_string(_sup)) : "";        \
                ::kuseu::log::Logger::instance().emit(                                               \
                    ::kuseu::log::Level::lvl, (mod), (event), (msg), 0, _ex);                        \
            }                                                                                        \
        } else {                                                                                     \
            _kuseu_suppressed.fetch_add(1, std::memory_order_relaxed);                               \
        }                                                                                            \
    } while (0)
