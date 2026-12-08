#pragma once

#include <algorithm>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

namespace kuseu::dsp {

struct MidiExportNote {
    int64_t position_ticks = 0; // 480 TPQ
    int64_t duration_ticks = 480;
    int midi_note = 60;
    int velocity = 100;
    std::string lyric;
};

// Writes a Standard MIDI File (SMF Type 0, 480 TPQ) with Tempo + Lyric Meta Events (0xFF 0x05)
// so any DAW (Ableton Live, Logic Pro, Reaper, Cubase) displays all ku-seu vocal notes on its track.
inline bool write_midi_file(const std::filesystem::path& path,
                            const std::vector<MidiExportNote>& notes,
                            double bpm = 120.0,
                            const std::string& track_name = "ku-seu Vocal") {
    struct Ev {
        int64_t tick;
        int order; // 0: meta, 1: note-off, 2: lyric, 3: note-on
        std::vector<uint8_t> bytes;
    };

    std::vector<Ev> evs;
    evs.reserve(notes.size() * 3 + 4);

    // Track Name Meta Event (0xFF 0x03)
    if (!track_name.empty()) {
        std::vector<uint8_t> b = {0xFF, 0x03, static_cast<uint8_t>(std::min<size_t>(127, track_name.size()))};
        for (size_t i = 0; i < std::min<size_t>(127, track_name.size()); ++i) {
            b.push_back(static_cast<uint8_t>(track_name[i]));
        }
        evs.push_back({0, 0, std::move(b)});
    }

    // Set Tempo Meta Event (0xFF 0x51 0x03 tt tt tt)
    const uint32_t us_per_quarter = static_cast<uint32_t>(60000000.0 / std::max(20.0, bpm));
    evs.push_back({0, 0, {
        0xFF, 0x51, 0x03,
        static_cast<uint8_t>((us_per_quarter >> 16) & 0xFF),
        static_cast<uint8_t>((us_per_quarter >> 8) & 0xFF),
        static_cast<uint8_t>(us_per_quarter & 0xFF)
    }});

    for (const auto& n : notes) {
        const int64_t t0 = std::max<int64_t>(0, n.position_ticks);
        const int64_t t1 = t0 + std::max<int64_t>(1, n.duration_ticks);
        const uint8_t pitch = static_cast<uint8_t>(std::clamp(n.midi_note, 0, 127));
        const uint8_t vel = static_cast<uint8_t>(std::clamp(n.velocity, 1, 127));

        if (!n.lyric.empty()) {
            const size_t len = std::min<size_t>(127, n.lyric.size());
            std::vector<uint8_t> lb = {0xFF, 0x05, static_cast<uint8_t>(len)};
            for (size_t i = 0; i < len; ++i) lb.push_back(static_cast<uint8_t>(n.lyric[i]));
            evs.push_back({t0, 2, std::move(lb)});
        }
        evs.push_back({t0, 3, {0x90, pitch, vel}});
        evs.push_back({t1, 1, {0x80, pitch, 0x00}});
    }

    std::stable_sort(evs.begin(), evs.end(), [](const Ev& a, const Ev& b) {
        if (a.tick != b.tick) return a.tick < b.tick;
        return a.order < b.order;
    });

    auto push_vlq = [](std::vector<uint8_t>& out, uint32_t val) {
        uint8_t buf[5];
        int n = 0;
        buf[n++] = static_cast<uint8_t>(val & 0x7F);
        while ((val >>= 7) > 0) {
            buf[n++] = static_cast<uint8_t>((val & 0x7F) | 0x80);
        }
        for (int i = n - 1; i >= 0; --i) out.push_back(buf[i]);
    };

    std::vector<uint8_t> trk;
    int64_t last_tick = 0;
    for (const auto& e : evs) {
        const uint32_t delta = static_cast<uint32_t>(std::max<int64_t>(0, e.tick - last_tick));
        last_tick = e.tick;
        push_vlq(trk, delta);
        trk.insert(trk.end(), e.bytes.begin(), e.bytes.end());
    }
    // End of Track (0xFF 0x2F 0x00)
    trk.push_back(0x00);
    trk.push_back(0xFF);
    trk.push_back(0x2F);
    trk.push_back(0x00);

    std::ofstream out(path, std::ios::binary);
    if (!out) return false;

    auto write_be16 = [&](uint16_t v) {
        uint8_t b[2] = {static_cast<uint8_t>(v >> 8), static_cast<uint8_t>(v & 0xFF)};
        out.write(reinterpret_cast<const char*>(b), 2);
    };
    auto write_be32 = [&](uint32_t v) {
        uint8_t b[4] = {
            static_cast<uint8_t>((v >> 24) & 0xFF),
            static_cast<uint8_t>((v >> 16) & 0xFF),
            static_cast<uint8_t>((v >> 8) & 0xFF),
            static_cast<uint8_t>(v & 0xFF),
        };
        out.write(reinterpret_cast<const char*>(b), 4);
    };

    // MThd header: format 0, 1 track, 480 TPQ
    out.write("MThd", 4);
    write_be32(6);
    write_be16(0);
    write_be16(1);
    write_be16(480);

    // MTrk chunk
    out.write("MTrk", 4);
    write_be32(static_cast<uint32_t>(trk.size()));
    out.write(reinterpret_cast<const char*>(trk.data()), static_cast<std::streamsize>(trk.size()));
    return out.good();
}

} // namespace kuseu::dsp
