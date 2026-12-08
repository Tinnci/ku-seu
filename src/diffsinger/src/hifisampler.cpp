#include "kuseu/diffsinger/hifisampler.hpp"
#include "kuseu/dsp/nsf_source.hpp"

#include <Accelerate/Accelerate.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <sstream>

namespace kuseu::diffsinger {

namespace {

float hz_to_mel(float hz) { return 2595.0f * std::log10(1.0f + hz / 700.0f); }
float mel_to_hz(float mel) { return 700.0f * (std::pow(10.0f, mel / 2595.0f) - 1.0f); }

} // namespace

bool AneHiFiSampler::load_oto_voicebank(const std::filesystem::path& voicebank_dir) {
    namespace fs = std::filesystem;
    entries_.clear();
    alias_index_.clear();
    root_dir_ = voicebank_dir;

    const fs::path oto_path = fs::is_directory(voicebank_dir) ? (voicebank_dir / "oto.ini") : voicebank_dir;
    if (!fs::exists(oto_path)) return false;
    if (!fs::is_directory(voicebank_dir)) root_dir_ = oto_path.parent_path();

    std::ifstream in(oto_path);
    if (!in) return false;

    std::string line;
    bool first = true;
    while (std::getline(in, line)) {
        if (first) {
            first = false;
            if (line.size() >= 3 && static_cast<unsigned char>(line[0]) == 0xEF &&
                static_cast<unsigned char>(line[1]) == 0xBB &&
                static_cast<unsigned char>(line[2]) == 0xBF) {
                line.erase(0, 3);
            }
        }
        while (!line.empty() && (line.back() == '\r' || line.back() == '\n')) line.pop_back();
        if (line.empty() || line[0] == '#') continue;

        auto eq = line.find('=');
        if (eq == std::string::npos) continue;

        OtoEntry e;
        e.wav_filename = line.substr(0, eq);
        std::string rhs = line.substr(eq + 1);
        std::vector<std::string> parts;
        std::stringstream ss(rhs);
        std::string tok;
        while (std::getline(ss, tok, ',')) parts.push_back(tok);

        if (!parts.empty() && !parts[0].empty()) {
            e.alias = parts[0];
        } else {
            e.alias = fs::path(e.wav_filename).stem().string();
        }
        if (parts.size() > 1) e.offset_ms = std::strtof(parts[1].c_str(), nullptr);
        if (parts.size() > 2) e.consonant_ms = std::strtof(parts[2].c_str(), nullptr);
        if (parts.size() > 3) e.cutoff_ms = std::strtof(parts[3].c_str(), nullptr);
        if (parts.size() > 4) e.preutterance_ms = std::strtof(parts[4].c_str(), nullptr);
        if (parts.size() > 5) e.overlap_ms = std::strtof(parts[5].c_str(), nullptr);

        size_t idx = entries_.size();
        entries_.push_back(std::move(e));
        alias_index_[entries_[idx].alias] = idx;
    }
    return !entries_.empty();
}

const OtoEntry* AneHiFiSampler::find_entry(const std::string& alias) const {
    if (auto it = alias_index_.find(alias); it != alias_index_.end()) {
        return &entries_[it->second];
    }
    // Fallback: try stripping leading "- " VCV prefix
    if (alias.size() > 2 && alias[0] == '-' && alias[1] == ' ') {
        if (auto it = alias_index_.find(alias.substr(2)); it != alias_index_.end()) {
            return &entries_[it->second];
        }
    }
    return entries_.empty() ? nullptr : &entries_.front();
}

bool AneHiFiSampler::read_wav_mono(const std::filesystem::path& wav_path,
                                   std::vector<float>& out_pcm,
                                   int& out_sample_rate) {
    std::ifstream in(wav_path, std::ios::binary);
    if (!in) return false;

    char hdr[12];
    if (!in.read(hdr, 12) || std::memcmp(hdr, "RIFF", 4) != 0 || std::memcmp(hdr + 8, "WAVE", 4) != 0) {
        return false;
    }

    uint16_t channels = 1, bits = 16, fmt = 1;
    uint32_t sr = 44100;
    out_pcm.clear();

    while (in) {
        char cid[4];
        uint32_t csz = 0;
        if (!in.read(cid, 4) || !in.read(reinterpret_cast<char*>(&csz), 4)) break;
        if (std::memcmp(cid, "fmt ", 4) == 0 && csz >= 16) {
            std::vector<uint8_t> buf(csz);
            in.read(reinterpret_cast<char*>(buf.data()), static_cast<std::streamsize>(csz));
            std::memcpy(&fmt, buf.data() + 0, 2);
            std::memcpy(&channels, buf.data() + 2, 2);
            std::memcpy(&sr, buf.data() + 4, 4);
            std::memcpy(&bits, buf.data() + 14, 2);
        } else if (std::memcmp(cid, "data", 4) == 0 && csz > 0) {
            if (fmt == 1 && bits == 16 && channels >= 1) {
                const size_t n_frames = csz / (sizeof(int16_t) * channels);
                std::vector<int16_t> raw(n_frames * channels);
                in.read(reinterpret_cast<char*>(raw.data()), static_cast<std::streamsize>(raw.size() * 2));
                out_pcm.resize(n_frames);
                for (size_t i = 0; i < n_frames; ++i) {
                    float sum = 0.0f;
                    for (uint16_t c = 0; c < channels; ++c) {
                        sum += static_cast<float>(raw[i * channels + c]) / 32768.0f;
                    }
                    out_pcm[i] = sum / static_cast<float>(channels);
                }
            }
            break;
        } else {
            in.seekg(static_cast<std::streamoff>(csz), std::ios::cur);
        }
    }
    out_sample_rate = static_cast<int>(sr);
    return !out_pcm.empty();
}

std::vector<float> AneHiFiSampler::extract_log_mel_128(
    const float* pcm,
    size_t num_samples,
    int sample_rate,
    int n_fft,
    int hop_size,
    int n_mels) {
    if (!pcm || num_samples < static_cast<size_t>(hop_size) || n_fft <= 0 || hop_size <= 0) return {};

    const int n_frames = std::max(1, static_cast<int>((num_samples + hop_size - 1) / hop_size));
    const int n_bins = n_fft / 2 + 1;
    const vDSP_Length log2n = static_cast<vDSP_Length>(std::round(std::log2(n_fft)));
    FFTSetup fft = vDSP_create_fftsetup(log2n, kFFTRadix2);
    if (!fft) return {};

    // Build Hann window & triangular Mel filterbank (40 Hz .. 16 kHz)
    std::vector<float> win(static_cast<size_t>(n_fft));
    vDSP_hann_window(win.data(), static_cast<vDSP_Length>(n_fft), vDSP_HANN_NORM);

    const float mel_min = hz_to_mel(40.0f);
    const float mel_max = hz_to_mel(std::min(16000.0f, sample_rate * 0.49f));
    std::vector<int> bin_pts(static_cast<size_t>(n_mels + 2));
    for (int i = 0; i < n_mels + 2; ++i) {
        float m = mel_min + (mel_max - mel_min) * static_cast<float>(i) / static_cast<float>(n_mels + 1);
        float hz = mel_to_hz(m);
        bin_pts[static_cast<size_t>(i)] = std::clamp(
            static_cast<int>(std::floor((n_fft + 1) * hz / sample_rate)), 0, n_bins - 1);
    }

    std::vector<float> frame_buf(static_cast<size_t>(n_fft), 0.0f);
    std::vector<float> realp(static_cast<size_t>(n_fft / 2), 0.0f);
    std::vector<float> imagp(static_cast<size_t>(n_fft / 2), 0.0f);
    DSPSplitComplex split{realp.data(), imagp.data()};
    std::vector<float> mag(static_cast<size_t>(n_bins), 0.0f);
    std::vector<float> mel_out(static_cast<size_t>(n_frames) * n_mels, -11.5f);

    const int half = n_fft / 2;
    for (int f = 0; f < n_frames; ++f) {
        const int center = f * hop_size;
        for (int i = 0; i < n_fft; ++i) {
            const int idx = center + i - half;
            const float s = (idx >= 0 && static_cast<size_t>(idx) < num_samples) ? pcm[idx] : 0.0f;
            frame_buf[static_cast<size_t>(i)] = s * win[static_cast<size_t>(i)];
        }
        vDSP_ctoz(reinterpret_cast<const DSPComplex*>(frame_buf.data()), 2, &split, 1, static_cast<vDSP_Length>(half));
        vDSP_fft_zrip(fft, &split, 1, log2n, FFT_FORWARD);

        mag[0] = std::fabs(realp[0]);
        mag[static_cast<size_t>(half)] = std::fabs(imagp[0]);
        for (int k = 1; k < half; ++k) {
            mag[static_cast<size_t>(k)] = std::hypot(realp[static_cast<size_t>(k)], imagp[static_cast<size_t>(k)]);
        }

        float* dst = mel_out.data() + static_cast<size_t>(f) * n_mels;
        for (int m = 0; m < n_mels; ++m) {
            const int b0 = bin_pts[static_cast<size_t>(m)];
            const int b1 = bin_pts[static_cast<size_t>(m + 1)];
            const int b2 = bin_pts[static_cast<size_t>(m + 2)];
            float energy = 1e-5f;
            for (int b = b0; b <= b2; ++b) {
                float w = 0.0f;
                if (b >= b0 && b <= b1 && b1 > b0) w = static_cast<float>(b - b0) / static_cast<float>(b1 - b0);
                else if (b > b1 && b <= b2 && b2 > b1) w = static_cast<float>(b2 - b) / static_cast<float>(b2 - b1);
                else if (b == b1) w = 1.0f;
                energy += w * mag[static_cast<size_t>(b)];
            }
            dst[m] = std::log(std::max(1e-5f, energy));
        }
    }

    vDSP_destroy_fftsetup(fft);
    return mel_out;
}

std::shared_ptr<const dsp::RenderedPhrase> AneHiFiSampler::render_notes(
    const std::vector<UstxNote>& notes,
    const dsp::TempoMap& tempo_map,
    AneVocoder& vocoder) const {
    if (notes.empty() || entries_.empty() || !vocoder.is_loaded()) return nullptr;

    constexpr int sr = 44100;
    constexpr int hop = 512;
    constexpr int n_mels = 128;
    const double fps = static_cast<double>(sr) / static_cast<double>(hop);

    const double start_sec = tempo_map.ticks_to_seconds(static_cast<double>(notes.front().position_ticks));
    const double end_sec = tempo_map.ticks_to_seconds(
        static_cast<double>(notes.back().position_ticks + notes.back().duration_ticks));
    const int total_frames = std::max(8, static_cast<int>(std::ceil((end_sec - start_sec) * fps)) + 4);

    std::vector<float> full_mel(static_cast<size_t>(total_frames) * n_mels, -11.5f);
    std::vector<float> full_f0(static_cast<size_t>(total_frames), 0.0f);

    for (const auto& note : notes) {
        const OtoEntry* oe = find_entry(note.lyric);
        if (!oe) continue;
        std::vector<float> wav;
        int wav_sr = sr;
        if (!read_wav_mono(root_dir_ / oe->wav_filename, wav, wav_sr) || wav.empty()) continue;

        const size_t off_s = std::min(wav.size(), static_cast<size_t>(std::max(0.0f, oe->offset_ms) * 0.001f * wav_sr));
        size_t end_s = wav.size();
        if (oe->cutoff_ms < 0.0f) {
            end_s = std::min(wav.size(), off_s + static_cast<size_t>((-oe->cutoff_ms) * 0.001f * wav_sr));
        } else if (oe->cutoff_ms > 0.0f) {
            size_t cut = static_cast<size_t>(oe->cutoff_ms * 0.001f * wav_sr);
            end_s = (wav.size() > cut) ? (wav.size() - cut) : off_s;
        }
        if (end_s <= off_s + hop) continue;

        auto src_mel = extract_log_mel_128(wav.data() + off_s, end_s - off_s, wav_sr, 2048, hop, n_mels);
        const int src_frames = static_cast<int>(src_mel.size() / n_mels);
        if (src_frames <= 0) continue;

        if (std::fabs(note.formant_shift) > 0.01f) {
            dsp::warp_mel_formants(src_mel.data(), src_frames, n_mels, note.formant_shift);
        }

        const int cons_f = std::clamp(static_cast<int>(oe->consonant_ms * 0.001f * fps), 0, std::max(0, src_frames - 1));
        const double ns = tempo_map.ticks_to_seconds(static_cast<double>(note.position_ticks));
        const double ne = tempo_map.ticks_to_seconds(static_cast<double>(note.position_ticks + note.duration_ticks));
        const int dst_f0 = std::clamp(static_cast<int>(std::llround((ns - start_sec) * fps)), 0, total_frames - 1);
        const int dst_f1 = std::clamp(static_cast<int>(std::llround((ne - start_sec) * fps)), dst_f0 + 1, total_frames);
        const int dst_len = dst_f1 - dst_f0;
        const float hz = 440.0f * std::pow(2.0f, (static_cast<float>(note.midi_note) + note.pitch_offset - 69.0f) / 12.0f);

        // Consonant-preserving vowel time-stretch into timeline
        for (int f = 0; f < dst_len; ++f) {
            int sf = (f < cons_f)
                         ? f
                         : (cons_f + static_cast<int>(
                                         static_cast<float>(f - cons_f) /
                                         static_cast<float>(std::max(1, dst_len - cons_f)) *
                                         static_cast<float>(std::max(1, src_frames - cons_f))));
            sf = std::clamp(sf, 0, src_frames - 1);
            std::copy(src_mel.begin() + static_cast<ptrdiff_t>(static_cast<size_t>(sf) * n_mels),
                      src_mel.begin() + static_cast<ptrdiff_t>(static_cast<size_t>(sf + 1) * n_mels),
                      full_mel.begin() + static_cast<ptrdiff_t>(static_cast<size_t>(dst_f0 + f) * n_mels));
            full_f0[static_cast<size_t>(dst_f0 + f)] = (note.voicing < 0.15f) ? 0.0f : hz;
        }
    }

    auto pcm = vocoder.synthesize(full_mel.data(), full_f0.data(), total_frames);
    if (pcm.empty()) return nullptr;

    auto ph = std::make_shared<dsp::RenderedPhrase>();
    ph->start_sec = start_sec;
    ph->start_sample = static_cast<int64_t>(std::llround(start_sec * sr));
    ph->sample_rate = sr;
    ph->mono_pcm = std::move(pcm);
    return ph;
}

} // namespace kuseu::diffsinger
