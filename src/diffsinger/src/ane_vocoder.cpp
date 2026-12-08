#include "kuseu/diffsinger/ane_vocoder.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <sstream>

namespace kuseu::diffsinger {

namespace {

std::string read_text(const std::filesystem::path& p) {
    std::ifstream in(p, std::ios::binary);
    std::ostringstream ss;
    ss << in.rdbuf();
    return ss.str();
}

std::vector<uint8_t> read_bytes(const std::filesystem::path& p) {
    std::ifstream in(p, std::ios::binary | std::ios::ate);
    const auto sz = in.tellg();
    std::vector<uint8_t> buf(static_cast<size_t>(sz));
    in.seekg(0, std::ios::beg);
    in.read(reinterpret_cast<char*>(buf.data()), sz);
    return buf;
}

std::vector<float> parse_float_array(const std::string& json, const std::string& key) {
    std::vector<float> out;
    auto pos = json.find("\"" + key + "\"");
    if (pos == std::string::npos) return out;
    auto lb = json.find('[', pos);
    auto rb = json.find(']', lb);
    if (lb == std::string::npos || rb == std::string::npos) return out;
    std::string body = json.substr(lb + 1, rb - lb - 1);
    std::replace(body.begin(), body.end(), ',', ' ');
    std::istringstream iss(body);
    float v = 0.0f;
    while (iss >> v) out.push_back(v);
    return out;
}

float parse_float(const std::string& json, const std::string& key, float def) {
    auto pos = json.find("\"" + key + "\"");
    if (pos == std::string::npos) return def;
    pos = json.find(':', pos);
    if (pos == std::string::npos) return def;
    return std::strtof(json.c_str() + pos + 1, nullptr);
}

int parse_int(const std::string& json, const std::string& key, int def) {
    auto pos = json.find("\"" + key + "\"");
    if (pos == std::string::npos) return def;
    pos = json.find(':', pos);
    if (pos == std::string::npos) return def;
    return std::atoi(json.c_str() + pos + 1);
}

} // namespace

bool AneVocoder::load(const std::filesystem::path& compiled_mil_dir) {
    auto& rt = ane::AneRuntime::instance();
    if (!rt.init()) return false;

    const std::string mil = read_text(compiled_mil_dir / "model.mil");
    const std::string manifest = read_text(compiled_mil_dir / "manifest.json");
    if (mil.empty() || manifest.empty()) return false;

    chunk_frames_ = parse_int(manifest, "frames", 32);
    const int samples = parse_int(manifest, "samples", chunk_frames_ * 512);
    hop_size_ = (chunk_frames_ > 0) ? (samples / chunk_frames_) : 512;
    overlap_frames_ = std::min(24, chunk_frames_ / 2);

    nsf_cfg_.sample_rate = 44100;
    nsf_cfg_.hop_size = hop_size_;
    nsf_cfg_.linear_weight = parse_float_array(manifest, "nsf_linear_weight");
    nsf_cfg_.linear_bias = parse_float(manifest, "nsf_linear_bias", 0.0f);

    std::vector<ane::WeightEntry> weights;
    size_t pos = 0;
    while ((pos = manifest.find("\"mil_path\"", pos)) != std::string::npos) {
        auto q1 = manifest.find('"', pos + 10);
        auto q2 = manifest.find('"', q1 + 1);
        std::string mil_path = manifest.substr(q1 + 1, q2 - q1 - 1);

        auto fpos = manifest.find("\"file\"", q2);
        auto fq1 = manifest.find('"', fpos + 6);
        auto fq2 = manifest.find('"', fq1 + 1);
        std::string rel = manifest.substr(fq1 + 1, fq2 - fq1 - 1);
        weights.push_back(ane::WeightEntry{std::move(mil_path), read_bytes(compiled_mil_dir / rel)});
        pos = fq2 + 1;
    }

    const size_t mel_bytes = static_cast<size_t>(128) * chunk_frames_ * sizeof(float);
    const size_t har_bytes = static_cast<size_t>(samples) * sizeof(float);
    const size_t wav_bytes = static_cast<size_t>(samples) * sizeof(float);

    kernel_ = rt.compile(mil, weights, {mel_bytes, har_bytes}, {wav_bytes});
    return kernel_ != nullptr;
}

std::vector<float> AneVocoder::synthesize(
    const float* mel_row_major,
    const float* f0_frames,
    int num_frames,
    SynthStats* out_stats) {
    if (!kernel_ || num_frames <= 0) return {};

    const int total_samples = num_frames * hop_size_;
    const int chunk_samples = chunk_frames_ * hop_size_;
    const int stride_frames = std::max(1, chunk_frames_ - overlap_frames_);
    const int overlap_samples = overlap_frames_ * hop_size_;

    // 1. Synthesize phase-continuous NSF harmonic source across the ENTIRE phrase once
    const auto tn0 = std::chrono::steady_clock::now();
    std::vector<float> full_har = dsp::synthesize_nsf_source(f0_frames, num_frames, nsf_cfg_);
    const double nsf_ms = std::chrono::duration<double, std::milli>(
                              std::chrono::steady_clock::now() - tn0).count();

    std::vector<float> out_pcm(static_cast<size_t>(total_samples), 0.0f);
    std::vector<float> mel_chunk(static_cast<size_t>(128) * chunk_frames_, 0.0f);
    std::vector<float> har_chunk(static_cast<size_t>(chunk_samples), 0.0f);
    std::vector<float> wav_chunk(static_cast<size_t>(chunk_samples), 0.0f);

    // Edge-trimmed raised-cosine crossfade: discard outer 37.5% (3/8) of overlap on BOTH sides
    // (9 frames per side on T=64 / 6 frames per side on T=32, covering NSF-HiFiGAN's non-causal
    // receptive field) and crossfade strictly across the clean 25% interior (6 frames on T=64 /
    // 4 frames on T=32) — eliminating periodic metallic OLA phasing!
    std::vector<float> fade_in(static_cast<size_t>(overlap_samples), 0.0f);
    const int trim = (overlap_samples * 3) / 8;
    const int mid_len = std::max(1, overlap_samples - 2 * trim);
    for (int i = 0; i < overlap_samples; ++i) {
        if (i < trim) {
            fade_in[static_cast<size_t>(i)] = 0.0f;
        } else if (i >= overlap_samples - trim) {
            fade_in[static_cast<size_t>(i)] = 1.0f;
        } else {
            const float t = static_cast<float>(i - trim) / static_cast<float>(mid_len);
            fade_in[static_cast<size_t>(i)] = 0.5f * (1.0f - std::cos(3.14159265358979323846f * t));
        }
    }

    int chunks = 0;
    double ane_ms = 0.0;

    constexpr float kSilenceMelFloor = -11.5f;
    for (int start_f = 0; start_f < num_frames; start_f += stride_frames) {
        const int valid_f = std::min(chunk_frames_, num_frames - start_f);

        // Transpose [valid_f, 128] -> channel-first [128, chunk_frames_].
        // Pad final-chunk tail frames (f >= valid_f) with a consistent silence mel floor (-11.5f)
        // matching zero-padded har_chunk so no harmonic ringing bleeds into the tail OLA region.
        for (int c = 0; c < 128; ++c) {
            float* dst_row = mel_chunk.data() + static_cast<size_t>(c) * chunk_frames_;
            for (int f = 0; f < valid_f; ++f) {
                dst_row[f] = mel_row_major[static_cast<size_t>(start_f + f) * 128 + c];
            }
            for (int f = valid_f; f < chunk_frames_; ++f) {
                dst_row[f] = kSilenceMelFloor;
            }
        }

        // Slice harmonic source [start_s .. start_s + chunk_samples]
        const int start_s = start_f * hop_size_;
        const int valid_s = std::min(chunk_samples, total_samples - start_s);
        std::fill(har_chunk.begin(), har_chunk.end(), 0.0f);
        std::copy(full_har.begin() + start_s, full_har.begin() + start_s + valid_s, har_chunk.begin());

        kernel_->write_input(0, mel_chunk.data(), mel_chunk.size() * sizeof(float));
        kernel_->write_input(1, har_chunk.data(), har_chunk.size() * sizeof(float));

        const auto ta0 = std::chrono::steady_clock::now();
        if (!kernel_->eval()) break;
        ane_ms += std::chrono::duration<double, std::milli>(
                      std::chrono::steady_clock::now() - ta0).count();

        kernel_->read_output(0, wav_chunk.data(), wav_chunk.size() * sizeof(float));

        // Overlap-add into out_pcm with raised-cosine crossfade on the leading overlap
        const bool is_first = (start_f == 0);
        for (int i = 0; i < valid_s; ++i) {
            const size_t dst_i = static_cast<size_t>(start_s + i);
            if (!is_first && i < overlap_samples) {
                const float w = fade_in[static_cast<size_t>(i)];
                out_pcm[dst_i] = out_pcm[dst_i] * (1.0f - w) + wav_chunk[static_cast<size_t>(i)] * w;
            } else {
                out_pcm[dst_i] = wav_chunk[static_cast<size_t>(i)];
            }
        }
        chunks++;
        if (start_f + chunk_frames_ >= num_frames) break;
    }

    if (out_stats) {
        out_stats->nsf_ms = nsf_ms;
        out_stats->ane_ms = ane_ms;
        out_stats->chunks = chunks;
        out_stats->output_samples = total_samples;
    }
    return out_pcm;
}

} // namespace kuseu::diffsinger
