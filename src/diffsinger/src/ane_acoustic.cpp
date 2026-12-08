#include "kuseu/diffsinger/ane_acoustic.hpp"

#include <Accelerate/Accelerate.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <random>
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
    if (!in) return {};
    const auto sz = in.tellg();
    if (sz <= 0) return {};
    std::vector<uint8_t> buf(static_cast<size_t>(sz));
    in.seekg(0, std::ios::beg);
    in.read(reinterpret_cast<char*>(buf.data()), sz);
    return buf;
}

int parse_int(const std::string& json, const std::string& key, int def) {
    auto pos = json.find("\"" + key + "\"");
    if (pos == std::string::npos) return def;
    pos = json.find(':', pos);
    if (pos == std::string::npos) return def;
    return std::atoi(json.c_str() + pos + 1);
}

} // namespace

bool AneAcousticEngine::load(const std::filesystem::path& compiled_acoustic_dir) {
    auto& rt = ane::AneRuntime::instance();
    if (!rt.init()) return false;

    const std::string mil = read_text(compiled_acoustic_dir / "model.mil");
    const std::string manifest = read_text(compiled_acoustic_dir / "manifest.json");
    if (mil.empty() || manifest.empty()) return false;

    frames_ = parse_int(manifest, "frames", 256);
    overlap_frames_ = std::min(32, frames_ / 4);
    auto wblob = read_bytes(compiled_acoustic_dir / "weights/weight.bin");
    if (wblob.empty()) return false;

    // Load optional time_embed.bin for exact diffusion_embedding + mel denormalization
    const auto te_path = compiled_acoustic_dir / "time_embed.bin";
    if (std::filesystem::exists(te_path)) {
        std::ifstream in(te_path, std::ios::binary);
        uint32_t n_freqs = 0;
        in.read(reinterpret_cast<char*>(&t_scale_), sizeof(float));
        in.read(reinterpret_cast<char*>(&mel_scale_), sizeof(float));
        in.read(reinterpret_cast<char*>(&mel_bias_), sizeof(float));
        in.read(reinterpret_cast<char*>(&n_freqs), sizeof(uint32_t));
        if (n_freqs == 384) {
            te_freqs_.resize(384);
            te_w1_.resize(3072 * 768);
            te_b1_.resize(3072);
            te_w3_.resize(768 * 3072);
            te_b3_.resize(768);
            in.read(reinterpret_cast<char*>(te_freqs_.data()), static_cast<std::streamsize>(te_freqs_.size() * 4));
            in.read(reinterpret_cast<char*>(te_w1_.data()), static_cast<std::streamsize>(te_w1_.size() * 4));
            in.read(reinterpret_cast<char*>(te_b1_.data()), static_cast<std::streamsize>(te_b1_.size() * 4));
            in.read(reinterpret_cast<char*>(te_w3_.data()), static_cast<std::streamsize>(te_w3_.size() * 4));
            in.read(reinterpret_cast<char*>(te_b3_.data()), static_cast<std::streamsize>(te_b3_.size() * 4));
        }
    }

    const size_t x_bytes = static_cast<size_t>(128) * frames_ * sizeof(float);
    const size_t c_bytes = static_cast<size_t>(768) * frames_ * sizeof(float);

    kernel_ = rt.compile(
        mil,
        {ane::WeightEntry{"@model_path/weights/weight.bin", std::move(wblob)}},
        {x_bytes, c_bytes},
        {x_bytes});
    return kernel_ != nullptr;
}

void AneAcousticEngine::compute_time_embed(float t_norm, float* out_768) const {
    if (te_freqs_.size() != 384) {
        std::fill(out_768, out_768 + 768, 0.0f);
        return;
    }
    const float t_scaled = t_norm * t_scale_;
    float emb[768];
    for (int i = 0; i < 384; ++i) {
        const float arg = t_scaled * te_freqs_[static_cast<size_t>(i)];
        emb[i] = std::sin(arg);
        emb[384 + i] = std::cos(arg);
    }

    // h1 = GELU(w1 @ emb + b1) via Accelerate cblas_sgemv
    float h1[3072];
    std::memcpy(h1, te_b1_.data(), sizeof(h1));
    cblas_sgemv(CblasRowMajor, CblasNoTrans, 3072, 768,
                1.0f, te_w1_.data(), 768, emb, 1, 1.0f, h1, 1);

    constexpr float inv_sqrt2 = 0.7071067811865475244f;
    for (int i = 0; i < 3072; ++i) {
        h1[i] = 0.5f * h1[i] * (1.0f + std::erff(h1[i] * inv_sqrt2));
    }

    // out_768 = w3 @ h1 + b3
    std::memcpy(out_768, te_b3_.data(), 768 * sizeof(float));
    cblas_sgemv(CblasRowMajor, CblasNoTrans, 768, 3072,
                1.0f, te_w3_.data(), 3072, h1, 1, 1.0f, out_768, 1);
}

std::vector<float> AneAcousticEngine::sample_mel(
    const float* cond_channel_first,
    int steps,
    uint32_t seed,
    DiffusionStats* out_stats) {
    if (!kernel_ || !cond_channel_first || steps <= 0) return {};

    const size_t x_count = static_cast<size_t>(128) * frames_;
    const size_t x_bytes = x_count * sizeof(float);
    const size_t c_bytes = static_cast<size_t>(768) * frames_ * sizeof(float);

    std::mt19937 rng(seed);
    std::normal_distribution<float> norm(0.0f, 1.0f);
    std::vector<float> x(x_count);
    for (float& v : x) v = norm(rng);
    std::vector<float> vel(x_count, 0.0f);

    kernel_->write_input(1, cond_channel_first, c_bytes);

    const float dt = 1.0f / static_cast<float>(steps);
    const auto t0 = std::chrono::steady_clock::now();
    for (int s = 0; s < steps; ++s) {
        kernel_->write_input(0, x.data(), x_bytes);
        if (!kernel_->eval()) return {};
        kernel_->read_output(0, vel.data(), x_bytes);
        for (size_t i = 0; i < x_count; ++i) x[i] += dt * vel[i];
    }
    const double total_ms = std::chrono::duration<double, std::milli>(
                                std::chrono::steady_clock::now() - t0).count();

    if (out_stats) {
        out_stats->total_ms = total_ms;
        out_stats->per_step_ms = total_ms / steps;
        out_stats->steps = steps;
        out_stats->frames = frames_;
        out_stats->chunks = 1;
    }

    std::vector<float> mel_rm(x_count);
    for (int f = 0; f < frames_; ++f) {
        for (int c = 0; c < 128; ++c) {
            mel_rm[static_cast<size_t>(f) * 128 + c] = x[static_cast<size_t>(c) * frames_ + f];
        }
    }
    return mel_rm;
}

std::vector<float> AneAcousticEngine::sample_mel_arbitrary(
    const float* cond_cf,
    const float* x_init_cf,
    int num_frames,
    int steps,
    float depth,
    uint32_t seed,
    DiffusionStats* out_stats,
    OdeSolver solver) {
    if (!kernel_ || !cond_cf || num_frames <= 0 || steps <= 0) return {};

    if (solver == OdeSolver::Consistency1Step) steps = 1;
    else if (solver == OdeSolver::Consistency2Step) steps = 2;

    const float t_start = std::clamp(1.0f - depth, 0.0f, 1.0f);
    const float t_span = 1.0f - t_start;
    const float dt = t_span / static_cast<float>(steps);

    // Precompute time embeddings for all steps (and half/end steps for Midpoint / Heun 2-step)
    std::vector<std::vector<float>> t_embs(static_cast<size_t>(steps), std::vector<float>(768, 0.0f));
    std::vector<std::vector<float>> t_mid_embs;
    if (solver == OdeSolver::Midpoint || solver == OdeSolver::Consistency2Step) {
        t_mid_embs.assign(static_cast<size_t>(steps), std::vector<float>(768, 0.0f));
    }
    for (int s = 0; s < steps; ++s) {
        const float t_cur = t_start + static_cast<float>(s) * dt;
        compute_time_embed(t_cur, t_embs[static_cast<size_t>(s)].data());
        if (solver == OdeSolver::Midpoint) {
            compute_time_embed(t_cur + 0.5f * dt, t_mid_embs[static_cast<size_t>(s)].data());
        } else if (solver == OdeSolver::Consistency2Step) {
            compute_time_embed(std::min(1.0f, t_cur + dt), t_mid_embs[static_cast<size_t>(s)].data());
        }
    }

    const int stride = std::max(1, frames_ - overlap_frames_);
    const size_t x_bytes = static_cast<size_t>(128) * frames_ * sizeof(float);
    const size_t c_bytes = static_cast<size_t>(768) * frames_ * sizeof(float);

    std::vector<float> full_mel(static_cast<size_t>(num_frames) * 128, 0.0f);
    std::vector<float> x_chunk(static_cast<size_t>(128) * frames_, 0.0f);
    std::vector<float> x_mid(static_cast<size_t>(128) * frames_, 0.0f);
    std::vector<float> vel_chunk(static_cast<size_t>(128) * frames_, 0.0f);
    std::vector<float> cond_base(static_cast<size_t>(768) * frames_, 0.0f);
    std::vector<float> cond_step(static_cast<size_t>(768) * frames_, 0.0f);

    std::mt19937 rng(seed);
    std::normal_distribution<float> norm(0.0f, 1.0f);

    std::vector<float> fade_in(static_cast<size_t>(overlap_frames_));
    for (int i = 0; i < overlap_frames_; ++i) {
        const float u = static_cast<float>(i) / static_cast<float>(overlap_frames_);
        fade_in[static_cast<size_t>(i)] = 0.5f * (1.0f - std::cos(3.14159265358979323846f * u));
    }

    int chunks = 0;
    const auto t0 = std::chrono::steady_clock::now();

    for (int start_f = 0; start_f < num_frames; start_f += stride) {
        const int valid_f = std::min(frames_, num_frames - start_f);

        // Slice cond [768, num_frames] -> [768, frames_] with edge-repeat padding
        for (int c = 0; c < 768; ++c) {
            const float* src_row = cond_cf + static_cast<size_t>(c) * num_frames;
            float* dst_row = cond_base.data() + static_cast<size_t>(c) * frames_;
            for (int f = 0; f < frames_; ++f) {
                dst_row[f] = src_row[start_f + std::min(f, valid_f - 1)];
            }
        }

        // Initialize x_chunk from x_init_cf or Gaussian noise
        if (x_init_cf) {
            for (int c = 0; c < 128; ++c) {
                const float* src_row = x_init_cf + static_cast<size_t>(c) * num_frames;
                float* dst_row = x_chunk.data() + static_cast<size_t>(c) * frames_;
                for (int f = 0; f < frames_; ++f) {
                    dst_row[f] = src_row[start_f + std::min(f, valid_f - 1)];
                }
            }
        } else {
            for (float& v : x_chunk) v = norm(rng);
        }

        // Apple M6 ANE Rectified Flow ODE loop (1st-order Euler or 2nd-order Midpoint RK2)
        auto eval_vel = [&](const float* x_in, const float* te) -> bool {
            for (int c = 0; c < 768; ++c) {
                const float add_v = te[c];
                const float* src_row = cond_base.data() + static_cast<size_t>(c) * frames_;
                float* dst_row = cond_step.data() + static_cast<size_t>(c) * frames_;
                for (int f = 0; f < frames_; ++f) dst_row[f] = src_row[f] + add_v;
            }
            kernel_->write_input(0, x_in, x_bytes);
            kernel_->write_input(1, cond_step.data(), c_bytes);
            if (!kernel_->eval()) return false;
            kernel_->read_output(0, vel_chunk.data(), x_bytes);
            return true;
        };

        for (int s = 0; s < steps; ++s) {
            if (!eval_vel(x_chunk.data(), t_embs[static_cast<size_t>(s)].data())) return {};
            if (solver == OdeSolver::Midpoint) {
                for (size_t i = 0; i < x_chunk.size(); ++i) {
                    x_mid[i] = x_chunk[i] + 0.5f * dt * vel_chunk[i];
                }
                if (!eval_vel(x_mid.data(), t_mid_embs[static_cast<size_t>(s)].data())) return {};
                for (size_t i = 0; i < x_chunk.size(); ++i) x_chunk[i] += dt * vel_chunk[i];
            } else if (solver == OdeSolver::Consistency2Step) {
                // 2-step Heun predictor-corrector for Consistency / Rectified Flow (< 3 ms on M6 ANE)
                std::vector<float> v0 = vel_chunk;
                for (size_t i = 0; i < x_chunk.size(); ++i) {
                    x_mid[i] = x_chunk[i] + dt * v0[i];
                }
                if (!eval_vel(x_mid.data(), t_mid_embs[static_cast<size_t>(s)].data())) return {};
                for (size_t i = 0; i < x_chunk.size(); ++i) {
                    x_chunk[i] += 0.5f * dt * (v0[i] + vel_chunk[i]);
                }
            } else {
                // Euler or 1-step Consistency direct jump
                for (size_t i = 0; i < x_chunk.size(); ++i) x_chunk[i] += dt * vel_chunk[i];
            }
        }

        // Denormalize (mel = x * 6.0 - 6.0) & overlap-add into full_mel [num_frames, 128]
        const bool is_first = (start_f == 0);
        for (int f = 0; f < valid_f; ++f) {
            float* dst_frame = full_mel.data() + static_cast<size_t>(start_f + f) * 128;
            const bool in_ov = (!is_first && f < overlap_frames_);
            const float w = in_ov ? fade_in[static_cast<size_t>(f)] : 1.0f;
            for (int c = 0; c < 128; ++c) {
                const float m_val = x_chunk[static_cast<size_t>(c) * frames_ + f] * mel_scale_ + mel_bias_;
                dst_frame[c] = in_ov ? (dst_frame[c] * (1.0f - w) + m_val * w) : m_val;
            }
        }
        chunks++;
        if (start_f + frames_ >= num_frames) break;
    }

    const double total_ms = std::chrono::duration<double, std::milli>(
                                std::chrono::steady_clock::now() - t0).count();
    if (out_stats) {
        const int evals_per_step = (solver == OdeSolver::Midpoint) ? 2 : 1;
        out_stats->total_ms = total_ms;
        out_stats->per_step_ms = total_ms / static_cast<double>(std::max(1, steps * evals_per_step * chunks));
        out_stats->steps = steps;
        out_stats->frames = num_frames;
        out_stats->chunks = chunks;
        out_stats->solver = solver;
    }
    return full_mel;
}

} // namespace kuseu::diffsinger
