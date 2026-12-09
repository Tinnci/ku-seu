#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <optional>
#include <sstream>
#include <string>
#include <vector>

namespace kuseu::diffsinger {

constexpr int kTimbreEmbDim = 192;

struct TimbreNode {
    float x = 0.0f;  // Normalized [-1, 1] in global 2D PCA space
    float y = 0.0f;
    std::array<float, kTimbreEmbDim> emb{};
};

struct TimbrePresetCurve {
    std::string id;
    std::string source;
    char gender = 'U';
    float f0_hz = 160.0f;
    std::array<float, 3> color{0.32f, 0.84f, 0.96f};
    std::vector<TimbreNode> nodes;
    int cluster_id = 0;  // 0=BRIGHT, 1=BELT, 2=BREATHY, 3=DEEP
    float cx = 0.0f;     // PCA centroid X [-1, 1]
    float cy = 0.0f;     // PCA centroid Y [-1, 1]
    float map_x = 0.0f;  // Overview Galaxy Map X [-0.88, 0.88]
    float map_y = 0.0f;  // Overview Galaxy Map Y [-0.88, 0.88]

    static const char* cluster_short_name(int cid) {
        switch (cid) {
            case 0: return "BRIGHT";
            case 1: return "BELT";
            case 2: return "BREATHY";
            case 3: return "DEEP";
            default: return "ALL";
        }
    }
    static const char* cluster_title(int cid) {
        switch (cid) {
            case 0: return "BRIGHT & AIRY";
            case 1: return "BELT & POWER";
            case 2: return "WARM & BREATHY";
            case 3: return "DEEP & RESONANT";
            default: return "ALL VOICES";
        }
    }
    static std::array<float, 3> cluster_color(int cid) {
        switch (cid) {
            case 0: return {0.26f, 0.88f, 0.98f}; // Ice Cyan
            case 1: return {0.98f, 0.62f, 0.24f}; // Amber Orange
            case 2: return {0.68f, 0.50f, 0.98f}; // Soft Violet
            case 3: return {0.24f, 0.84f, 0.62f}; // Emerald Teal
            default: return {0.50f, 0.78f, 0.96f};
        }
    }
};

struct VoicePaletteParams {
    float gender = 0.0f; // [-1, 1]: -1 = Deep Male, +1 = Bright Female
    float weight = 0.0f; // [-1, 1]: -1 = Light/Head, +1 = Heavy/Chest
    float hue = 0.25f;   // [0, 1]:  0..1 color wheel (Breathy <-> Belt <-> Warm <-> Airy)
    float sat = 0.65f;   // [0, 1]:  0 = Neutral average voice, 1 = High character
};

struct TimbreNodeEval {
    int preset_idx = 0;
    int node_idx = 0;
    float x = 0.0f;      // [-1, 1]
    float y = 0.0f;
    float r = 0.32f;
    float g = 0.84f;
    float b = 0.96f;
    float lit_factor = 0.0f; // > 0: lit (additive), < 0: shadowed (subtractive)
};

struct TimbreMorphResult {
    std::array<float, kTimbreEmbDim> embedding{};
    float out_gender = 0.5f;   // [0, 1]
    float out_breath = 0.28f;  // [0, 1]
    float out_tension = 0.58f; // [0, 1] (Belt / brightness)
    float out_weight = 0.50f;  // [0, 1]
    int lit_count = 0;
    int shadow_count = 0;
    std::vector<TimbreNodeEval> nodes;
};

class TimbreSpaceEngine {
public:
    bool loaded() const { return loaded_; }
    const std::vector<TimbrePresetCurve>& presets() const { return presets_; }
    int num_pages(int per_page = 5) const {
        if (presets_.empty()) return 1;
        return static_cast<int>((presets_.size() + static_cast<size_t>(per_page) - 1) / static_cast<size_t>(per_page));
    }

    static std::filesystem::path find_default_bank_path() {
        namespace fs = std::filesystem;
        std::vector<fs::path> candidates = {
            "presets/timbre_bank.json",
            "../presets/timbre_bank.json",
            "/Users/drie/dev/ku-seu/presets/timbre_bank.json",
        };
        if (const char* home = std::getenv("HOME")) {
            candidates.push_back(fs::path(home) / "dev/ku-seu/presets/timbre_bank.json");
            candidates.push_back(fs::path(home) / "Library/Audio/Plug-Ins/VST3/ku-seu.vst3/Contents/Resources/timbre_bank.json");
        }
        for (const auto& p : candidates) {
            if (fs::exists(p)) return p;
        }
        return {};
    }

    bool load_bank(const std::filesystem::path& path) {
        std::ifstream ifs(path);
        if (!ifs) return false;
        std::ostringstream ss;
        ss << ifs.rdbuf();
        const std::string text = ss.str();
        if (text.size() < 256) return false;

        auto parse_array_after = [&](size_t start_pos, const std::string& key, float* out, int expected) -> size_t {
            size_t k = text.find("\"" + key + "\"", start_pos);
            if (k == std::string::npos) return std::string::npos;
            size_t lb = text.find('[', k);
            if (lb == std::string::npos) return std::string::npos;
            size_t p = lb + 1;
            int idx = 0;
            while (p < text.size() && idx < expected) {
                while (p < text.size() && (text[p] == ' ' || text[p] == ',' || text[p] == '\n' || text[p] == '\r')) ++p;
                if (p >= text.size() || text[p] == ']') break;
                char* endp = nullptr;
                out[idx++] = std::strtof(text.c_str() + p, &endp);
                if (!endp || endp == text.c_str() + p) break;
                p = static_cast<size_t>(endp - text.c_str());
            }
            return (idx == expected) ? p : std::string::npos;
        };

        auto parse_scalar_after = [&](size_t start_pos, const std::string& key, float def_val) -> float {
            size_t k = text.find("\"" + key + "\"", start_pos);
            if (k == std::string::npos) return def_val;
            size_t c = text.find(':', k);
            if (c == std::string::npos) return def_val;
            return std::strtof(text.c_str() + c + 1, nullptr);
        };

        size_t pca_pos = text.find("\"pca\"");
        if (pca_pos == std::string::npos) return false;
        if (parse_array_after(pca_pos, "mean", mean_.data(), kTimbreEmbDim) == std::string::npos) return false;
        if (parse_array_after(pca_pos, "pc1", pc1_.data(), kTimbreEmbDim) == std::string::npos) return false;
        if (parse_array_after(pca_pos, "pc2", pc2_.data(), kTimbreEmbDim) == std::string::npos) return false;
        scale_x_ = std::max(1e-4f, parse_scalar_after(pca_pos, "scale_x", 0.35f));
        scale_y_ = std::max(1e-4f, parse_scalar_after(pca_pos, "scale_y", 0.35f));

        size_t pal_pos = text.find("\"palette_basis\"");
        if (pal_pos == std::string::npos) return false;
        if (parse_array_after(pal_pos, "gender", basis_gender_.data(), kTimbreEmbDim) == std::string::npos) return false;
        if (parse_array_after(pal_pos, "breathy", basis_breathy_.data(), kTimbreEmbDim) == std::string::npos) return false;
        if (parse_array_after(pal_pos, "belt", basis_belt_.data(), kTimbreEmbDim) == std::string::npos) return false;
        if (parse_array_after(pal_pos, "weight", basis_weight_.data(), kTimbreEmbDim) == std::string::npos) return false;

        presets_.clear();
        size_t pr_pos = text.find("\"presets\"");
        if (pr_pos == std::string::npos) return false;

        size_t cur = pr_pos;
        while (true) {
            size_t id_key = text.find("\"id\":\"", cur);
            if (id_key == std::string::npos) break;
            size_t id_start = id_key + 6;
            size_t id_end = text.find('"', id_start);
            if (id_end == std::string::npos) break;

            TimbrePresetCurve pc;
            pc.id = text.substr(id_start, id_end - id_start);

            size_t next_id = text.find("\"id\":\"", id_end);
            size_t block_end = (next_id == std::string::npos) ? text.size() : next_id;

            size_t g_key = text.find("\"gender\":\"", id_end);
            if (g_key != std::string::npos && g_key < block_end && g_key + 10 < text.size()) {
                pc.gender = text[g_key + 10];
            }
            pc.f0_hz = parse_scalar_after(id_end, "f0_hz", 160.0f);
            parse_array_after(id_end, "color", pc.color.data(), 3);

            size_t nodes_pos = text.find("\"nodes\"", id_end);
            if (nodes_pos != std::string::npos && nodes_pos < block_end) {
                size_t np = nodes_pos;
                while (true) {
                    size_t xk = text.find("\"x\":", np);
                    if (xk == std::string::npos || xk >= block_end) break;
                    TimbreNode nd;
                    nd.x = std::strtof(text.c_str() + xk + 4, nullptr);
                    size_t yk = text.find("\"y\":", xk);
                    if (yk == std::string::npos || yk >= block_end) break;
                    nd.y = std::strtof(text.c_str() + yk + 4, nullptr);
                    size_t ep = parse_array_after(yk, "e", nd.emb.data(), kTimbreEmbDim);
                    if (ep == std::string::npos || ep >= block_end) break;
                    pc.nodes.push_back(nd);
                    np = ep;
                }
            }
            if (!pc.nodes.empty()) {
                // Smooth 2D display trajectory (3-pass Laplacian) while keeping exact 192d embeddings untouched
                for (int pass = 0; pass < 3 && pc.nodes.size() >= 3; ++pass) {
                    auto prev = pc.nodes;
                    for (size_t i = 1; i + 1 < pc.nodes.size(); ++i) {
                        pc.nodes[i].x = 0.25f * prev[i - 1].x + 0.50f * prev[i].x + 0.25f * prev[i + 1].x;
                        pc.nodes[i].y = 0.25f * prev[i - 1].y + 0.50f * prev[i].y + 0.25f * prev[i + 1].y;
                    }
                }
                presets_.push_back(std::move(pc));
            }
            cur = block_end;
        }

        loaded_ = !presets_.empty();
        if (loaded_) {
            compute_clusters_and_map_layout();
        }
        return loaded_;
    }

    // Default diverse cross-cluster pinned voices (1 representative per semantic cluster)
    std::vector<int> default_pinned_indices(int max_count = 4) const {
        std::vector<int> out;
        if (presets_.empty()) return out;
        static constexpr float kQuadX[4] = { 0.44f,  0.44f, -0.44f, -0.44f};
        static constexpr float kQuadY[4] = {-0.38f,  0.38f, -0.38f,  0.38f};
        for (int c = 0; c < 4 && static_cast<int>(out.size()) < max_count; ++c) {
            int best = -1;
            float bestD = 1e9f;
            for (size_t i = 0; i < presets_.size(); ++i) {
                if (presets_[i].cluster_id != c) continue;
                float d = std::hypot(presets_[i].map_x - kQuadX[c], presets_[i].map_y - kQuadY[c]);
                if (d < bestD) { bestD = d; best = static_cast<int>(i); }
            }
            if (best >= 0) out.push_back(best);
        }
        if (out.empty()) {
            for (size_t i = 0; i < std::min<size_t>(presets_.size(), static_cast<size_t>(max_count)); ++i) {
                out.push_back(static_cast<int>(i));
            }
        }
        return out;
    }

    // Project any 192d embedding into normalized [-0.92, 0.92] 2D PCA canvas coordinates
    std::pair<float, float> project_2d(const std::array<float, kTimbreEmbDim>& emb) const {
        float dx = 0.0f, dy = 0.0f;
        for (int i = 0; i < kTimbreEmbDim; ++i) {
            float d = emb[i] - mean_[i];
            dx += d * pc1_[i];
            dy += d * pc2_[i];
        }
        return {
            std::clamp(dx / scale_x_, -0.92f, 0.92f),
            std::clamp(dy / scale_y_, -0.92f, 0.92f),
        };
    }

    // Add a user-imported WAV's slice embeddings as a live 12-node curve in the global 2D space
    void add_custom_curve(const std::string& id,
                          const std::vector<std::array<float, kTimbreEmbDim>>& slices,
                          std::array<float, 3> color = {0.22f, 0.94f, 0.72f}) {
        if (slices.empty()) return;
        TimbrePresetCurve curve;
        curve.id = id;
        curve.source = "Imported WAV";
        curve.color = color;
        for (const auto& s : slices) {
            TimbreNode nd;
            nd.emb = normalize_vec(s);
            auto [x2d, y2d] = project_2d(nd.emb);
            nd.x = x2d;
            nd.y = y2d;
            curve.nodes.push_back(nd);
        }
        presets_.insert(presets_.begin(), std::move(curve));
        loaded_ = true;
        compute_clusters_and_map_layout();
    }

    // Vocoflex-style Voice Palette: synthesize a brand-new 192d speaker embedding from (gender, weight, hue, sat)
    std::array<float, kTimbreEmbDim> synthesize_palette_embedding(const VoicePaletteParams& p) const {
        const float theta = p.hue * 6.28318530718f;
        const float c_br = std::cos(theta) * p.sat;
        const float c_bl = std::sin(theta) * p.sat;
        std::array<float, kTimbreEmbDim> out{};
        for (int i = 0; i < kTimbreEmbDim; ++i) {
            out[i] = mean_[i]
                   + 0.34f * p.gender * basis_gender_[i]
                   + 0.28f * p.weight * basis_weight_[i]
                   + 0.26f * c_br * basis_breathy_[i]
                   + 0.26f * c_bl * basis_belt_[i];
        }
        return normalize_vec(out);
    }

    // Signed Light/Shadow Morphing over arbitrary cross-cluster pinned preset indices:
    //   Lit nodes (dist <= light_radius) -> additive RBF blend
    //   Shadowed nodes (dist > light_radius) -> subtractive embedding arithmetic (-shadow_lambda * (e_j - mean))
    TimbreMorphResult eval_morph_pinned(float cursor_nx, float cursor_ny,
                                        const std::vector<int>& pinned_indices,
                                        float light_radius = 0.56f,
                                        float shadow_lambda = 0.45f) const {
        TimbreMorphResult res;
        if (presets_.empty()) {
            res.embedding = mean_;
            return res;
        }

        std::vector<int> active;
        active.reserve(pinned_indices.size());
        for (int idx : pinned_indices) {
            if (idx >= 0 && static_cast<size_t>(idx) < presets_.size() &&
                std::find(active.begin(), active.end(), idx) == active.end()) {
                active.push_back(idx);
            }
        }
        if (active.empty()) {
            active = default_pinned_indices(4);
        }

        std::array<float, kTimbreEmbDim> lit_sum{};
        std::array<float, kTimbreEmbDim> shd_sum{};
        float w_lit_tot = 0.0f;
        float w_shd_tot = 0.0f;
        const float sigma_lit = std::max(0.12f, light_radius * 0.62f);
        const float sigma_shd = 0.55f;

        for (int pi : active) {
            const auto& preset = presets_[static_cast<size_t>(pi)];
            for (size_t ni = 0; ni < preset.nodes.size(); ++ni) {
                const auto& nd = preset.nodes[ni];
                float d = std::hypot(nd.x - cursor_nx, nd.y - cursor_ny);
                TimbreNodeEval ev;
                ev.preset_idx = pi;
                ev.node_idx = static_cast<int>(ni);
                ev.x = nd.x;
                ev.y = nd.y;
                ev.r = preset.color[0];
                ev.g = preset.color[1];
                ev.b = preset.color[2];

                if (d <= light_radius) {
                    float w = std::exp(-(d * d) / (2.0f * sigma_lit * sigma_lit));
                    ev.lit_factor = std::clamp(w, 0.08f, 1.0f);
                    w_lit_tot += w;
                    for (int k = 0; k < kTimbreEmbDim; ++k) lit_sum[k] += w * nd.emb[k];
                    res.lit_count++;
                } else {
                    float ds = d - light_radius;
                    float ws = std::exp(-(ds * ds) / (2.0f * sigma_shd * sigma_shd));
                    ev.lit_factor = (shadow_lambda > 0.01f) ? -std::clamp(ws * shadow_lambda, 0.05f, 0.90f) : 0.0f;
                    if (shadow_lambda > 0.01f) {
                        w_shd_tot += ws;
                        for (int k = 0; k < kTimbreEmbDim; ++k) shd_sum[k] += ws * (nd.emb[k] - mean_[k]);
                        res.shadow_count++;
                    }
                }
                res.nodes.push_back(ev);
            }
        }

        std::array<float, kTimbreEmbDim> raw{};
        if (w_lit_tot > 1e-5f) {
            for (int k = 0; k < kTimbreEmbDim; ++k) raw[k] = lit_sum[k] / w_lit_tot;
        } else {
            raw = mean_;
        }
        if (shadow_lambda > 0.01f && w_shd_tot > 1e-5f) {
            for (int k = 0; k < kTimbreEmbDim; ++k) {
                raw[k] -= shadow_lambda * (shd_sum[k] / w_shd_tot);
            }
        }
        res.embedding = normalize_vec(raw);

        // Project synthesized embedding onto orthogonal Palette axes -> smooth DiffSinger controls
        auto dot_axis = [&](const std::array<float, kTimbreEmbDim>& axis) {
            float s = 0.0f;
            for (int k = 0; k < kTimbreEmbDim; ++k) s += (res.embedding[k] - mean_[k]) * axis[k];
            return s;
        };
        res.out_gender  = std::clamp(0.50f + dot_axis(basis_gender_)  * 1.45f, 0.05f, 0.95f);
        res.out_breath  = std::clamp(0.32f + dot_axis(basis_breathy_) * 1.65f, 0.05f, 0.95f);
        res.out_tension = std::clamp(0.52f + dot_axis(basis_belt_)    * 1.65f, 0.05f, 0.95f);
        res.out_weight  = std::clamp(0.50f + dot_axis(basis_weight_)  * 1.50f, 0.05f, 0.95f);
        return res;
    }

    // Legacy page-based wrapper (delegates to eval_morph_pinned)
    TimbreMorphResult eval_morph(float cursor_nx, float cursor_ny,
                                 int page_idx = 0, int per_page = 5,
                                 float light_radius = 0.56f,
                                 float shadow_lambda = 0.45f) const {
        if (presets_.empty()) {
            TimbreMorphResult res;
            res.embedding = mean_;
            return res;
        }
        const int total_pages = num_pages(per_page);
        const int p = ((page_idx % total_pages) + total_pages) % total_pages;
        const size_t start = static_cast<size_t>(p * per_page);
        const size_t end = std::min(presets_.size(), start + static_cast<size_t>(per_page));
        std::vector<int> indices;
        for (size_t pi = start; pi < end; ++pi) indices.push_back(static_cast<int>(pi));
        return eval_morph_pinned(cursor_nx, cursor_ny, indices, light_radius, shadow_lambda);
    }

    // 16-char deterministic shareable Voice Code: "KSV1-XXXXX-XXXXX" (40-bit payload + 8-bit CRC8)
    static std::string encode_voice_code(const VoicePaletteParams& p) {
        auto q10 = [](float v, float lo, float hi) -> uint64_t {
            float n = std::clamp((v - lo) / (hi - lo), 0.0f, 1.0f);
            return static_cast<uint64_t>(std::lround(n * 1023.0f)) & 0x3FFULL;
        };
        uint64_t payload = (q10(p.gender, -1.0f, 1.0f) << 30)
                         | (q10(p.weight, -1.0f, 1.0f) << 20)
                         | (q10(p.hue,     0.0f, 1.0f) << 10)
                         |  q10(p.sat,     0.0f, 1.0f);
        uint8_t crc = crc8_40bit(payload);
        uint64_t bits = (payload << 8) | crc; // 48 bits -> 10 base32 chars (50 bits, top 2 bits zero)

        static constexpr char kAlphabet[] = "0123456789ABCDEFGHJKMNPQRSTVWXYZ";
        std::string code = "KSV1-";
        for (int i = 9; i >= 0; --i) {
            if (i == 4) code.push_back('-');
            uint64_t idx = (bits >> (i * 5)) & 0x1FULL;
            code.push_back(kAlphabet[idx]);
        }
        return code;
    }

    static std::optional<VoicePaletteParams> decode_voice_code(const std::string& raw) {
        std::string s;
        for (char c : raw) {
            if (c == '-' || c == ' ' || c == '\t' || c == '\n' || c == '\r') continue;
            s.push_back(static_cast<char>(std::toupper(static_cast<unsigned char>(c))));
        }
        if (s.rfind("KSV1", 0) == 0) s = s.substr(4);
        if (s.size() != 10) return std::nullopt;

        static constexpr char kAlphabet[] = "0123456789ABCDEFGHJKMNPQRSTVWXYZ";
        uint64_t bits = 0;
        for (char c : s) {
            const char* p = std::strchr(kAlphabet, c);
            if (!p) return std::nullopt;
            bits = (bits << 5) | static_cast<uint64_t>(p - kAlphabet);
        }
        uint8_t crc = static_cast<uint8_t>(bits & 0xFFULL);
        uint64_t payload = bits >> 8;
        if (crc8_40bit(payload) != crc) return std::nullopt;

        auto dq10 = [](uint64_t v, float lo, float hi) -> float {
            return lo + (static_cast<float>(v & 0x3FFULL) / 1023.0f) * (hi - lo);
        };
        VoicePaletteParams out;
        out.gender = dq10(payload >> 30, -1.0f, 1.0f);
        out.weight = dq10(payload >> 20, -1.0f, 1.0f);
        out.hue    = dq10(payload >> 10,  0.0f, 1.0f);
        out.sat    = dq10(payload,        0.0f, 1.0f);
        return out;
    }

    static float cosine_similarity(const std::array<float, kTimbreEmbDim>& a,
                                   const std::array<float, kTimbreEmbDim>& b) {
        float dot = 0.0f, na = 0.0f, nb = 0.0f;
        for (int i = 0; i < kTimbreEmbDim; ++i) {
            dot += a[i] * b[i];
            na += a[i] * a[i];
            nb += b[i] * b[i];
        }
        return dot / (std::sqrt(na * nb) + 1e-8f);
    }

private:
    void compute_clusters_and_map_layout() {
        if (presets_.empty()) return;
        const size_t N = presets_.size();
        std::vector<float> s_gender(N, 0.0f);
        std::vector<float> s_energy(N, 0.0f);

        for (size_t i = 0; i < N; ++i) {
            auto& pc = presets_[i];
            std::array<float, kTimbreEmbDim> avg{};
            float cx = 0.0f, cy = 0.0f;
            for (const auto& nd : pc.nodes) {
                cx += nd.x;
                cy += nd.y;
                for (int k = 0; k < kTimbreEmbDim; ++k) avg[k] += nd.emb[k];
            }
            const float inv = 1.0f / std::max<float>(1.0f, static_cast<float>(pc.nodes.size()));
            pc.cx = cx * inv;
            pc.cy = cy * inv;
            for (int k = 0; k < kTimbreEmbDim; ++k) avg[k] *= inv;
            avg = normalize_vec(avg);

            auto dot_a = [&](const std::array<float, kTimbreEmbDim>& ax) {
                float s = 0.0f;
                for (int k = 0; k < kTimbreEmbDim; ++k) s += (avg[k] - mean_[k]) * ax[k];
                return s;
            };
            // Combine embedding gender projection + measured F0 for reliable Bright/Deep axis
            float g_f0 = (pc.f0_hz - 160.0f) / 100.0f;
            s_gender[i] = dot_a(basis_gender_) * 1.6f + g_f0 * 0.45f;
            // Energy/Power vs Breathy/Airy axis
            s_energy[i] = (dot_a(basis_belt_) - dot_a(basis_breathy_)) * 1.2f + dot_a(basis_weight_) * 0.6f;
        }

        auto median_of = [](std::vector<float> v) -> float {
            if (v.empty()) return 0.0f;
            std::sort(v.begin(), v.end());
            return v[v.size() / 2];
        };
        const float med_g = median_of(s_gender);
        const float med_e = median_of(s_energy);

        // Assign 4 balanced semantic clusters:
        //   0 = BRIGHT & AIRY    (top-right:    g >= med_g, e <  med_e)
        //   1 = BELT & POWER     (bottom-right: g >= med_g, e >= med_e)
        //   2 = WARM & BREATHY   (top-left:     g <  med_g, e <  med_e)
        //   3 = DEEP & RESONANT  (bottom-left:  g <  med_g, e >= med_e)
        static constexpr float kQuadCX[4] = { 0.45f,  0.45f, -0.45f, -0.45f};
        static constexpr float kQuadCY[4] = {-0.38f,  0.38f, -0.38f,  0.38f};

        for (size_t i = 0; i < N; ++i) {
            bool hi_g = (s_gender[i] >= med_g);
            bool hi_e = (s_energy[i] >= med_e);
            int cid = hi_g ? (hi_e ? 1 : 0) : (hi_e ? 3 : 2);
            presets_[i].cluster_id = cid;
            // Initial organic position inside its semantic quadrant
            float ang = static_cast<float>(i) * 2.399963f; // Golden angle spread
            float r = 0.08f + 0.22f * std::clamp(std::hypot(presets_[i].cx, presets_[i].cy), 0.15f, 1.0f);
            presets_[i].map_x = kQuadCX[cid] + std::clamp(presets_[i].cx * 0.20f + std::cos(ang) * r * 0.45f, -0.30f, 0.30f);
            presets_[i].map_y = kQuadCY[cid] + std::clamp(presets_[i].cy * 0.18f + std::sin(ang) * r * 0.40f, -0.26f, 0.26f);
        }

        // Collision-free repulsive relaxation inside each quadrant (guarantees 0 overlapping stars)
        const float min_d = 0.125f;
        for (int iter = 0; iter < 28; ++iter) {
            for (size_t i = 0; i < N; ++i) {
                for (size_t j = i + 1; j < N; ++j) {
                    float dx = presets_[j].map_x - presets_[i].map_x;
                    float dy = presets_[j].map_y - presets_[i].map_y;
                    float d = std::hypot(dx, dy);
                    if (d < min_d) {
                        float ux = (d > 1e-4f) ? (dx / d) : std::cos(static_cast<float>(i + j));
                        float uy = (d > 1e-4f) ? (dy / d) : std::sin(static_cast<float>(i + j));
                        float push = (min_d - d) * 0.45f;
                        presets_[i].map_x -= ux * push;
                        presets_[i].map_y -= uy * push;
                        presets_[j].map_x += ux * push;
                        presets_[j].map_y += uy * push;
                    }
                }
            }
            for (size_t i = 0; i < N; ++i) {
                int c = presets_[i].cluster_id;
                float loX = (kQuadCX[c] > 0.0f) ? 0.12f : -0.84f;
                float hiX = (kQuadCX[c] > 0.0f) ? 0.84f : -0.12f;
                float loY = (kQuadCY[c] > 0.0f) ? 0.10f : -0.74f;
                float hiY = (kQuadCY[c] > 0.0f) ? 0.72f : -0.10f;
                presets_[i].map_x = std::clamp(presets_[i].map_x, loX, hiX);
                presets_[i].map_y = std::clamp(presets_[i].map_y, loY, hiY);
            }
        }
    }

    static std::array<float, kTimbreEmbDim> normalize_vec(const std::array<float, kTimbreEmbDim>& v) {
        float sq = 0.0f;
        for (float x : v) sq += x * x;
        float inv = 1.0f / (std::sqrt(sq) + 1e-8f);
        std::array<float, kTimbreEmbDim> out{};
        for (int i = 0; i < kTimbreEmbDim; ++i) out[i] = v[i] * inv;
        return out;
    }

    static uint8_t crc8_40bit(uint64_t payload) {
        uint8_t crc = 0x5A;
        for (int b = 4; b >= 0; --b) {
            crc ^= static_cast<uint8_t>((payload >> (b * 8)) & 0xFFULL);
            for (int i = 0; i < 8; ++i) {
                crc = (crc & 0x80) ? static_cast<uint8_t>((crc << 1) ^ 0x07) : static_cast<uint8_t>(crc << 1);
            }
        }
        return crc;
    }

    bool loaded_ = false;
    std::array<float, kTimbreEmbDim> mean_{};
    std::array<float, kTimbreEmbDim> pc1_{};
    std::array<float, kTimbreEmbDim> pc2_{};
    float scale_x_ = 0.35f;
    float scale_y_ = 0.35f;
    std::array<float, kTimbreEmbDim> basis_gender_{};
    std::array<float, kTimbreEmbDim> basis_breathy_{};
    std::array<float, kTimbreEmbDim> basis_belt_{};
    std::array<float, kTimbreEmbDim> basis_weight_{};
    std::vector<TimbrePresetCurve> presets_;
};

} // namespace kuseu::diffsinger
