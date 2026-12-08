#pragma once

#include "kuseu/diffsinger/ustx.hpp"

#include <filesystem>
#include <vector>

namespace kuseu::diffsinger {

struct VocalImportResult {
    std::vector<UstxNote> notes;
    std::vector<float> f0_contour_hz;
    double duration_sec = 0.0;
    int voiced_frames = 0;
};

// P2 (SPSinger / SRF-SVB paradigm):
// 1. Fast YIN F0 pitch tracker for dry vocal stems (60 Hz .. 1400 Hz)
// 2. Dry vocal WAV -> quantized UstxNotes with measured pitch & vibrato (SRF-SVB beautification)
// 3. 5-second reference vocal WAV -> global+local formant speaker embedding (zero-shot timbre adaptation)
class VocalImporter {
public:
    static std::vector<float> extract_f0_yin(
        const float* pcm,
        size_t num_samples,
        int sample_rate = 44100,
        int hop_size = 512,
        float min_hz = 65.0f,
        float max_hz = 1400.0f);

    static VocalImportResult transcribe_dry_vocal(
        const std::filesystem::path& wav_path,
        double bpm = 120.0,
        const std::string& default_lang = "en");

    // 5-second reference vocal WAV -> speaker embedding.
    // If encoder_onnx (ECAPA-TDNN / CAM++ ONNX checkpoint) is provided or auto-discovered,
    // runs in-process ONNX Runtime inference; otherwise uses Attentive Statistics Pooling (ASP) fallback.
    static std::vector<float> extract_timbre_embedding(
        const std::filesystem::path& ref_wav_path,
        size_t embed_dim = 256,
        const std::filesystem::path& encoder_onnx = {},
        bool* out_used_neural_encoder = nullptr);
};

} // namespace kuseu::diffsinger
