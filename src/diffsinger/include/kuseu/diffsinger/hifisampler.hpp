#pragma once

#include "kuseu/diffsinger/ane_vocoder.hpp"
#include "kuseu/diffsinger/ustx.hpp"
#include "kuseu/dsp/phrase_buffer.hpp"

#include <filesystem>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

namespace kuseu::diffsinger {

// Standard UTAU oto.ini entry:
// filename.wav=alias,offset_ms,consonant_ms,cutoff_ms,preutterance_ms,overlap_ms
struct OtoEntry {
    std::string wav_filename;
    std::string alias;
    float offset_ms = 0.0f;       // start offset from beginning of WAV
    float consonant_ms = 0.0f;    // fixed unstretched consonant length after offset
    float cutoff_ms = 0.0f;       // <0: length from offset; >0: ms from end of WAV
    float preutterance_ms = 0.0f; // onset shift before note start
    float overlap_ms = 0.0f;      // crossfade overlap with previous note
};

// Built-in In-Process ANE HiFiSampler for classic UTAU CV/VCV/CVVC .oto sample voicebanks.
// Replaces external HTTP/exe resampler bridges by running vDSP Mel extraction + consonant-preserving
// vowel stretching + formant warping directly into ku-seu's 131x RT Apple Neural Engine vocoder!
class AneHiFiSampler {
public:
    bool load_oto_voicebank(const std::filesystem::path& voicebank_dir);
    bool is_loaded() const noexcept { return !entries_.empty(); }
    size_t entry_count() const noexcept { return entries_.size(); }
    const OtoEntry* find_entry(const std::string& alias) const;

    // Extracts 128-bin log-mel spectrogram [num_frames, 128] from 44.1 kHz mono PCM via Accelerate vDSP FFT.
    static std::vector<float> extract_log_mel_128(
        const float* pcm,
        size_t num_samples,
        int sample_rate = 44100,
        int n_fft = 2048,
        int hop_size = 512,
        int n_mels = 128);

    // Reads a 16-bit PCM WAV file into normalized [-1, +1] mono float samples.
    static bool read_wav_mono(const std::filesystem::path& wav_path,
                              std::vector<float>& out_pcm,
                              int& out_sample_rate);

    // Renders classic UTAU notes using loaded oto.ini samples + in-process ANE vocoder.
    std::shared_ptr<const dsp::RenderedPhrase> render_notes(
        const std::vector<UstxNote>& notes,
        const dsp::TempoMap& tempo_map,
        AneVocoder& vocoder) const;

private:
    std::filesystem::path root_dir_;
    std::vector<OtoEntry> entries_;
    std::unordered_map<std::string, size_t> alias_index_;
};

} // namespace kuseu::diffsinger
