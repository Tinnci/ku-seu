#pragma once

#include "kuseu/diffsinger/voicebank.hpp"
#include "kuseu/dsp/phrase_buffer.hpp"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace kuseu::diffsinger {

struct NoteEvent {
    double start_beat = 0.0;
    double duration_beats = 1.0;
    int midi_note = 60;
    std::string lyric;
    std::string lang = "en";
};

struct RenderParams {
    double bpm = 120.0;
    int diffusion_steps = 20;
    float expression = 1.0f;
    float breathiness = 0.0f;
    float tension = 0.0f;
    float pitch_shift_semitones = 0.0f;
};

enum class ExecutionBackend {
    AneDirectMil,   // Primary: _ANEInMemoryModel raw MIL 1.3 + IOSurface zero-copy
    MetalHybrid,    // Secondary: ANE + Metal compute shaders for dynamic ops
    CpuAccelerate,  // Fallback: ARM64 SME2 / AMX via Accelerate
};

class DiffSingerPipeline {
public:
    virtual ~DiffSingerPipeline() = default;

    virtual bool load(const VoicebankConfig& config, ExecutionBackend backend) = 0;

    // Synthesizes a musical phrase (Linguistic -> Dur -> Pitch -> Variance -> Acoustic -> Vocoder)
    // and returns an immutable PCM buffer ready for LockFreePhraseTimeline::publish().
    virtual std::shared_ptr<const dsp::RenderedPhrase> render_phrase(
        const std::vector<NoteEvent>& notes,
        const RenderParams& params) = 0;
};

} // namespace kuseu::diffsinger
