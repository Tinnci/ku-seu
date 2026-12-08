#pragma once

#include <cstdint>

namespace kuseu::vst3 {

// Unique 128-bit VST3 FUIDs for ku-seu Processor and EditController.
// Stable and Dev channels use distinct FUIDs so ku-seu.vst3 and ku-seu-dev.vst3
// can be installed and loaded side-by-side inside Ableton Live without collision.
#if defined(KUSEU_IS_DEV) && KUSEU_IS_DEV
inline constexpr uint32_t kProcessorUid[4]  = {0x4B555345, 0x5550524F, 0x44455621, 0x20261208};
inline constexpr uint32_t kControllerUid[4] = {0x4B555345, 0x55435452, 0x44455621, 0x20261208};
#else
inline constexpr uint32_t kProcessorUid[4]  = {0x4B555345, 0x5550524F, 0x43414E45, 0x20261207};
inline constexpr uint32_t kControllerUid[4] = {0x4B555345, 0x55435452, 0x4C414E45, 0x20261207};
#endif

enum ParamId : uint32_t {
    kParamGain = 0,
    kParamExpression = 1,
    kParamBreathiness = 2,
    kParamTension = 3,
    kParamPitchShift = 4,
    kParamDiffusionSteps = 5,
    kParamAneBackend = 6,
    kParamGrowl = 7,
    kParamFalsetto = 8,
    kParamVoicing = 9,
};

} // namespace kuseu::vst3
