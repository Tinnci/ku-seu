#include "kuseu_controller.hpp"
#include "kuseu_processor.hpp"

#include "public.sdk/source/main/pluginfactory.h"

#ifndef KUSEU_DISPLAY_NAME
#define KUSEU_DISPLAY_NAME "ku-seu"
#endif
#define stringPluginName KUSEU_DISPLAY_NAME

BEGIN_FACTORY_DEF("ku-seu", "https://github.com/Tinnci/ku-seu", "mailto:dev@ku-seu.local")

    DEF_CLASS2(
        INLINE_UID_FROM_FUID(Steinberg::FUID(
            kuseu::vst3::kProcessorUid[0], kuseu::vst3::kProcessorUid[1],
            kuseu::vst3::kProcessorUid[2], kuseu::vst3::kProcessorUid[3])),
        PClassInfo::kManyInstances,
        kVstAudioEffectClass,
        stringPluginName,
        Steinberg::Vst::kDistributable,
        Steinberg::Vst::PlugType::kInstrumentSynth,
        KUSEU_VERSION_STRING,
        kVstVersionString,
        kuseu::vst3::KuSeuProcessor::createInstance)

    DEF_CLASS2(
        INLINE_UID_FROM_FUID(Steinberg::FUID(
            kuseu::vst3::kControllerUid[0], kuseu::vst3::kControllerUid[1],
            kuseu::vst3::kControllerUid[2], kuseu::vst3::kControllerUid[3])),
        PClassInfo::kManyInstances,
        kVstComponentControllerClass,
        stringPluginName " Controller",
        0,
        "",
        KUSEU_VERSION_STRING,
        kVstVersionString,
        kuseu::vst3::KuSeuController::createInstance)

END_FACTORY
