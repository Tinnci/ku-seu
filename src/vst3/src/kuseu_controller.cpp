#include "kuseu_controller.hpp"
#include "kuseu_view.hpp"

#include "base/source/fstreamer.h"
#include "pluginterfaces/base/ustring.h"
#include "pluginterfaces/gui/iplugview.h"
#include <algorithm>
#include <cstring>

namespace kuseu::vst3 {

using namespace Steinberg;
using namespace Steinberg::Vst;

tresult PLUGIN_API KuSeuController::initialize(FUnknown* context) {
    tresult res = EditController::initialize(context);
    if (res != kResultOk) return res;

    // Human-readable DAW parameters (clean display in Ableton Live Device View & Automation)
    auto* pGain = new RangeParameter(STR16("Output Gain"), kParamGain, STR16("%"),
                                     0.0, 100.0, 85.0, 0, ParameterInfo::kCanAutomate);
    pGain->setPrecision(0);
    parameters.addParameter(pGain);

    auto* pExpr = new RangeParameter(STR16("Expression"), kParamExpression, STR16("%"),
                                     0.0, 100.0, 100.0, 0, ParameterInfo::kCanAutomate);
    pExpr->setPrecision(0);
    parameters.addParameter(pExpr);

    auto* pBreath = new RangeParameter(STR16("Breathiness"), kParamBreathiness, STR16("%"),
                                       -100.0, 100.0, 0.0, 0, ParameterInfo::kCanAutomate);
    pBreath->setPrecision(0);
    parameters.addParameter(pBreath);

    auto* pTension = new RangeParameter(STR16("Tension"), kParamTension, STR16("%"),
                                        -100.0, 100.0, 0.0, 0, ParameterInfo::kCanAutomate);
    pTension->setPrecision(0);
    parameters.addParameter(pTension);

    auto* pPitch = new RangeParameter(STR16("Pitch Shift"), kParamPitchShift, STR16("st"),
                                      -12.0, 12.0, 0.0, 0, ParameterInfo::kCanAutomate);
    pPitch->setPrecision(1);
    parameters.addParameter(pPitch);

    auto* pSteps = new RangeParameter(STR16("Diffusion Steps"), kParamDiffusionSteps, STR16("steps"),
                                      1.0, 50.0, 20.0, 49, ParameterInfo::kCanAutomate);
    pSteps->setPrecision(0);
    parameters.addParameter(pSteps);

    auto* pAne = new StringListParameter(STR16("ANE Direct Mode"), kParamAneBackend, nullptr,
                                         ParameterInfo::kCanAutomate | ParameterInfo::kIsList);
    pAne->appendString(STR16("ORT CPU"));
    pAne->appendString(STR16("ANE Direct"));
    pAne->setNormalized(1.0);
    parameters.addParameter(pAne);

    auto* pGrowl = new RangeParameter(STR16("Growl"), kParamGrowl, STR16("%"),
                                      0.0, 100.0, 0.0, 0, ParameterInfo::kCanAutomate);
    pGrowl->setPrecision(0);
    parameters.addParameter(pGrowl);

    auto* pFalsetto = new RangeParameter(STR16("Falsetto"), kParamFalsetto, STR16("%"),
                                         0.0, 100.0, 0.0, 0, ParameterInfo::kCanAutomate);
    pFalsetto->setPrecision(0);
    parameters.addParameter(pFalsetto);

    auto* pVoicing = new RangeParameter(STR16("Voicing"), kParamVoicing, STR16("%"),
                                        0.0, 100.0, 100.0, 0, ParameterInfo::kCanAutomate);
    pVoicing->setPrecision(0);
    parameters.addParameter(pVoicing);

    return kResultOk;
}

tresult PLUGIN_API KuSeuController::setComponentState(IBStream* state) {
    if (!state) return kResultFalse;
    IBStreamer streamer(state, kLittleEndian);
    int32 version = 0;
    if (!streamer.readInt32(version) || version < 1 || version > 4) return kResultOk;

    // v1..v4 share the same leading parameter block; v4 appends JSON project state (handled by Processor).
    float gain = 0.85f, expr = 1.0f, breath = 0.0f, tension = 0.0f, pitch = 0.0f;
    int32 steps = 20;
    if (streamer.readFloat(gain)) setParamNormalized(kParamGain, std::clamp<double>(gain, 0.0, 1.0));
    if (streamer.readFloat(expr)) setParamNormalized(kParamExpression, std::clamp<double>(expr, 0.0, 1.0));
    if (streamer.readFloat(breath)) setParamNormalized(kParamBreathiness, std::clamp<double>((breath + 1.0) * 0.5, 0.0, 1.0));
    if (streamer.readFloat(tension)) setParamNormalized(kParamTension, std::clamp<double>((tension + 1.0) * 0.5, 0.0, 1.0));
    if (streamer.readFloat(pitch)) setParamNormalized(kParamPitchShift, std::clamp<double>((pitch + 12.0) / 24.0, 0.0, 1.0));
    if (streamer.readInt32(steps)) setParamNormalized(kParamDiffusionSteps, std::clamp<double>((steps - 1.0) / 49.0, 0.0, 1.0));
    if (version >= 3) {
        float growl = 0.0f, falsetto = 0.0f, voicing = 1.0f;
        if (streamer.readFloat(growl)) setParamNormalized(kParamGrowl, std::clamp<double>(growl, 0.0, 1.0));
        if (streamer.readFloat(falsetto)) setParamNormalized(kParamFalsetto, std::clamp<double>(falsetto, 0.0, 1.0));
        if (streamer.readFloat(voicing)) setParamNormalized(kParamVoicing, std::clamp<double>(voicing, 0.0, 1.0));
    }
    return kResultOk;
}

IPlugView* PLUGIN_API KuSeuController::createView(FIDString name) {
    if (name && std::strcmp(name, ViewType::kEditor) == 0) {
        return new KuSeuMetalView(this);
    }
    return nullptr;
}

} // namespace kuseu::vst3
