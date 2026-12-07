#include "kuseu_controller.hpp"
#include "kuseu_view.hpp"

#include "pluginterfaces/base/ustring.h"
#include "pluginterfaces/gui/iplugview.h"
#include <cstring>

namespace kuseu::vst3 {

using namespace Steinberg;
using namespace Steinberg::Vst;

tresult PLUGIN_API KuSeuController::initialize(FUnknown* context) {
    tresult res = EditController::initialize(context);
    if (res != kResultOk) return res;

    parameters.addParameter(STR16("Output Gain"), STR16("%"), 0, 0.85, ParameterInfo::kCanAutomate, kParamGain);
    parameters.addParameter(STR16("Expression"), STR16("%"), 0, 1.0, ParameterInfo::kCanAutomate, kParamExpression);
    parameters.addParameter(STR16("Breathiness"), STR16(""), 0, 0.5, ParameterInfo::kCanAutomate, kParamBreathiness);
    parameters.addParameter(STR16("Tension"), STR16(""), 0, 0.5, ParameterInfo::kCanAutomate, kParamTension);
    parameters.addParameter(STR16("Pitch Shift"), STR16("st"), 0, 0.5, ParameterInfo::kCanAutomate, kParamPitchShift);
    parameters.addParameter(STR16("Diffusion Steps"), STR16("steps"), 49, 19.0 / 49.0, ParameterInfo::kCanAutomate, kParamDiffusionSteps);
    parameters.addParameter(STR16("ANE Direct Mode"), STR16(""), 1, 1.0, ParameterInfo::kCanAutomate, kParamAneBackend);

    return kResultOk;
}

IPlugView* PLUGIN_API KuSeuController::createView(FIDString name) {
    if (name && std::strcmp(name, ViewType::kEditor) == 0) {
        return new KuSeuMetalView(this);
    }
    return nullptr;
}

} // namespace kuseu::vst3
