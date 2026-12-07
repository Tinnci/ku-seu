#pragma once

#include "public.sdk/source/common/pluginview.h"

namespace kuseu::vst3 {

// Native Cocoa + Metal GPU-accelerated Piano-Roll IPlugView for ku-seu.vst3.
class KuSeuMetalView : public Steinberg::CPluginView {
public:
    KuSeuMetalView();
    ~KuSeuMetalView() override;

    Steinberg::tresult PLUGIN_API isPlatformTypeSupported(Steinberg::FIDString type) SMTG_OVERRIDE;
    Steinberg::tresult PLUGIN_API attached(void* parent, Steinberg::FIDString type) SMTG_OVERRIDE;
    Steinberg::tresult PLUGIN_API removed() SMTG_OVERRIDE;
    Steinberg::tresult PLUGIN_API onSize(Steinberg::ViewRect* newSize) SMTG_OVERRIDE;
    Steinberg::tresult PLUGIN_API canResize() SMTG_OVERRIDE { return Steinberg::kResultTrue; }

private:
    void* ns_view_ = nullptr; // retained KuSeuPianoRollNSView*
};

} // namespace kuseu::vst3
