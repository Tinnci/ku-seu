#pragma once

#include "public.sdk/source/common/pluginview.h"
#include "public.sdk/source/vst/vsteditcontroller.h"

namespace kuseu::vst3 {

// Vocal-centered native Cocoa + Metal Studio IPlugView for ku-seu.vst3:
// - Continuous F0 pitch & vibrato curve overlay (with interactive Pitch Draw tool)
// - Live DiffSinger phoneme chips (consonant/vowel color-coded) below every note
// - Double-click inline lyric editing with instant dictionary re-phonemization
// - 4 switchable paintable vocal expression lanes (Tension, Breathiness, Dynamics, Gender)
// - Bi-directional VST3 parameter controls (wired to EditController) + ANE telemetry HUD
class KuSeuMetalView : public Steinberg::CPluginView {
public:
    explicit KuSeuMetalView(Steinberg::Vst::EditController* controller = nullptr);
    ~KuSeuMetalView() override;

    Steinberg::tresult PLUGIN_API isPlatformTypeSupported(Steinberg::FIDString type) SMTG_OVERRIDE;
    Steinberg::tresult PLUGIN_API attached(void* parent, Steinberg::FIDString type) SMTG_OVERRIDE;
    Steinberg::tresult PLUGIN_API removed() SMTG_OVERRIDE;
    Steinberg::tresult PLUGIN_API onSize(Steinberg::ViewRect* newSize) SMTG_OVERRIDE;
    Steinberg::tresult PLUGIN_API canResize() SMTG_OVERRIDE { return Steinberg::kResultTrue; }
    Steinberg::tresult PLUGIN_API checkSizeConstraint(Steinberg::ViewRect* rect) SMTG_OVERRIDE;

    // Captures a pixel-accurate Retina PNG screenshot of the live Metal + CoreAnimation view.
    bool save_screenshot(const char* png_path);
    // Switch active view mode: 0 = Piano Roll Studio, 1 = Vocoflex-style 2D Timbre Space
    void set_view_mode(int mode);

private:
    Steinberg::Vst::EditController* controller_ = nullptr;
    void* ns_view_ = nullptr; // retained KuSeuVocalStudioView*
};

} // namespace kuseu::vst3
