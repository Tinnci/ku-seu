#import <AppKit/AppKit.h>
#import <Metal/Metal.h>
#import <QuartzCore/QuartzCore.h>

#include "kuseu_view.hpp"
#include "kuseu/agent/agent_server.hpp"
#include "kuseu/diffsinger/timbre_space.hpp"
#include "kuseu/diffsinger/ustx.hpp"
#include "kuseu/log/logger.hpp"
#include "kuseu/vst3/plugin_ids.hpp"
#include "pluginterfaces/gui/iplugview.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <string>
#include <vector>

namespace {

struct Vertex2D {
    float x, y;
    float r, g, b, a;
};

struct SdfVertex {
    float x, y;
    float u, v;
    float r, g, b, a;
    float inner_r; // 0 = filled circle, >0 = ring inner radius [0..1]
};

struct RRectVertex {
    float x, y;           // NDC position
    float lx, ly;         // local pixel coords relative to center
    float hw, hh;         // half-size in logical points
    float rad;            // corner radius
    float bw;             // border width
    float fr, fg, fb, fa; // fill RGBA
    float br, bg, bb, ba; // border RGBA
    float spec;           // subtle top specular highlight [0..1]
};

enum class FontRole {
    HeroWide,
    Condensed,
    CondensedBold,
    TabularMono,
    TabularMonoBold,
    Body,
    BodyBold,
};

static NSString* const kMetalShaderSrc = @R"(
#include <metal_stdlib>
using namespace metal;

struct VertexOut {
    float4 pos [[position]];
    float4 col;
};

vertex VertexOut vs_main(uint vid [[vertex_id]], const device float* data [[buffer(0)]]) {
    VertexOut out;
    uint base = vid * 6;
    out.pos = float4(data[base + 0], data[base + 1], 0.0, 1.0);
    out.col = float4(data[base + 2], data[base + 3], data[base + 4], data[base + 5]);
    return out;
}

fragment float4 fs_main(VertexOut in [[stage_in]]) {
    return in.col;
}

struct BgOut {
    float4 pos [[position]];
    float2 uv;
};

vertex BgOut vs_timbre_bg(uint vid [[vertex_id]]) {
    float2 pts[3] = { float2(-1.0, -1.0), float2(3.0, -1.0), float2(-1.0, 3.0) };
    BgOut o;
    o.pos = float4(pts[vid], 0.0, 1.0);
    o.uv = pts[vid] * 0.5 + 0.5;
    o.uv.y = 1.0 - o.uv.y;
    return o;
}

fragment float4 fs_timbre_bg(BgOut in [[stage_in]]) {
    float2 uv = in.uv;
    // Deep studio obsidian base (#0E1015) so luminous curves & cluster clouds pop cleanly
    float3 col = float3(0.055, 0.063, 0.082);
    // Subtle volumetric stage-spotlight beams
    float b1 = exp(-pow((uv.x * 0.85 - uv.y * 0.55 - 0.10) * 3.2, 2.0)) * 0.042;
    float b2 = exp(-pow((uv.x * 0.70 + uv.y * 0.65 - 0.88) * 3.6, 2.0)) * 0.036;
    float glow = exp(-dot(uv - float2(0.50, 0.48), uv - float2(0.50, 0.48)) * 3.6) * 0.045;
    float vig = 1.0 - dot((uv - 0.5) * 1.18, (uv - 0.5) * 1.18) * 0.48;
    col = (col + float3(b1 * 0.85, b1 * 0.95, b1 * 1.12)
               + float3(b2 * 1.05, b2 * 0.92, b2 * 0.90)
               + float3(glow * 0.82, glow * 0.92, glow * 1.08)) * clamp(vig, 0.60, 1.05);
    return float4(col, 1.0);
}

struct SdfOut {
    float4 pos [[position]];
    float2 uv;
    float4 col;
    float inner_r;
};

vertex SdfOut vs_sdf(uint vid [[vertex_id]], const device float* data [[buffer(0)]]) {
    SdfOut o;
    uint b = vid * 9;
    o.pos = float4(data[b + 0], data[b + 1], 0.0, 1.0);
    o.uv = float2(data[b + 2], data[b + 3]);
    o.col = float4(data[b + 4], data[b + 5], data[b + 6], data[b + 7]);
    o.inner_r = data[b + 8];
    return o;
}

fragment float4 fs_sdf(SdfOut in [[stage_in]]) {
    float d = length(in.uv);
    if (d >= 1.0) discard_fragment();
    if (in.inner_r < -0.5) {
        // Soft optical radial bloom / glow falloff
        float falloff = pow(clamp(1.0 - d, 0.0, 1.0), 1.85);
        float a = falloff * in.col.a;
        if (a < 0.002) discard_fragment();
        return float4(in.col.rgb, a);
    }
    float aa = clamp(fwidth(d) * 1.35, 0.004, 0.14);
    float outer_a = 1.0 - smoothstep(1.0 - aa, 1.0, d);
    float inner_a = (in.inner_r > 0.001) ? smoothstep(in.inner_r - aa, in.inner_r, d) : 1.0;
    float a = outer_a * inner_a * in.col.a;
    if (a < 0.002) discard_fragment();
    return float4(in.col.rgb, a);
}

struct RRectOut {
    float4 pos [[position]];
    float2 lp;
    float2 half_size;
    float rad;
    float bw;
    float4 fill_col;
    float4 border_col;
    float spec;
};

vertex RRectOut vs_rrect(uint vid [[vertex_id]], const device float* data [[buffer(0)]]) {
    RRectOut o;
    uint b = vid * 17;
    o.pos = float4(data[b + 0], data[b + 1], 0.0, 1.0);
    o.lp = float2(data[b + 2], data[b + 3]);
    o.half_size = float2(data[b + 4], data[b + 5]);
    o.rad = data[b + 6];
    o.bw = data[b + 7];
    o.fill_col = float4(data[b + 8], data[b + 9], data[b + 10], data[b + 11]);
    o.border_col = float4(data[b + 12], data[b + 13], data[b + 14], data[b + 15]);
    o.spec = data[b + 16];
    return o;
}

fragment float4 fs_rrect(RRectOut in [[stage_in]]) {
    float r = clamp(in.rad, 0.0, min(in.half_size.x, in.half_size.y));
    float2 q = abs(in.lp) - (in.half_size - float2(r));
    float d = length(max(q, 0.0)) + min(max(q.x, q.y), 0.0) - r;
    float aa = max(fwidth(d), 0.5);
    float outer_cov = 1.0 - smoothstep(-aa * 0.5, aa * 0.5, d);
    if (outer_cov < 0.002) discard_fragment();

    float4 col = in.fill_col;
    if (in.spec > 0.001) {
        float top_dist = in.lp.y + in.half_size.y;
        float top_band = (1.0 - smoothstep(0.6, 2.2, top_dist)) * smoothstep(-1.0, 0.2, top_dist);
        col.rgb = min(col.rgb + float3(in.spec * 0.14 * top_band), float3(1.0));
    }
    if (in.bw > 0.001 && in.border_col.a > 0.001) {
        float inner_cov = 1.0 - smoothstep(-in.bw - aa * 0.5, -in.bw + aa * 0.5, d);
        float border_mix = clamp(1.0 - inner_cov, 0.0, 1.0) * in.border_col.a;
        col.rgb = mix(col.rgb, in.border_col.rgb, border_mix);
        col.a = max(col.a, in.border_col.a * (1.0 - inner_cov));
    }
    col.a *= outer_cov;
    if (col.a < 0.002) discard_fragment();
    return col;
}
)";

bool is_black_key(int midi) {
    int n = midi % 12;
    return n == 1 || n == 3 || n == 6 || n == 8 || n == 10;
}

bool is_vowel_phoneme(const std::string& ph) {
    static const char* kVowels[] = {"aa","ae","ah","ao","aw","ay","eh","er","ey","ih","iy","ow","oy","uh","uw","ax"};
    auto slash = ph.find('/');
    std::string core = (slash != std::string::npos) ? ph.substr(slash + 1) : ph;
    for (const char* v : kVowels) {
        if (core == v) return true;
    }
    return false;
}

std::string midi_name(int midi) {
    static const char* kNames[12] = {"C","Db","D","Eb","E","F","Gb","G","Ab","A","Bb","B"};
    int oct = (midi / 12) - 1;
    return std::string(kNames[midi % 12]) + std::to_string(oct);
}

enum class ToolMode { Select = 0, PitchDraw = 1, LyricEdit = 2 };
enum class ExprLane { Tension = 0, Breathiness = 1, Dynamics = 2, Gender = 3, Growl = 4, Falsetto = 5, Voicing = 6 };
constexpr int kNumExprLanes = 7;

struct VocalNote {
    kuseu::diffsinger::UstxNote raw;
    std::vector<std::string> phonemes;
    std::vector<float> phoneme_ratios;
    float vibrato_depth = 0.28f; // semitones
    float pitch_offset = 0.0f;   // user sculpted pitch bend (semitones)
};

constexpr int kExprResolution = 4; // 4 control points per beat
constexpr int kMaxBeats = 380;

struct StudioSnapshot {
    std::vector<VocalNote> notes;
    std::vector<float> exprCurves[kNumExprLanes];
};

void append_rrect(std::vector<RRectVertex>& dst, float W, float H,
                  float x, float y, float w, float h, float radius,
                  float fillR, float fillG, float fillB, float fillA,
                  float borderR, float borderG, float borderB, float borderA,
                  float borderW = 1.0f, float spec = 0.0f) {
    if (w <= 0.5f || h <= 0.5f) return;
    const float hw = w * 0.5f;
    const float hh = h * 0.5f;
    const float pad = 1.0f;
    auto to_ndc_x = [&](float px) { return (px / W) * 2.0f - 1.0f; };
    auto to_ndc_y = [&](float py) { return 1.0f - (py / H) * 2.0f; };
    const float x0 = to_ndc_x(x - pad), x1 = to_ndc_x(x + w + pad);
    const float y0 = to_ndc_y(y - pad), y1 = to_ndc_y(y + h + pad);
    const float lx0 = -(hw + pad), lx1 = (hw + pad);
    const float ly0 = -(hh + pad), ly1 = (hh + pad);
    dst.push_back({x0, y0, lx0, ly0, hw, hh, radius, borderW, fillR, fillG, fillB, fillA, borderR, borderG, borderB, borderA, spec});
    dst.push_back({x1, y0, lx1, ly0, hw, hh, radius, borderW, fillR, fillG, fillB, fillA, borderR, borderG, borderB, borderA, spec});
    dst.push_back({x0, y1, lx0, ly1, hw, hh, radius, borderW, fillR, fillG, fillB, fillA, borderR, borderG, borderB, borderA, spec});
    dst.push_back({x1, y0, lx1, ly0, hw, hh, radius, borderW, fillR, fillG, fillB, fillA, borderR, borderG, borderB, borderA, spec});
    dst.push_back({x1, y1, lx1, ly1, hw, hh, radius, borderW, fillR, fillG, fillB, fillA, borderR, borderG, borderB, borderA, spec});
    dst.push_back({x0, y1, lx0, ly1, hw, hh, radius, borderW, fillR, fillG, fillB, fillA, borderR, borderG, borderB, borderA, spec});
}

void append_sdf_circle(std::vector<SdfVertex>& dst, float W, float H,
                       float cx, float cy, float rad,
                       float r, float g, float b, float a, float inner_r = 0.0f) {
    auto to_ndc_x = [&](float px) { return (px / W) * 2.0f - 1.0f; };
    auto to_ndc_y = [&](float py) { return 1.0f - (py / H) * 2.0f; };
    const float x0 = to_ndc_x(cx - rad), x1 = to_ndc_x(cx + rad);
    const float y0 = to_ndc_y(cy - rad), y1 = to_ndc_y(cy + rad);
    dst.push_back({x0, y0, -1.0f, -1.0f, r, g, b, a, inner_r});
    dst.push_back({x1, y0,  1.0f, -1.0f, r, g, b, a, inner_r});
    dst.push_back({x0, y1, -1.0f,  1.0f, r, g, b, a, inner_r});
    dst.push_back({x1, y0,  1.0f, -1.0f, r, g, b, a, inner_r});
    dst.push_back({x1, y1,  1.0f,  1.0f, r, g, b, a, inner_r});
    dst.push_back({x0, y1, -1.0f,  1.0f, r, g, b, a, inner_r});
}

} // namespace

@interface KuSeuVocalStudioView : NSView <NSTextFieldDelegate> {
    id<MTLDevice> _device;
    id<MTLCommandQueue> _queue;
    id<MTLRenderPipelineState> _pipeline;
    id<MTLRenderPipelineState> _timbreBgPipeline;
    id<MTLRenderPipelineState> _sdfPipeline;
    id<MTLRenderPipelineState> _rrectPipeline;
    CAMetalLayer* _metalLayer;

    Steinberg::Vst::EditController* _controller;
    kuseu::diffsinger::DictionaryPhonemizer _phonemizer;
    std::vector<VocalNote> _notes;
    std::string _projectName;
    double _bpm;

    // Viewport state
    float _scrollX;      // beats
    float _pxPerBeat;    // horizontal zoom
    int _minMidi;
    int _maxMidi;

    // Vocal UX state
    ToolMode _tool;
    ExprLane _activeLane;
    int _selectedNote;
    bool _draggingLane;
    bool _draggingPitch;
    int _draggingPhonemeSep; // -1 none, >=0 separator index between phoneme[sep] and phoneme[sep+1]
    int _draggingMacro; // -1 none, 0..3 macros

    // Smart Tool note editing & Snap Grid
    int _snapGrid; // 0=1/4, 1=1/8 (default), 2=1/16, 3=Off
    int _noteDragMode; // 0=none, 1=move, 2=resizeLeft, 3=resizeRight
    int64_t _dragOrigPosTicks;
    int64_t _dragOrigDurTicks;
    int _dragOrigMidi;
    float _dragStartX;
    float _dragStartY;
    bool _noteDragMoved;

    // 7 paintable expression lanes (Tension, Breathiness, Dynamics, Gender, Growl, Falsetto, Voicing)
    std::vector<float> _exprCurves[kNumExprLanes];
    int _renderQuality; // 0=ULTRA (2-step Consistency), 1=LQ (6-step RF), 2=MQ (8-step), 3=HQ (20-step)
    std::string _choirPreset;     // "" = Solo, or "unison_4" / "satb_4" / "broadway_6" / "cinematic_8"
    std::string _loudnessStd;     // "vocal_stem" | "ebu_r128" | "atsc_a85" | "gyt_262" | "streaming" | "off"
    float _lastLufs;

    // Vocal macro parameters (synced with VST3 controller)
    float _macros[4]; // 0:Tension, 1:Breathiness, 2:Expression, 3:PitchShift(norm)

    // Inline lyric & phoneme editors
    NSTextField* _lyricField;
    int _editingNoteIdx;
    bool _editingPhonemes; // false = lyric edit, true = direct phoneme override edit
    std::string _statusBanner;

    // Live sync with shared VocalSession + DAW transport & output peak meters
    std::shared_ptr<kuseu::agent::VocalSession> _session;
    uint64_t _lastSeenRev;
    NSTimer* _syncTimer;
    std::vector<Vertex2D> _lastVerts;
    std::vector<Vertex2D> _lastMidVerts;
    std::vector<SdfVertex> _lastSdfVerts;
    std::vector<RRectVertex> _lastRRectVerts;
    std::vector<RRectVertex> _lastOverlayRRectVerts;
    std::vector<Vertex2D> _lastOverlayVerts;
    std::vector<SdfVertex> _lastOverlaySdfVerts;

    // Hover feedback & cursor tracking
    NSPoint _hoverPt;
    bool _hasHover;
    int _hoverZone;
    NSTrackingArea* _trackingArea;
    int _viewMode; // 0 = Piano Roll Studio, 1 = Vocoflex-style 2D Timbre Space
    float _timbreCursorX; // normalized [0..1]
    float _timbreCursorY; // normalized [0..1]
    bool _draggingTimbreCursor;
    bool _draggingTimbrePitch;
    bool _realtimeMode;
    bool _dawConnected;
    bool _dawPlaying;
    double _dawBeat;
    float _meterL;
    float _meterR;

    // Pillar A & C: Auto-Render, Follow Playhead, Undo/Redo, Active Preset, Visual Phoneme Popover
    bool _followPlayhead;
    bool _autoRendering;
    uint64_t _autoRenderGen;
    int _activePresetIdx; // -1 none, 0:belting, 1:legato, 2:breathy, 3:whisper
    int _popoverNoteIdx;
    int _popoverPhonemeIdx;
    bool _dirty;
    std::string _currentUstxPath;
    std::string _activeVoiceColor;
    std::vector<StudioSnapshot> _undoStack;
    std::vector<StudioSnapshot> _redoStack;

    // 2D Timbre Space real 40-preset bank, Overview+Detail (MAP | STAGE), Voice Drawer & Palette
    kuseu::diffsinger::TimbreSpaceEngine _timbreEngine;
    kuseu::diffsinger::TimbreMorphResult _lastMorph;
    kuseu::diffsinger::VoicePaletteParams _paletteParams;
    int _timbrePage;
    int _timbreSubMode; // 0 = STAGE (Focus Morph), 1 = MAP (40-Voice Cluster Galaxy Overview)
    bool _showVoiceDrawer;
    int _drawerClusterFilter; // -1 = ALL, 0 = BRIGHT, 1 = BELT, 2 = BREATHY, 3 = DEEP
    float _drawerScrollY;
    std::vector<int> _pinnedVoices;
    float _formantShiftNorm; // 0.5 = 0.0 st, [0..1] -> [-12..+12] st
    bool _draggingTimbreFormant;
    int _hoveredPresetIdx;
    bool _shadowSubtract;
    bool _showPalette;
    bool _draggingPaletteXY;
    bool _draggingPaletteHue;
}
- (instancetype)initWithFrame:(NSRect)frame controller:(Steinberg::Vst::EditController*)ctrl;
- (void)syncMetalDrawableSize;
- (void)setViewMode:(int)mode;
- (void)renderFrame;
- (BOOL)saveScreenshotToPath:(NSString*)path;
@end

@implementation KuSeuVocalStudioView

- (instancetype)initWithFrame:(NSRect)frame controller:(Steinberg::Vst::EditController*)ctrl {
    self = [super initWithFrame:frame];
    if (self) {
        _controller = ctrl;
        _scrollX = 7.0f;
        _pxPerBeat = 58.0f;
        _minMidi = 56; // Ab3
        _maxMidi = 77; // F5
        _bpm = 135.0;
        _projectName = "Our Time (D-flat Major)";
        _tool = ToolMode::Select;
        _activeLane = ExprLane::Tension;
        _selectedNote = 0;
        _draggingLane = false;
        _draggingPitch = false;
        _draggingPhonemeSep = -1;
        _draggingMacro = -1;
        _snapGrid = 1; // 1/8 default
        _noteDragMode = 0;
        _dragOrigPosTicks = 0;
        _dragOrigDurTicks = 480;
        _dragOrigMidi = 60;
        _dragStartX = 0.0f;
        _dragStartY = 0.0f;
        _noteDragMoved = false;
        _editingNoteIdx = -1;
        _editingPhonemes = false;
        _session = kuseu::agent::global_session();
        _lastSeenRev = 0;
        _dawConnected = false;
        _dawPlaying = false;
        _dawBeat = 0.0;
        _meterL = 0.0f;
        _meterR = 0.0f;
        _followPlayhead = true;
        _autoRendering = false;
        _autoRenderGen = 0;
        _activePresetIdx = -1;
        _popoverNoteIdx = -1;
        _popoverPhonemeIdx = -1;
        _dirty = false;
        _activeVoiceColor = "Chiaki v1.7";
        _statusBanner = "Auto-Render ON (LQ 6-step) · Click Voice Hub for Import/Clone/HiFiSampler · Cmd+S Save";

        _macros[0] = 0.58f; // Tension (Broadway belt warmth)
        _macros[1] = 0.28f; // Breathiness
        _macros[2] = 0.88f; // Expression
        _macros[3] = 0.50f; // Pitch Shift (0 st)
        _renderQuality = 3; // HQ for manual render; Auto-Render defaults to LQ/ULTRA
        _choirPreset = "";
        _loudnessStd = "vocal_stem";
        _lastLufs = -16.0f;
        _viewMode = 0;
        _timbreCursorX = 0.45f;
        _timbreCursorY = 0.48f;
        _draggingTimbreCursor = false;
        _draggingTimbrePitch = false;
        _realtimeMode = true;
        _timbrePage = 0;
        _timbreSubMode = 0;
        _showVoiceDrawer = false;
        _drawerClusterFilter = -1;
        _drawerScrollY = 0.0f;
        _formantShiftNorm = 0.50f;
        _draggingTimbreFormant = false;
        _hoveredPresetIdx = -1;
        _shadowSubtract = true;
        _showPalette = false;
        _draggingPaletteXY = false;
        _draggingPaletteHue = false;
        _hoverPt = NSZeroPoint;
        _hasHover = false;
        _hoverZone = 0;
        _trackingArea = nil;
        if (auto bp = kuseu::diffsinger::TimbreSpaceEngine::find_default_bank_path(); !bp.empty()) {
            _timbreEngine.load_bank(bp);
            _pinnedVoices = _timbreEngine.default_pinned_indices(4);
        }

        const size_t nPts = kMaxBeats * kExprResolution;
        for (int l = 0; l < kNumExprLanes; ++l) {
            _exprCurves[l].resize(nPts);
            for (size_t i = 0; i < nPts; ++i) {
                float b = static_cast<float>(i) / kExprResolution;
                if (l == 0) _exprCurves[l][i] = 0.55f + 0.14f * std::sin(b * 0.45f);       // Tension
                if (l == 1) _exprCurves[l][i] = 0.25f + 0.10f * std::cos(b * 0.35f);       // Breathiness
                if (l == 2) _exprCurves[l][i] = 0.72f + 0.16f * std::sin(b * 0.28f + 0.5f);// Dynamics
                if (l == 3) _exprCurves[l][i] = 0.50f;                                     // Gender
                if (l == 4) _exprCurves[l][i] = 0.10f;                                     // Growl (HG)
                if (l == 5) _exprCurves[l][i] = 0.12f;                                     // Falsetto
                if (l == 6) _exprCurves[l][i] = 0.92f;                                     // Voicing (Hv)
            }
        }

        // Load Chiaki dictionary + real .ustx score
        if (const char* home = std::getenv("HOME")) {
            namespace fs = std::filesystem;
            fs::path chiaki = fs::path(home) / "Library/OpenUtau/Singers/Chiaki/files";
            _phonemizer.load(chiaki / "dictionary-en.txt", chiaki / "phonemes.json", "en/");

            fs::path ustx = fs::path(home) / "Composer/resources/OurTime_OpenUtau.ustx";
            if (auto proj = kuseu::diffsinger::load_ustx(ustx)) {
                if (!proj->name.empty()) _projectName = proj->name;
                if (proj->bpm > 0.0) _bpm = proj->bpm;
                for (const auto& n : proj->notes) {
                    VocalNote vn;
                    vn.raw = n;
                    vn.phonemes = _phonemizer.lookup_word(n.lyric);
                    vn.vibrato_depth = (n.duration_ticks >= 480) ? 0.34f : 0.12f;
                    _notes.push_back(std::move(vn));
                }
            }
        }

        _device = MTLCreateSystemDefaultDevice();
        if (_device) {
            _queue = [_device newCommandQueue];
            _metalLayer = [CAMetalLayer layer];
            _metalLayer.device = _device;
            _metalLayer.pixelFormat = MTLPixelFormatBGRA8Unorm;
            _metalLayer.framebufferOnly = YES;
            _metalLayer.opaque = YES;
            _metalLayer.geometryFlipped = YES; // Match NSView isFlipped=YES so CATextLayer y=0 is at top!
            CGFloat scale = NSScreen.mainScreen ? NSScreen.mainScreen.backingScaleFactor : 2.0;
            _metalLayer.contentsScale = scale;
            _metalLayer.frame = self.bounds;
            _metalLayer.drawableSize = CGSizeMake(std::max<CGFloat>(1.0, frame.size.width * scale),
                                                  std::max<CGFloat>(1.0, frame.size.height * scale));
            // Layer-hosting order in AppKit: set layer FIRST, then wantsLayer = YES!
            self.layer = _metalLayer;
            self.wantsLayer = YES;

            NSError* err = nil;
            id<MTLLibrary> lib = [_device newLibraryWithSource:kMetalShaderSrc options:nil error:&err];
            if (!lib) {
                KUSEU_LOG(Error, "ui", "msl_compile_error", err ? [[err localizedDescription] UTF8String] : "nil");
            } else {
                MTLRenderPipelineDescriptor* desc = [[MTLRenderPipelineDescriptor alloc] init];
                desc.vertexFunction = [lib newFunctionWithName:@"vs_main"];
                desc.fragmentFunction = [lib newFunctionWithName:@"fs_main"];
                desc.colorAttachments[0].pixelFormat = MTLPixelFormatBGRA8Unorm;
                desc.colorAttachments[0].blendingEnabled = YES;
                desc.colorAttachments[0].sourceRGBBlendFactor = MTLBlendFactorSourceAlpha;
                desc.colorAttachments[0].destinationRGBBlendFactor = MTLBlendFactorOneMinusSourceAlpha;
                desc.colorAttachments[0].sourceAlphaBlendFactor = MTLBlendFactorZero;
                desc.colorAttachments[0].destinationAlphaBlendFactor = MTLBlendFactorOne;
                _pipeline = [_device newRenderPipelineStateWithDescriptor:desc error:&err];
                if (!_pipeline) {
                    KUSEU_LOG(Error, "ui", "pipeline_error", err ? [[err localizedDescription] UTF8String] : "nil");
                }

                // Timbre Space volumetric spotlight background pipeline
                MTLRenderPipelineDescriptor* bgDesc = [[MTLRenderPipelineDescriptor alloc] init];
                bgDesc.vertexFunction = [lib newFunctionWithName:@"vs_timbre_bg"];
                bgDesc.fragmentFunction = [lib newFunctionWithName:@"fs_timbre_bg"];
                bgDesc.colorAttachments[0].pixelFormat = MTLPixelFormatBGRA8Unorm;
                _timbreBgPipeline = [_device newRenderPipelineStateWithDescriptor:bgDesc error:&err];

                // Anti-aliased SDF circle & glowing ring pipeline
                MTLRenderPipelineDescriptor* sdfDesc = [[MTLRenderPipelineDescriptor alloc] init];
                sdfDesc.vertexFunction = [lib newFunctionWithName:@"vs_sdf"];
                sdfDesc.fragmentFunction = [lib newFunctionWithName:@"fs_sdf"];
                sdfDesc.colorAttachments[0].pixelFormat = MTLPixelFormatBGRA8Unorm;
                sdfDesc.colorAttachments[0].blendingEnabled = YES;
                sdfDesc.colorAttachments[0].sourceRGBBlendFactor = MTLBlendFactorSourceAlpha;
                sdfDesc.colorAttachments[0].destinationRGBBlendFactor = MTLBlendFactorOneMinusSourceAlpha;
                sdfDesc.colorAttachments[0].sourceAlphaBlendFactor = MTLBlendFactorZero;
                sdfDesc.colorAttachments[0].destinationAlphaBlendFactor = MTLBlendFactorOne;
                _sdfPipeline = [_device newRenderPipelineStateWithDescriptor:sdfDesc error:&err];

                // Anti-aliased SDF rounded-rect pipeline (exact same alpha-preserving blend state)
                MTLRenderPipelineDescriptor* rrDesc = [[MTLRenderPipelineDescriptor alloc] init];
                rrDesc.vertexFunction = [lib newFunctionWithName:@"vs_rrect"];
                rrDesc.fragmentFunction = [lib newFunctionWithName:@"fs_rrect"];
                rrDesc.colorAttachments[0].pixelFormat = MTLPixelFormatBGRA8Unorm;
                rrDesc.colorAttachments[0].blendingEnabled = YES;
                rrDesc.colorAttachments[0].sourceRGBBlendFactor = MTLBlendFactorSourceAlpha;
                rrDesc.colorAttachments[0].destinationRGBBlendFactor = MTLBlendFactorOneMinusSourceAlpha;
                rrDesc.colorAttachments[0].sourceAlphaBlendFactor = MTLBlendFactorZero;
                rrDesc.colorAttachments[0].destinationAlphaBlendFactor = MTLBlendFactorOne;
                _rrectPipeline = [_device newRenderPipelineStateWithDescriptor:rrDesc error:&err];
                if (!_rrectPipeline) {
                    KUSEU_LOG(Error, "ui", "rrect_pipeline_error", err ? [[err localizedDescription] UTF8String] : "nil");
                }
            }
        }

        [self renderFrame];

        // 30 Hz lightweight sync with DAW transport/meters, VST3 automation parameters & Agent VocalSession
        __weak KuSeuVocalStudioView* weakSelf = self;
        _syncTimer = [NSTimer scheduledTimerWithTimeInterval:(1.0 / 30.0) repeats:YES block:^(NSTimer* _Nonnull t) {
            (void)t;
            KuSeuVocalStudioView* s = weakSelf;
            if (!s) return;
            bool needsRedraw = false;

            // 1. Pull bidirectional VST3 host automation -> Metal macro sliders
            if (s->_controller && s->_draggingMacro < 0) {
                const Steinberg::Vst::ParamID pids[4] = {
                    kuseu::vst3::kParamTension,
                    kuseu::vst3::kParamBreathiness,
                    kuseu::vst3::kParamExpression,
                    kuseu::vst3::kParamPitchShift,
                };
                for (int i = 0; i < 4; ++i) {
                    float nv = static_cast<float>(s->_controller->getParamNormalized(pids[i]));
                    if (std::fabs(nv - s->_macros[i]) > 0.002f) {
                        s->_macros[i] = nv;
                        needsRedraw = true;
                    }
                }
            }

            // 2. Pull lock-free DAW transport playhead, BPM & stereo peak meters
            if (s->_session) {
                const bool conn = s->_session->daw_connected();
                const bool play = s->_session->daw_playing();
                const double beat = s->_session->daw_beat();
                const double bpm = s->_session->daw_bpm();
                const float pkL = s->_session->take_daw_peak_l();
                const float pkR = s->_session->take_daw_peak_r();

                if (conn != s->_dawConnected || play != s->_dawPlaying ||
                    (play && std::fabs(beat - s->_dawBeat) > 0.005)) {
                    s->_dawConnected = conn;
                    s->_dawPlaying = play;
                    s->_dawBeat = beat;
                    if (conn && bpm > 10.0) s->_bpm = bpm;
                    // Follow Playhead: smoothly keep DAW playhead inside visible piano roll viewport
                    if (play && s->_followPlayhead) {
                        const float W = static_cast<float>(s.bounds.size.width);
                        const float visBeats = std::max(4.0f, (W - 58.0f) / s->_pxPerBeat);
                        if (beat < s->_scrollX + 0.5 || beat > s->_scrollX + visBeats - 1.5) {
                            s->_scrollX = std::max(0.0f, static_cast<float>(beat) - visBeats * 0.22f);
                        }
                    }
                    needsRedraw = true;
                }
                const float nextL = std::max(pkL, s->_meterL * 0.84f);
                const float nextR = std::max(pkR, s->_meterR * 0.84f);
                if (std::fabs(nextL - s->_meterL) > 0.004f || std::fabs(nextR - s->_meterR) > 0.004f) {
                    s->_meterL = (nextL < 0.003f) ? 0.0f : std::min(1.0f, nextL);
                    s->_meterR = (nextR < 0.003f) ? 0.0f : std::min(1.0f, nextR);
                    needsRedraw = true;
                }

                // 3. Pull Agent/CLI VocalSession note & render updates
                uint64_t rev = s->_session->revision();
                if (rev != s->_lastSeenRev) {
                    s->_lastSeenRev = rev;
                    std::lock_guard<std::mutex> lk(s->_session->mutex());
                    const auto& proj = s->_session->project_locked();
                    if (!proj.notes.empty()) {
                        s->_notes.clear();
                        s->_projectName = proj.name;
                        if (!s->_dawConnected) s->_bpm = proj.bpm;
                        for (const auto& n : proj.notes) {
                            VocalNote vn;
                            vn.raw = n;
                            for (const auto& ph : n.phonemes) {
                                vn.phonemes.push_back(ph.symbol);
                                vn.phoneme_ratios.push_back(ph.duration_ratio);
                            }
                            vn.vibrato_depth = n.vibrato_depth;
                            vn.pitch_offset = n.pitch_offset;
                            s->_notes.push_back(std::move(vn));
                        }
                        if (s->_selectedNote >= static_cast<int>(s->_notes.size())) {
                            s->_selectedNote = s->_notes.empty() ? -1 : static_cast<int>(s->_notes.size()) - 1;
                        }
                        const auto& st = s->_session->last_stats_locked();
                        if (st.total_ms > 0.0) {
                            char b[128];
                            std::snprintf(b, sizeof(b), "ANE Rendered %.0f ms (Vocoder %.1f ms) · Agent :59990",
                                          st.total_ms, st.ane_vocoder_ms);
                            s->_statusBanner = b;
                        }
                        needsRedraw = true;
                    }
                }
            }

            if (needsRedraw) {
                [s renderFrame];
            }
        }];
    }
    return self;
}

- (void)dealloc {
    [_syncTimer invalidate];
    _syncTimer = nil;
}

- (BOOL)isFlipped { return YES; }
- (BOOL)isOpaque { return YES; }
- (BOOL)acceptsFirstResponder { return YES; }
- (BOOL)wantsUpdateLayer { return YES; }

- (CALayer*)makeBackingLayer {
    return _metalLayer ? _metalLayer : [CAMetalLayer layer];
}

- (void)updateLayer {
    [self syncMetalDrawableSize];
    [self renderFrame];
}

- (void)syncMetalDrawableSize {
    if (!_metalLayer) return;
    CGFloat scale = self.window ? self.window.backingScaleFactor
                                : (NSScreen.mainScreen ? NSScreen.mainScreen.backingScaleFactor : 2.0);
    _metalLayer.contentsScale = scale;
    _metalLayer.frame = self.bounds;
    _metalLayer.drawableSize = CGSizeMake(std::max<CGFloat>(1.0, self.bounds.size.width * scale),
                                          std::max<CGFloat>(1.0, self.bounds.size.height * scale));
}

- (void)viewDidMoveToWindow {
    [super viewDidMoveToWindow];
    if (self.window) {
        [self syncMetalDrawableSize];
        [self renderFrame];
        __weak KuSeuVocalStudioView* weakSelf = self;
        dispatch_async(dispatch_get_main_queue(), ^{
            KuSeuVocalStudioView* s = weakSelf;
            if (s) {
                [s syncMetalDrawableSize];
                [s renderFrame];
            }
        });
    }
}

- (void)layout {
    [super layout];
    [self syncMetalDrawableSize];
    [self renderFrame];
}

- (void)setFrameSize:(NSSize)newSize {
    [super setFrameSize:newSize];
    [self syncMetalDrawableSize];
    [self renderFrame];
}

- (void)syncMacroToVst:(int)idx value:(float)v {
    _macros[idx] = std::clamp(v, 0.0f, 1.0f);
    if (!_controller) return;
    Steinberg::Vst::ParamID pid = kuseu::vst3::kParamTension;
    if (idx == 0) pid = kuseu::vst3::kParamTension;
    if (idx == 1) pid = kuseu::vst3::kParamBreathiness;
    if (idx == 2) pid = kuseu::vst3::kParamExpression;
    if (idx == 3) pid = kuseu::vst3::kParamPitchShift;
    _controller->setParamNormalized(pid, _macros[idx]);
    _controller->performEdit(pid, _macros[idx]);
}

// Layout geometry constants
- (void)layoutMetrics:(float&)headerH subBarH:(float&)subBarH laneH:(float&)laneH footerH:(float&)footerH keyW:(float&)keyW {
    headerH = 46.0f;
    subBarH = 34.0f;
    laneH = 128.0f;
    footerH = 26.0f;
    keyW = 58.0f;
}

- (float)macroSliderWidthForW:(float)W {
    return std::max(36.0f, std::min(106.0f, (W - 246.0f - 246.0f) / 4.0f - 8.0f));
}

- (int64_t)snapTicks:(double)rawTicks bypass:(bool)bypass {
    if (bypass || _snapGrid == 3) {
        return std::max<int64_t>(0, static_cast<int64_t>(std::llround(rawTicks)));
    }
    const int64_t step = (_snapGrid == 0) ? 480 : (_snapGrid == 1 ? 240 : 120);
    const double snapped = std::round(rawTicks / static_cast<double>(step)) * static_cast<double>(step);
    return std::max<int64_t>(0, static_cast<int64_t>(std::llround(snapped)));
}

- (NSRect)expandedPhonemeStripRectForNote:(int)noteIdx W:(float)W H:(float)H {
    if (noteIdx < 0 || static_cast<size_t>(noteIdx) >= _notes.size()) return NSZeroRect;
    const auto& vn = _notes[static_cast<size_t>(noteIdx)];
    if (vn.phonemes.empty()) return NSZeroRect;
    float headerH, subBarH, laneH, footerH, keyW;
    [self layoutMetrics:headerH subBarH:subBarH laneH:laneH footerH:footerH keyW:keyW];
    const float gridTop = headerH + subBarH + 20.0f;
    const float laneTop = H - footerH - laneH;
    const float gridH = laneTop - gridTop;
    const float rowH = gridH / static_cast<float>(_maxMidi - _minMidi + 1);
    if (vn.raw.midi_note < _minMidi || vn.raw.midi_note > _maxMidi) return NSZeroRect;

    float bStart = static_cast<float>(vn.raw.position_ticks) / 480.0f;
    float bDur = static_cast<float>(vn.raw.duration_ticks) / 480.0f;
    float x = keyW + (bStart - _scrollX) * _pxPerBeat;
    float w = std::max(8.0f, bDur * _pxPerBeat - 2.0f);
    if (x + w < keyW || x > W) return NSZeroRect;

    float y = gridTop + static_cast<float>(_maxMidi - vn.raw.midi_note) * rowH + 1.5f;
    float h = std::max(6.0f, rowH - 3.0f);
    float stripX = std::max(keyW + 2.0f, x);
    float stripW = std::max(56.0f, (x + w) - stripX);
    if (stripX + stripW > W - 4.0f) stripW = std::max(24.0f, W - 4.0f - stripX);
    float stripH = 18.0f;
    float stripY = y + h + 2.0f;
    if (stripY + stripH > laneTop - 2.0f) {
        stripY = std::max(gridTop + 2.0f, y - stripH - 2.0f);
    }
    return NSMakeRect(stripX, stripY, stripW, stripH);
}

- (void)beginInlineEdit:(int)noteIdx rect:(NSRect)r phonemeMode:(bool)phMode {
    [self commitInlineLyricEdit];
    if (noteIdx < 0 || static_cast<size_t>(noteIdx) >= _notes.size()) return;
    _editingNoteIdx = noteIdx;
    _editingPhonemes = phMode;
    _lyricField = [[NSTextField alloc] initWithFrame:r];
    if (phMode) {
        std::string joined;
        for (size_t i = 0; i < _notes[noteIdx].phonemes.size(); ++i) {
            if (i > 0) joined += " ";
            joined += _notes[noteIdx].phonemes[i];
        }
        _lyricField.stringValue = [NSString stringWithUTF8String:joined.c_str()];
    } else {
        _lyricField.stringValue = [NSString stringWithUTF8String:_notes[noteIdx].raw.lyric.c_str()];
    }
    _lyricField.font = [NSFont boldSystemFontOfSize:11];
    _lyricField.backgroundColor = [NSColor colorWithRed:0.08 green:0.14 blue:0.22 alpha:1.0];
    _lyricField.textColor = phMode ? [NSColor colorWithRed:1.0 green:0.84 blue:0.38 alpha:1.0] : [NSColor whiteColor];
    _lyricField.bordered = YES;
    _lyricField.delegate = self;
    [self addSubview:_lyricField];
    [self.window makeFirstResponder:_lyricField];
}

- (void)markDirty {
    _dirty = true;
    // Notify DAW host (Ableton Live, Logic, Reaper) via VST3 IComponentHandler2::setDirty(true)
    if (_controller) {
        if (auto* handler = _controller->getComponentHandler()) {
            Steinberg::FUnknownPtr<Steinberg::Vst::IComponentHandler2> h2(handler);
            if (h2) h2->setDirty(true);
        }
    }
}

- (NSString*)autoFilenameWithExt:(NSString*)ext {
    std::string clean;
    for (unsigned char c : _projectName) {
        if (std::isalnum(c)) clean.push_back(static_cast<char>(c));
        else if ((c == ' ' || c == '-' || c == '_') && !clean.empty() && clean.back() != '_') clean.push_back('_');
        if (clean.size() >= 28) break;
    }
    while (!clean.empty() && clean.back() == '_') clean.pop_back();
    if (clean.empty()) clean = "ku_seu_vocal";
    const char* suffix = (KUSEU_IS_DEV) ? "_dev" : "";
    return [NSString stringWithFormat:@"%s_Chiaki_%.0fbpm%s.%@",
            clean.c_str(), _bpm, suffix, ext];
}

- (void)saveUstxWithDialog:(BOOL)forceDialog {
    if (!forceDialog && !_currentUstxPath.empty() && _session) {
        _session->handle_http_request("POST", "/v1/ustx/save",
            "{\"path\":\"" + _currentUstxPath + "\"}");
        _dirty = false;
        _statusBanner = "Saved -> " + std::filesystem::path(_currentUstxPath).filename().string();
        [self renderFrame];
        return;
    }
    NSSavePanel* panel = [NSSavePanel savePanel];
    panel.title = forceDialog ? @"Save ku-seu Vocal Project As" : @"Save ku-seu Vocal Project";
    panel.nameFieldStringValue = [self autoFilenameWithExt:@"ustx"];
    panel.canCreateDirectories = YES;
    __weak KuSeuVocalStudioView* weakSelf = self;
    [panel beginWithCompletionHandler:^(NSModalResponse result) {
        KuSeuVocalStudioView* s = weakSelf;
        if (!s || result != NSModalResponseOK || !panel.URL) return;
        std::string outPath = [panel.URL.path UTF8String];
        if (s->_session) {
            s->_session->handle_http_request("POST", "/v1/ustx/save",
                "{\"path\":\"" + outPath + "\"}");
        }
        s->_currentUstxPath = outPath;
        s->_dirty = false;
        s->_statusBanner = "Saved -> " + std::filesystem::path(outPath).filename().string();
        [s renderFrame];
    }];
}

- (void)pushUndoSnapshot {
    StudioSnapshot snap;
    snap.notes = _notes;
    for (int l = 0; l < kNumExprLanes; ++l) snap.exprCurves[l] = _exprCurves[l];
    _undoStack.push_back(std::move(snap));
    if (_undoStack.size() > 64) _undoStack.erase(_undoStack.begin());
    _redoStack.clear();
    [self markDirty];
}

- (void)performUndo {
    if (_undoStack.empty()) return;
    StudioSnapshot cur;
    cur.notes = _notes;
    for (int l = 0; l < kNumExprLanes; ++l) cur.exprCurves[l] = _exprCurves[l];
    _redoStack.push_back(std::move(cur));
    StudioSnapshot prev = std::move(_undoStack.back());
    _undoStack.pop_back();
    _notes = std::move(prev.notes);
    for (int l = 0; l < kNumExprLanes; ++l) _exprCurves[l] = std::move(prev.exprCurves[l]);
    _statusBanner = "Undo applied";
    [self scheduleAutoRenderAroundNote:std::max(0, _selectedNote)];
    [self renderFrame];
}

- (void)performRedo {
    if (_redoStack.empty()) return;
    StudioSnapshot cur;
    cur.notes = _notes;
    for (int l = 0; l < kNumExprLanes; ++l) cur.exprCurves[l] = _exprCurves[l];
    _undoStack.push_back(std::move(cur));
    StudioSnapshot next = std::move(_redoStack.back());
    _redoStack.pop_back();
    _notes = std::move(next.notes);
    for (int l = 0; l < kNumExprLanes; ++l) _exprCurves[l] = std::move(next.exprCurves[l]);
    _statusBanner = "Redo applied";
    [self scheduleAutoRenderAroundNote:std::max(0, _selectedNote)];
    [self renderFrame];
}

// Debounced 300ms local phrase auto-render on Apple M6 ANE (LQ 6-step Rectified Flow ~7.8ms!)
- (void)scheduleAutoRenderAroundNote:(int)noteIdx {
    if (!_session) return;
    const uint64_t gen = ++_autoRenderGen;
    const int startNote = std::max(0, noteIdx - 3);
    const int count = 12;
    __weak KuSeuVocalStudioView* weakSelf = self;
    dispatch_after(dispatch_time(DISPATCH_TIME_NOW, static_cast<int64_t>(0.30 * NSEC_PER_SEC)),
                   dispatch_get_main_queue(), ^{
        KuSeuVocalStudioView* s = weakSelf;
        if (!s || s->_autoRenderGen != gen) return;
        s->_autoRendering = true;
        [s renderFrame];
        auto sess = s->_session;
        dispatch_async(dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^{
            if (sess) {
                sess->handle_http_request(
                    "POST", "/v1/render",
                    "{\"start_note\":" + std::to_string(startNote) +
                    ",\"count\":" + std::to_string(count) + ",\"quality\":\"lq\",\"solver\":\"euler\"}");
            }
            dispatch_async(dispatch_get_main_queue(), ^{
                KuSeuVocalStudioView* s2 = weakSelf;
                if (!s2) return;
                if (s2->_autoRenderGen == gen) {
                    s2->_autoRendering = false;
                    [s2 renderFrame];
                }
            });
        });
    });
}

- (void)showVoiceHubMenuAtPoint:(NSPoint)pt {
    NSMenu* menu = [[NSMenu alloc] initWithTitle:@"ku-seu Voice & Project Hub"];
    NSMenuItem* hdr = [[NSMenuItem alloc] initWithTitle:@"ku-seu Vocal Studio Hub" action:nil keyEquivalent:@""];
    hdr.enabled = NO;
    [menu addItem:hdr];
    [menu addItem:[NSMenuItem separatorItem]];

    // P2: Dry Vocal Import (SRF-SVB) & 5s Reference Timbre Cloning (SPSinger)
    NSMenuItem* imp = [[NSMenuItem alloc] initWithTitle:@"Import Dry Vocal WAV (F0 + Notes · SRF-SVB)..."
                                                 action:@selector(onImportDryVocal:) keyEquivalent:@""];
    imp.target = self;
    [menu addItem:imp];

    NSMenuItem* cln = [[NSMenuItem alloc] initWithTitle:@"Clone 5s Reference Voice (Zero-Shot · SPSinger)..."
                                                 action:@selector(onCloneReferenceVoice:) keyEquivalent:@""];
    cln.target = self;
    [menu addItem:cln];

    // P1: Built-in ANE HiFiSampler for classic UTAU .oto voicebanks
    NSMenuItem* oto = [[NSMenuItem alloc] initWithTitle:@"Load Classic UTAU .oto Voicebank (ANE HiFiSampler)..."
                                                 action:@selector(onLoadOtoVoicebank:) keyEquivalent:@""];
    oto.target = self;
    [menu addItem:oto];

    [menu addItem:[NSMenuItem separatorItem]];

    // Experimental Multi-Voice ANE Choir submenu (SynthV 2 Choir paradigm)
    NSMenuItem* choirSub = [[NSMenuItem alloc] initWithTitle:@"Choir Ensemble (ANE 4-8 Voices)" action:nil keyEquivalent:@""];
    NSMenu* cMenu = [[NSMenu alloc] initWithTitle:@"Choir"];
    NSArray<NSArray<NSString*>*>* choirOpts = @[
        @[@"Solo Voice (Off)", @""],
        @[@"Unison 4-Voice Stack", @"unison_4"],
        @[@"SATB 4-Voice Choir", @"satb_4"],
        @[@"Broadway 6-Voice Ensemble", @"broadway_6"],
        @[@"Cinematic 8-Voice Choir", @"cinematic_8"],
    ];
    for (NSArray<NSString*>* pair in choirOpts) {
        NSMenuItem* it = [[NSMenuItem alloc] initWithTitle:pair[0] action:@selector(onSelectChoirPreset:) keyEquivalent:@""];
        it.target = self;
        it.representedObject = pair[1];
        if (_choirPreset == std::string([pair[1] UTF8String])) it.state = NSControlStateValueOn;
        [cMenu addItem:it];
    }
    [menu setSubmenu:cMenu forItem:choirSub];
    [menu addItem:choirSub];

    // Broadcast Loudness Standard submenu (ITU-R BS.1770-4 / EBU R128 / ATSC A/85 / GY/T 262)
    NSMenuItem* loudSub = [[NSMenuItem alloc] initWithTitle:@"Broadcast Loudness Standard" action:nil keyEquivalent:@""];
    NSMenu* lMenu = [[NSMenu alloc] initWithTitle:@"Loudness"];
    NSArray<NSArray<NSString*>*>* loudOpts = @[
        @[@"DAW Vocal Stem (-16 LUFS / -1 dBTP)", @"vocal_stem"],
        @[@"EBU R128 Broadcast (-23 LUFS / -1 dBTP)", @"ebu_r128"],
        @[@"ATSC A/85 Broadcast (-24 LKFS / -2 dBTP)", @"atsc_a85"],
        @[@"China GY/T 262-2012 (-24 LKFS / -2 dBTP)", @"gyt_262"],
        @[@"Streaming Master (-14 LUFS / -1 dBTP)", @"streaming"],
        @[@"Bypass Loudness Normalization (Off)", @"off"],
    ];
    for (NSArray<NSString*>* pair in loudOpts) {
        NSMenuItem* it = [[NSMenuItem alloc] initWithTitle:pair[0] action:@selector(onSelectLoudnessStd:) keyEquivalent:@""];
        it.target = self;
        it.representedObject = pair[1];
        if (_loudnessStd == std::string([pair[1] UTF8String])) it.state = NSControlStateValueOn;
        [lMenu addItem:it];
    }
    [menu setSubmenu:lMenu forItem:loudSub];
    [menu addItem:loudSub];

    [menu addItem:[NSMenuItem separatorItem]];

    NSMenuItem* sav = [[NSMenuItem alloc] initWithTitle:@"Save Vocal Project (.ustx)..."
                                                 action:@selector(onSaveProjectMenu:) keyEquivalent:@""];
    sav.target = self;
    [menu addItem:sav];

    NSMenuItem* mid = [[NSMenuItem alloc] initWithTitle:@"Export Standard MIDI (.mid + Lyrics)..."
                                                 action:@selector(onExportMidiMenu:) keyEquivalent:@""];
    mid.target = self;
    [menu addItem:mid];

    [menu popUpMenuPositioningItem:nil atLocation:pt inView:self];
}

- (void)onImportDryVocal:(id)sender {
    (void)sender;
    NSOpenPanel* p = [NSOpenPanel openPanel];
    p.title = @"Import Dry Vocal WAV (SRF-SVB F0 & Note Transcription)";
    p.canChooseFiles = YES;
    p.canChooseDirectories = NO;
    __weak KuSeuVocalStudioView* weakSelf = self;
    [p beginWithCompletionHandler:^(NSModalResponse r) {
        KuSeuVocalStudioView* s = weakSelf;
        if (!s || r != NSModalResponseOK || !p.URL || !s->_session) return;
        std::string wp = [p.URL.path UTF8String];
        auto resp = s->_session->handle_http_request("POST", "/v1/vocal/import", "{\"path\":\"" + wp + "\"}");
        s->_statusBanner = (resp.find("\"ok\":true") != std::string::npos)
            ? "Imported dry vocal -> transcribed notes (Auto-Rendering ANE...)"
            : "Dry vocal import failed — ensure 16-bit PCM WAV";
        [s markDirty];
        [s scheduleAutoRenderAroundNote:0];
        [s renderFrame];
    }];
}

- (void)onCloneReferenceVoice:(id)sender {
    (void)sender;
    NSOpenPanel* p = [NSOpenPanel openPanel];
    p.title = @"Select 5s Reference Dry Vocal WAV (SPSinger Timbre Clone)";
    p.canChooseFiles = YES;
    p.canChooseDirectories = NO;
    __weak KuSeuVocalStudioView* weakSelf = self;
    [p beginWithCompletionHandler:^(NSModalResponse r) {
        KuSeuVocalStudioView* s = weakSelf;
        if (!s || r != NSModalResponseOK || !p.URL || !s->_session) return;
        std::string wp = [p.URL.path UTF8String];
        auto resp = s->_session->handle_http_request("POST", "/v1/vocal/clone", "{\"path\":\"" + wp + "\",\"name\":\"cloned\"}");
        if (resp.find("\"ok\":true") != std::string::npos) {
            s->_activeVoiceColor = "Cloned (5s Ref)";
            s->_statusBanner = "5s Timbre Cloned -> Voice Color [cloned] active!";
            [s scheduleAutoRenderAroundNote:std::max(0, s->_selectedNote)];
        } else {
            s->_statusBanner = "Timbre clone failed — ensure 16-bit PCM WAV";
        }
        [s renderFrame];
    }];
}

- (void)onLoadOtoVoicebank:(id)sender {
    (void)sender;
    NSOpenPanel* p = [NSOpenPanel openPanel];
    p.title = @"Select Classic UTAU Voicebank Folder (containing oto.ini)";
    p.canChooseFiles = YES;
    p.canChooseDirectories = YES;
    __weak KuSeuVocalStudioView* weakSelf = self;
    [p beginWithCompletionHandler:^(NSModalResponse r) {
        KuSeuVocalStudioView* s = weakSelf;
        if (!s || r != NSModalResponseOK || !p.URL || !s->_session) return;
        std::string dp = [p.URL.path UTF8String];
        auto resp = s->_session->handle_http_request("POST", "/v1/hifisampler/load", "{\"path\":\"" + dp + "\"}");
        if (resp.find("\"ok\":true") != std::string::npos) {
            s->_activeVoiceColor = "UTAU HiFiSampler (.oto)";
            s->_statusBanner = "Classic UTAU oto.ini loaded into In-Process ANE HiFiSampler!";
        } else {
            s->_statusBanner = "Failed to load oto.ini voicebank";
        }
        [s renderFrame];
    }];
}

- (void)onSaveProjectMenu:(id)sender {
    (void)sender;
    [self saveUstxWithDialog:YES];
}

- (void)onSelectChoirPreset:(NSMenuItem*)sender {
    NSString* pre = sender.representedObject;
    if (!pre) return;
    _choirPreset = [pre UTF8String];
    if (_choirPreset.empty()) {
        _statusBanner = "Switched to Solo Voice";
        [self scheduleAutoRenderAroundNote:std::max(0, _selectedNote)];
    } else if (_session) {
        _autoRendering = true;
        _statusBanner = "Rendering ANE Choir [" + _choirPreset + "]...";
        [self renderFrame];
        auto sess = _session;
        std::string pcopy = _choirPreset;
        __weak KuSeuVocalStudioView* weakSelf = self;
        dispatch_async(dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^{
            sess->handle_http_request("POST", "/v1/choir/render",
                "{\"preset\":\"" + pcopy + "\",\"start_note\":0,\"count\":12}");
            dispatch_async(dispatch_get_main_queue(), ^{
                KuSeuVocalStudioView* s = weakSelf;
                if (s) { s->_autoRendering = false; [s renderFrame]; }
            });
        });
    }
    [self renderFrame];
}

- (void)onSelectLoudnessStd:(NSMenuItem*)sender {
    NSString* stdStr = sender.representedObject;
    if (!stdStr) return;
    _loudnessStd = [stdStr UTF8String];
    if (_loudnessStd == "ebu_r128") _lastLufs = -23.0f;
    else if (_loudnessStd == "atsc_a85" || _loudnessStd == "gyt_262") _lastLufs = -24.0f;
    else if (_loudnessStd == "streaming") _lastLufs = -14.0f;
    else _lastLufs = -16.0f;
    _statusBanner = "Loudness standard -> " + _loudnessStd;
    [self scheduleAutoRenderAroundNote:std::max(0, _selectedNote)];
    [self renderFrame];
}

- (void)onSelectDeliveryMode:(NSMenuItem*)sender {
    if (_popoverNoteIdx < 0 || static_cast<size_t>(_popoverNoteIdx) >= _notes.size()) return;
    NSString* del = sender.representedObject;
    if (!del) return;
    [self pushUndoSnapshot];
    std::string d = [del UTF8String];
    auto& vn = _notes[static_cast<size_t>(_popoverNoteIdx)];
    if (d == "rap") vn.raw.delivery = kuseu::diffsinger::VocalDelivery::Rap;
    else if (d == "spoken") vn.raw.delivery = kuseu::diffsinger::VocalDelivery::Spoken;
    else vn.raw.delivery = kuseu::diffsinger::VocalDelivery::Sing;
    if (_session) {
        _session->handle_http_request("POST", "/v1/notes/delivery",
            "{\"id\":" + std::to_string(_popoverNoteIdx) + ",\"delivery\":\"" + d + "\"}");
    }
    _statusBanner = "Note delivery -> " + d + " (Auto-Rendering ANE...)";
    [self scheduleAutoRenderAroundNote:_popoverNoteIdx];
    [self renderFrame];
}

- (void)onExportMidiMenu:(id)sender {
    (void)sender;
    NSSavePanel* p = [NSSavePanel savePanel];
    p.title = @"Export Standard MIDI (.mid + Lyrics)";
    p.nameFieldStringValue = [self autoFilenameWithExt:@"mid"];
    __weak KuSeuVocalStudioView* weakSelf = self;
    [p beginWithCompletionHandler:^(NSModalResponse r) {
        KuSeuVocalStudioView* s = weakSelf;
        if (!s || r != NSModalResponseOK || !p.URL || !s->_session) return;
        std::string mp = [p.URL.path UTF8String];
        s->_session->handle_http_request("POST", "/v1/midi/export", "{\"path\":\"" + mp + "\"}");
        s->_statusBanner = "Exported MIDI -> " + std::filesystem::path(mp).filename().string();
        [s renderFrame];
    }];
}

- (void)applyPresetIndex:(int)presetIdx {
    if (_selectedNote < 0 || static_cast<size_t>(_selectedNote) >= _notes.size()) return;
    static const char* kPresets[5] = {"belting", "legato", "breathy", "growl", "falsetto"};
    if (presetIdx < 0 || presetIdx >= 5) return;
    [self pushUndoSnapshot];
    _activePresetIdx = presetIdx;
    auto& vn = _notes[static_cast<size_t>(_selectedNote)];
    kuseu::diffsinger::DictionaryPhonemizer::apply_articulation_preset(vn.raw, kPresets[presetIdx]);
    vn.vibrato_depth = vn.raw.vibrato_depth;
    if (_session) {
        _session->handle_http_request(
            "POST", "/v1/phonemes/preset",
            "{\"id\":" + std::to_string(_selectedNote) + ",\"preset\":\"" + kPresets[presetIdx] + "\"}");
    }
    _statusBanner = std::string("Applied preset: ") + kPresets[presetIdx] + " (Auto-Rendering ANE...)";
    [self scheduleAutoRenderAroundNote:_selectedNote];
    [self renderFrame];
}

// Zero-friction visual phoneme popover menu (click phoneme chip or right-click note)
- (void)showPhonemePopoverForNote:(int)noteIdx phonemeIdx:(int)phIdx atPoint:(NSPoint)pt {
    if (noteIdx < 0 || static_cast<size_t>(noteIdx) >= _notes.size()) return;
    _popoverNoteIdx = noteIdx;
    const auto& phs = _notes[static_cast<size_t>(noteIdx)].phonemes;
    _popoverPhonemeIdx = (phIdx >= 0 && static_cast<size_t>(phIdx) < phs.size()) ? phIdx : 0;

    NSMenu* menu = [[NSMenu alloc] initWithTitle:@"Phoneme Picker"];
    NSString* curSym = (!phs.empty())
        ? [NSString stringWithUTF8String:phs[static_cast<size_t>(_popoverPhonemeIdx)].c_str()]
        : @"(none)";
    NSMenuItem* hdr = [[NSMenuItem alloc] initWithTitle:[NSString stringWithFormat:@"Replace [%@] (Slot #%d)", curSym, _popoverPhonemeIdx + 1]
                                                 action:nil keyEquivalent:@""];
    hdr.enabled = NO;
    [menu addItem:hdr];
    [menu addItem:[NSMenuItem separatorItem]];

    // Show clean vowel & consonant candidate chips (without needing to type "en/")
    NSArray<NSString*>* vowels = @[@"aa", @"ae", @"ah", @"ao", @"aw", @"ay", @"eh", @"er", @"ey", @"ih", @"iy", @"ow", @"uh", @"uw"];
    NSArray<NSString*>* consonants = @[@"s", @"z", @"sh", @"th", @"f", @"v", @"p", @"b", @"t", @"d", @"k", @"g", @"m", @"n", @"ng", @"l", @"r", @"hh"];

    NSMenuItem* vSub = [[NSMenuItem alloc] initWithTitle:@"Vowels (元音)" action:nil keyEquivalent:@""];
    NSMenu* vMenu = [[NSMenu alloc] initWithTitle:@"Vowels"];
    for (NSString* v in vowels) {
        NSMenuItem* it = [[NSMenuItem alloc] initWithTitle:v action:@selector(onPhonemeMenuItemPicked:) keyEquivalent:@""];
        it.target = self;
        it.representedObject = [NSString stringWithFormat:@"en/%@", v];
        [vMenu addItem:it];
    }
    [menu setSubmenu:vMenu forItem:vSub];
    [menu addItem:vSub];

    NSMenuItem* cSub = [[NSMenuItem alloc] initWithTitle:@"Consonants (辅音)" action:nil keyEquivalent:@""];
    NSMenu* cMenu = [[NSMenu alloc] initWithTitle:@"Consonants"];
    for (NSString* c in consonants) {
        NSMenuItem* it = [[NSMenuItem alloc] initWithTitle:c action:@selector(onPhonemeMenuItemPicked:) keyEquivalent:@""];
        it.target = self;
        it.representedObject = [NSString stringWithFormat:@"en/%@", c];
        [cMenu addItem:it];
    }
    [menu setSubmenu:cMenu forItem:cSub];
    [menu addItem:cSub];

    [menu addItem:[NSMenuItem separatorItem]];

    // Delivery Mode submenu: Sing / Rap / Spoken (F5-TTS / Kokoro hybrid prosody)
    NSMenuItem* delSub = [[NSMenuItem alloc] initWithTitle:@"Delivery Mode (Sing / Rap / Spoken)" action:nil keyEquivalent:@""];
    NSMenu* dMenu = [[NSMenu alloc] initWithTitle:@"Delivery"];
    for (NSArray<NSString*>* pair in @[@[@"Sing (Pitched Melody)", @"sing"], @[@"Rap (Rhythmic Cadence)", @"rap"], @[@"Spoken (Musical Theater Line)", @"spoken"]]) {
        NSMenuItem* it = [[NSMenuItem alloc] initWithTitle:pair[0] action:@selector(onSelectDeliveryMode:) keyEquivalent:@""];
        it.target = self;
        it.representedObject = pair[1];
        [dMenu addItem:it];
    }
    [menu setSubmenu:dMenu forItem:delSub];
    [menu addItem:delSub];

    NSMenuItem* rawItem = [[NSMenuItem alloc] initWithTitle:@"Edit Raw Phonemes..." action:@selector(onEditRawPhonemesPicked:) keyEquivalent:@""];
    rawItem.target = self;
    [menu addItem:rawItem];

    [menu popUpMenuPositioningItem:nil atLocation:pt inView:self];
}

- (void)onPhonemeMenuItemPicked:(NSMenuItem*)sender {
    if (_popoverNoteIdx < 0 || static_cast<size_t>(_popoverNoteIdx) >= _notes.size()) return;
    NSString* symObj = sender.representedObject;
    if (!symObj) return;
    [self pushUndoSnapshot];
    auto& vn = _notes[static_cast<size_t>(_popoverNoteIdx)];
    if (vn.phonemes.empty()) {
        vn.phonemes.push_back([symObj UTF8String]);
        vn.phoneme_ratios.push_back(1.0f);
    } else if (_popoverPhonemeIdx >= 0 && static_cast<size_t>(_popoverPhonemeIdx) < vn.phonemes.size()) {
        vn.phonemes[static_cast<size_t>(_popoverPhonemeIdx)] = [symObj UTF8String];
    }
    vn.raw.has_phoneme_override = true;
    std::string joined;
    for (size_t i = 0; i < vn.phonemes.size(); ++i) {
        if (i > 0) joined += " ";
        joined += vn.phonemes[i];
    }
    if (_session) {
        _session->handle_http_request(
            "POST", "/v1/phonemes/set",
            "{\"id\":" + std::to_string(_popoverNoteIdx) + ",\"phonemes\":\"" + joined + "\"}");
    }
    _statusBanner = "Phoneme updated -> [" + joined + "] (Auto-Rendering ANE...)";
    [self scheduleAutoRenderAroundNote:_popoverNoteIdx];
    [self renderFrame];
}

- (void)onEditRawPhonemesPicked:(id)sender {
    (void)sender;
    if (_popoverNoteIdx < 0) return;
    const float W = static_cast<float>(self.bounds.size.width);
    const float H = static_cast<float>(self.bounds.size.height);
    float headerH, subBarH, laneH, footerH, keyW;
    [self layoutMetrics:headerH subBarH:subBarH laneH:laneH footerH:footerH keyW:keyW];
    const float laneTop = H - footerH - laneH;
    [self beginInlineEdit:_popoverNoteIdx rect:NSMakeRect(W - 320.0f, laneTop - 26.0f, 200.0f, 22.0f) phonemeMode:true];
    [self renderFrame];
}

- (void)keyDown:(NSEvent*)event {
    if (_lyricField) {
        [super keyDown:event];
        return;
    }
    const bool cmd = (event.modifierFlags & NSEventModifierFlagCommand) != 0;
    const bool shift = (event.modifierFlags & NSEventModifierFlagShift) != 0;
    NSString* chars = [event.charactersIgnoringModifiers lowercaseString];
    if (cmd && [chars isEqualToString:@"s"]) {
        [self saveUstxWithDialog:shift];
        return;
    }
    if (cmd && [chars isEqualToString:@"z"]) {
        if (shift) [self performRedo];
        else [self performUndo];
        return;
    }
    if ([chars isEqualToString:@"="] || [chars isEqualToString:@"+"]) {
        _pxPerBeat = std::clamp(_pxPerBeat * 1.18f, 28.0f, 140.0f);
        [self renderFrame];
        return;
    }
    if ([chars isEqualToString:@"-"]) {
        _pxPerBeat = std::clamp(_pxPerBeat / 1.18f, 28.0f, 140.0f);
        [self renderFrame];
        return;
    }
    // Backspace (51) or Forward Delete (117) deletes the currently selected note
    if ((event.keyCode == 51 || event.keyCode == 117) && _viewMode == 0 &&
        _selectedNote >= 0 && static_cast<size_t>(_selectedNote) < _notes.size()) {
        [self pushUndoSnapshot];
        const int delIdx = _selectedNote;
        _notes.erase(_notes.begin() + delIdx);
        if (_notes.empty()) {
            _selectedNote = -1;
        } else {
            _selectedNote = std::min(delIdx, static_cast<int>(_notes.size()) - 1);
        }
        if (_session) {
            _session->handle_http_request("POST", "/v1/notes/delete",
                "{\"id\":" + std::to_string(delIdx) + "}");
        }
        _statusBanner = "Note deleted (Auto-Rendering ANE...)";
        [self scheduleAutoRenderAroundNote:std::max(0, _selectedNote)];
        [self renderFrame];
        return;
    }
    [super keyDown:event];
}

- (void)rightMouseDown:(NSEvent*)event {
    NSPoint pt = [self convertPoint:event.locationInWindow fromView:nil];
    const float H = static_cast<float>(self.bounds.size.height);
    float headerH, subBarH, laneH, footerH, keyW;
    [self layoutMetrics:headerH subBarH:subBarH laneH:laneH footerH:footerH keyW:keyW];
    const float rulerH = 20.0f;
    const float gridTop = headerH + subBarH + rulerH;
    const float laneTop = H - footerH - laneH;
    const float gridH = laneTop - gridTop;
    const int nKeys = _maxMidi - _minMidi + 1;
    const float rowH = gridH / static_cast<float>(nKeys);

    for (int i = 0; i < static_cast<int>(_notes.size()); ++i) {
        const auto& n = _notes[static_cast<size_t>(i)];
        float bx = keyW + (static_cast<float>(n.raw.position_ticks) / 480.0f - _scrollX) * _pxPerBeat;
        float bw = std::max(10.0f, (static_cast<float>(n.raw.duration_ticks) / 480.0f) * _pxPerBeat - 2.0f);
        float by = gridTop + static_cast<float>(_maxMidi - n.raw.midi_note) * rowH;
        if (pt.x >= bx && pt.x <= bx + bw && pt.y >= by && pt.y <= by + rowH + 14.0f) {
            _selectedNote = i;
            float relX = std::clamp((static_cast<float>(pt.x) - bx) / std::max(1.0f, bw), 0.0f, 0.999f);
            int phIdx = static_cast<int>(relX * static_cast<float>(std::max<size_t>(1, n.phonemes.size())));
            [self renderFrame];
            [self showPhonemePopoverForNote:i phonemeIdx:phIdx atPoint:pt];
            return;
        }
    }
    [super rightMouseDown:event];
}

- (void)commitInlineLyricEdit {
    if (_lyricField && _editingNoteIdx >= 0 && static_cast<size_t>(_editingNoteIdx) < _notes.size()) {
        std::string txt = [[_lyricField stringValue] UTF8String];
        [self pushUndoSnapshot];
        if (_editingPhonemes) {
            auto vr = _phonemizer.parse_and_validate_phonemes(txt, "en");
            if (vr.valid && !vr.resolved.empty()) {
                _notes[_editingNoteIdx].phonemes.clear();
                for (const auto& s : vr.resolved) _notes[_editingNoteIdx].phonemes.push_back(s.symbol);
                _notes[_editingNoteIdx].raw.has_phoneme_override = true;
                _statusBanner = "Phonemes updated & validated OK (Auto-Rendering ANE...)";
                if (_session) {
                    _session->handle_http_request("POST", "/v1/phonemes/set",
                        "{\"id\":" + std::to_string(_editingNoteIdx) + ",\"phonemes\":\"" + txt + "\"}");
                }
                [self scheduleAutoRenderAroundNote:_editingNoteIdx];
            } else {
                _statusBanner = "Invalid phoneme symbol — check Chiaki phonemes.json";
            }
        } else {
            _notes[_editingNoteIdx].raw.lyric = txt;
            _notes[_editingNoteIdx].phonemes = _phonemizer.lookup_word(txt);
            if (_session) {
                _session->handle_http_request("POST", "/v1/notes/lyric",
                    "{\"id\":" + std::to_string(_editingNoteIdx) + ",\"lyric\":\"" + txt + "\"}");
            }
            [self scheduleAutoRenderAroundNote:_editingNoteIdx];
        }
    }
    if (_lyricField) {
        [_lyricField removeFromSuperview];
        _lyricField = nil;
    }
    _editingNoteIdx = -1;
    _editingPhonemes = false;
}

- (void)controlTextDidEndEditing:(NSNotification*)obj {
    if (!obj || obj.object != _lyricField) return;
    [self commitInlineLyricEdit];
    [self renderFrame];
}

- (BOOL)control:(NSControl*)control textView:(NSTextView*)textView doCommandBySelector:(SEL)commandSelector {
    (void)textView;
    if (control != _lyricField) return NO;
    if (commandSelector == @selector(insertTab:) || commandSelector == @selector(insertBacktab:)) {
        const int curIdx = _editingNoteIdx;
        const bool phMode = _editingPhonemes;
        const int dir = (commandSelector == @selector(insertTab:)) ? 1 : -1;
        const int nextIdx = curIdx + dir;
        [self commitInlineLyricEdit];
        if (nextIdx >= 0 && static_cast<size_t>(nextIdx) < _notes.size()) {
            _selectedNote = nextIdx;
            const float W = static_cast<float>(self.bounds.size.width);
            const float H = static_cast<float>(self.bounds.size.height);
            float headerH, subBarH, laneH, footerH, keyW;
            [self layoutMetrics:headerH subBarH:subBarH laneH:laneH footerH:footerH keyW:keyW];
            const float gridTop = headerH + subBarH + 20.0f;
            const float laneTop = H - footerH - laneH;
            const float rowH = (laneTop - gridTop) / static_cast<float>(_maxMidi - _minMidi + 1);
            const auto& n = _notes[static_cast<size_t>(nextIdx)];
            float bStart = static_cast<float>(n.raw.position_ticks) / 480.0f;
            float bDur = static_cast<float>(n.raw.duration_ticks) / 480.0f;
            float visBeats = std::max(4.0f, (W - keyW) / _pxPerBeat);
            if (bStart < _scrollX + 0.5f || bStart > _scrollX + visBeats - 2.0f) {
                _scrollX = std::max(0.0f, bStart - visBeats * 0.25f);
            }
            float bx = keyW + (bStart - _scrollX) * _pxPerBeat;
            float bw = std::max(10.0f, bDur * _pxPerBeat - 2.0f);
            float by = gridTop + static_cast<float>(_maxMidi - std::clamp(n.raw.midi_note, _minMidi, _maxMidi)) * rowH;
            [self beginInlineEdit:nextIdx
                             rect:NSMakeRect(std::clamp(bx, keyW, W - 104.0f), by, std::max(96.0f, bw), std::max(22.0f, rowH))
                      phonemeMode:phMode];
        }
        [self renderFrame];
        return YES;
    }
    if (commandSelector == @selector(cancelOperation:)) {
        if (_lyricField) {
            [_lyricField removeFromSuperview];
            _lyricField = nil;
        }
        _editingNoteIdx = -1;
        _editingPhonemes = false;
        [self renderFrame];
        return YES;
    }
    return NO;
}

- (void)paintExprLaneAt:(NSPoint)pt {
    float headerH, subBarH, laneH, footerH, keyW;
    [self layoutMetrics:headerH subBarH:subBarH laneH:laneH footerH:footerH keyW:keyW];
    const float H = static_cast<float>(self.bounds.size.height);
    const float laneTop = H - footerH - laneH + 26.0f;
    const float laneInnerH = laneH - 32.0f;
    float beat = _scrollX + (static_cast<float>(pt.x) - keyW) / _pxPerBeat;
    int idx = static_cast<int>(std::round(beat * kExprResolution));
    if (idx < 0 || idx >= kMaxBeats * kExprResolution) return;
    float val = 1.0f - (static_cast<float>(pt.y) - laneTop) / laneInnerH;
    val = std::clamp(val, 0.0f, 1.0f);
    auto& curve = _exprCurves[static_cast<int>(_activeLane)];
    for (int d = -1; d <= 1; ++d) {
        int j = idx + d;
        if (j >= 0 && j < static_cast<int>(curve.size())) {
            curve[static_cast<size_t>(j)] = (d == 0) ? val : (0.5f * curve[static_cast<size_t>(j)] + 0.5f * val);
        }
    }
}

- (void)setViewMode:(int)mode {
    if (mode == 2) {
        _viewMode = 1;
        _timbreSubMode = 0;
        _showVoiceDrawer = false;
        _showPalette = true;
    } else if (mode == 3) {
        _viewMode = 1;
        _timbreSubMode = 1; // MAP (40) Galaxy Overview
        _showVoiceDrawer = false;
        _showPalette = false;
    } else if (mode == 4) {
        _viewMode = 1;
        _timbreSubMode = 0; // STAGE + Collapsible Left Voice Drawer
        _showVoiceDrawer = true;
        _showPalette = false;
    } else {
        _viewMode = (mode != 0) ? 1 : 0;
        if (mode == 1) {
            _timbreSubMode = 0;
            _showVoiceDrawer = false;
            _showPalette = false;
        }
    }
    [self renderFrame];
}

- (bool)isPresetPinned:(int)idx {
    return std::find(_pinnedVoices.begin(), _pinnedVoices.end(), idx) != _pinnedVoices.end();
}

- (void)togglePinPreset:(int)idx {
    if (idx < 0 || static_cast<size_t>(idx) >= _timbreEngine.presets().size()) return;
    auto it = std::find(_pinnedVoices.begin(), _pinnedVoices.end(), idx);
    if (it != _pinnedVoices.end()) {
        if (_pinnedVoices.size() > 1) {
            _pinnedVoices.erase(it);
        } else {
            _statusBanner = "At least 1 voice must remain pinned on the Timbre Stage";
        }
    } else {
        if (_pinnedVoices.size() >= 8) {
            _pinnedVoices.erase(_pinnedVoices.begin());
        }
        _pinnedVoices.push_back(idx);
    }
    [self updateTimbreMorphFromCursor];
}

- (std::vector<int>)drawerFilteredPresets {
    std::vector<int> pinnedList, otherList;
    const auto& presets = _timbreEngine.presets();
    for (size_t i = 0; i < presets.size(); ++i) {
        if (_drawerClusterFilter < 0 || presets[i].cluster_id == _drawerClusterFilter) {
            if ([self isPresetPinned:static_cast<int>(i)]) pinnedList.push_back(static_cast<int>(i));
            else otherList.push_back(static_cast<int>(i));
        }
    }
    pinnedList.insert(pinnedList.end(), otherList.begin(), otherList.end());
    return pinnedList;
}

- (void)syncFormantToSession:(float)norm {
    _formantShiftNorm = std::clamp(norm, 0.0f, 1.0f);
    const float st = (_formantShiftNorm - 0.5f) * 24.0f;
    if (_session) {
        _session->handle_http_request("POST", "/v1/params",
            "{\"formant_shift\":" + std::to_string(st) + "}");
    }
    char buf[64];
    std::snprintf(buf, sizeof(buf), "Formant Shift -> %+.1f st (Auto-Rendering ANE...)", st);
    _statusBanner = buf;
}

- (void)timbreStageMetricsW:(float)W H:(float)H
                         cx:(float&)cx cy:(float&)cy sx:(float&)sx sy:(float&)sy
                faderPitchX:(float&)fpX faderFormantX:(float&)ffX {
    const float drawerW = _showVoiceDrawer ? 248.0f : 0.0f;
    fpX = drawerW + 32.0f;
    ffX = drawerW + 72.0f;
    const float leftClear = drawerW + 106.0f;
    const float rightClear = _showPalette ? 256.0f : 28.0f;
    const float availW = std::max(260.0f, W - leftClear - rightClear);
    const float availH = std::max(240.0f, H - 78.0f);
    cx = leftClear + availW * 0.50f;
    cy = 46.0f + availH * 0.50f;
    sx = availW * 0.40f;
    sy = availH * 0.39f;
}

- (void)updateTimbreMorphFromCursor {
    if (_timbreEngine.loaded()) {
        if (_pinnedVoices.empty()) {
            _pinnedVoices = _timbreEngine.default_pinned_indices(4);
        }
        float nx = std::clamp((_timbreCursorX - 0.50f) / 0.34f, -1.0f, 1.0f);
        float ny = std::clamp((_timbreCursorY - 0.50f) / 0.34f, -1.0f, 1.0f);
        _lastMorph = _timbreEngine.eval_morph_pinned(nx, ny, _pinnedVoices, 0.58f, _shadowSubtract ? 0.50f : 0.0f);
        [self syncMacroToVst:0 value:_lastMorph.out_tension];
        [self syncMacroToVst:1 value:_lastMorph.out_breath];
        _statusBanner = "Timbre Space (" + std::to_string(_pinnedVoices.size()) + " pinned): "
                      + std::to_string(_lastMorph.lit_count) + " lit / "
                      + std::to_string(_lastMorph.shadow_count) + " shadow · Belt "
                      + std::to_string(static_cast<int>(_lastMorph.out_tension * 100.0f)) + "% · Breath "
                      + std::to_string(static_cast<int>(_lastMorph.out_breath * 100.0f)) + "%";
        return;
    }
    static constexpr float kCx[5] = {0.31f, 0.54f, 0.45f, 0.65f, 0.76f};
    static constexpr float kCy[5] = {0.42f, 0.46f, 0.72f, 0.30f, 0.68f};
    float w[5], wsum = 0.0f;
    for (int i = 0; i < 5; ++i) {
        float dx = _timbreCursorX - kCx[i];
        float dy = _timbreCursorY - kCy[i];
        w[i] = std::exp(-(dx * dx + dy * dy) / (2.0f * 0.16f * 0.16f));
        wsum += w[i];
    }
    for (int i = 0; i < 5; ++i) w[i] /= std::max(1e-5f, wsum);

    float tensionNorm = std::clamp(0.35f + 0.55f * w[1] + 0.45f * w[3] - 0.30f * w[2], 0.0f, 1.0f);
    float breathNorm  = std::clamp(0.15f + 0.70f * w[2] - 0.15f * w[1], 0.0f, 1.0f);
    [self syncMacroToVst:0 value:tensionNorm];
    [self syncMacroToVst:1 value:breathNorm];
    _statusBanner = "Timbre Space RBF Morph active (Auto-Rendering ANE...)";
}

- (void)mouseDown:(NSEvent*)event {
    [self commitInlineLyricEdit];
    NSPoint pt = [self convertPoint:event.locationInWindow fromView:nil];
    const float W = static_cast<float>(self.bounds.size.width);
    const float H = static_cast<float>(self.bounds.size.height);
    float headerH, subBarH, laneH, footerH, keyW;
    [self layoutMetrics:headerH subBarH:subBarH laneH:laneH footerH:footerH keyW:keyW];

    // Global View Switcher pill in top header: [STUDIO | TIMBRE] (x = 460..576 when W >= 920)
    if (pt.y >= 10.0f && pt.y <= 36.0f && W >= 920.0f) {
        if (pt.x >= 460.0f && pt.x < 518.0f) { _viewMode = 0; [self renderFrame]; return; }
        if (pt.x >= 518.0f && pt.x <= 576.0f) { _viewMode = 1; [self renderFrame]; return; }
    }

    // Vocoflex-style 2D Timbre Space interactive hit-testing (Overview MAP + STAGE + Voice Drawer)
    if (_viewMode == 1) {
        // Header: Left Voice Drawer toggle pill [● VOICES N/40] (x = 122..234)
        if (pt.y >= 10.0f && pt.y <= 36.0f && pt.x >= 122.0f && pt.x <= 234.0f) {
            _showVoiceDrawer = !_showVoiceDrawer;
            [self renderFrame];
            return;
        }
        // Header: Sub-mode segmented switcher [MAP (40) | STAGE] (x = 244..382)
        if (pt.y >= 10.0f && pt.y <= 36.0f && pt.x >= 244.0f && pt.x <= 382.0f) {
            _timbreSubMode = (pt.x < 313.0f) ? 1 : 0;
            if (_timbreSubMode == 1) _showPalette = false;
            [self renderFrame];
            return;
        }
        // Header Voice Palette toggle pill (x = 590..678)
        if (pt.y >= 10.0f && pt.y <= 36.0f && pt.x >= 590.0f && pt.x <= 678.0f) {
            _showPalette = !_showPalette;
            if (_showPalette) _timbreSubMode = 0;
            [self renderFrame];
            return;
        }
        // Header Realtime toggle (top-right pill)
        if (pt.y >= 10.0f && pt.y <= 36.0f && pt.x >= W - 106.0f && pt.x <= W - 14.0f) {
            _realtimeMode = !_realtimeMode;
            [self renderFrame];
            return;
        }
        // Header Latency / Quality cycle (W - 228 .. W - 114)
        if (pt.y >= 10.0f && pt.y <= 36.0f && pt.x >= W - 228.0f && pt.x <= W - 114.0f) {
            _renderQuality = (_renderQuality + 1) % 4;
            [self renderFrame];
            return;
        }
        // Header Voice Hub menu (KU-SEU wordmark)
        if (pt.y < headerH && pt.x >= 12.0f && pt.x < 120.0f) {
            [self showVoiceHubMenuAtPoint:NSMakePoint(48.0f, headerH)];
            return;
        }

        // Collapsible Left Voice Library Drawer hit-testing (x = 0..248, y = 46..H-32)
        if (_showVoiceDrawer && pt.x >= 0.0f && pt.x <= 248.0f && pt.y >= 46.0f && pt.y <= H - 32.0f) {
            // Top action row (y = 54..80): [+ IMPORT WAV] (10..116), [+ PALETTE] (122..210), [<] (216..238)
            if (pt.y >= 54.0f && pt.y <= 80.0f) {
                if (pt.x >= 10.0f && pt.x <= 116.0f) {
                    [self onCloneReferenceVoice:nil];
                    return;
                }
                if (pt.x >= 122.0f && pt.x <= 210.0f) {
                    _showPalette = !_showPalette;
                    if (_showPalette) _timbreSubMode = 0;
                    [self renderFrame];
                    return;
                }
                if (pt.x >= 216.0f && pt.x <= 240.0f) {
                    _showVoiceDrawer = false;
                    [self renderFrame];
                    return;
                }
            }
            // Cluster filter chips row (y = 88..110): ALL, BRI, BELT, BRTH, DEEP
            if (pt.y >= 88.0f && pt.y <= 110.0f && pt.x >= 10.0f && pt.x <= 238.0f) {
                int slot = std::clamp(static_cast<int>((pt.x - 10.0f) / 45.6f), 0, 4);
                _drawerClusterFilter = (slot == 0) ? -1 : (slot - 1);
                _drawerScrollY = 0.0f;
                [self renderFrame];
                return;
            }
            // Scrollable Voice Cards (y = 118..H-38)
            if (pt.y >= 118.0f && pt.y <= H - 36.0f) {
                auto filtered = [self drawerFilteredPresets];
                const float cardH = 44.0f, cardGap = 5.0f;
                const float relY = static_cast<float>(pt.y) - 118.0f + _drawerScrollY;
                int row = static_cast<int>(relY / (cardH + cardGap));
                if (row >= 0 && static_cast<size_t>(row) < filtered.size()) {
                    [self togglePinPreset:filtered[static_cast<size_t>(row)]];
                    [self renderFrame];
                    return;
                }
            }
            return;
        }

        // MAP (40) Galaxy Overview hit-testing
        if (_timbreSubMode == 1) {
            const float stageX0 = _showVoiceDrawer ? 248.0f : 0.0f;
            const float stageW = W - stageX0;
            const float stageCX = stageX0 + stageW * 0.50f;
            const float stageCY = 46.0f + (H - 78.0f) * 0.46f;
            const float mapSX = stageW * 0.43f;
            const float mapSY = (H - 78.0f) * 0.41f;

            // Bottom-center floating dock (w = 340, h = 42, y = H - 86)
            const float dockW = 340.0f, dockH = 42.0f;
            const float dockX = stageCX - dockW * 0.5f;
            const float dockY = H - 86.0f;
            if (pt.x >= dockX && pt.x <= dockX + dockW && pt.y >= dockY && pt.y <= dockY + dockH) {
                // MORPH N VOICES -> button (dockX + 128 .. dockX + 266)
                if (pt.x >= dockX + 126.0f && pt.x <= dockX + 268.0f) {
                    _timbreSubMode = 0;
                    [self updateTimbreMorphFromCursor];
                    [self renderFrame];
                    return;
                }
                // + WAV button (dockX + 272 .. dockX + 332)
                if (pt.x >= dockX + 270.0f && pt.x <= dockX + 334.0f) {
                    [self onCloneReferenceVoice:nil];
                    return;
                }
                return;
            }

            // Click nearest voice star (within 20px) to pin/unpin
            const auto& presets = _timbreEngine.presets();
            int bestIdx = -1;
            float bestDist = 22.0f;
            for (size_t i = 0; i < presets.size(); ++i) {
                float sx = stageCX + presets[i].map_x * mapSX;
                float sy = stageCY + presets[i].map_y * mapSY;
                float d = std::hypot(static_cast<float>(pt.x) - sx, static_cast<float>(pt.y) - sy);
                if (d < bestDist) {
                    bestDist = d;
                    bestIdx = static_cast<int>(i);
                }
            }
            if (bestIdx >= 0) {
                [self togglePinPreset:bestIdx];
                [self renderFrame];
            }
            return;
        }

        // Floating Voice Palette panel hit-testing (right side: x = W-248 .. W-20, y = 58 .. 334)
        if (_showPalette) {
            const float px = W - 248.0f, py = 58.0f, pw = 228.0f, ph = 276.0f;
            if (pt.x >= px && pt.x <= px + pw && pt.y >= py && pt.y <= py + ph) {
                // 2D Gender/Weight pad (px+14..px+214, py+34..py+164)
                if (pt.x >= px + 14.0f && pt.x <= px + 214.0f && pt.y >= py + 34.0f && pt.y <= py + 164.0f) {
                    _draggingPaletteXY = true;
                    _paletteParams.gender = std::clamp(((static_cast<float>(pt.x) - (px + 14.0f)) / 200.0f) * 2.0f - 1.0f, -1.0f, 1.0f);
                    _paletteParams.weight = std::clamp(1.0f - ((static_cast<float>(pt.y) - (py + 34.0f)) / 130.0f) * 2.0f, -1.0f, 1.0f);
                    auto emb = _timbreEngine.synthesize_palette_embedding(_paletteParams);
                    auto [cx, cy] = _timbreEngine.project_2d(emb);
                    _timbreCursorX = std::clamp(0.50f + cx * 0.34f, 0.16f, 0.84f);
                    _timbreCursorY = std::clamp(0.50f + cy * 0.34f, 0.16f, 0.84f);
                    [self updateTimbreMorphFromCursor];
                    [self renderFrame];
                    return;
                }
                // Hue bar (px+14..px+214, py+180..py+206)
                if (pt.x >= px + 14.0f && pt.x <= px + 214.0f && pt.y >= py + 180.0f && pt.y <= py + 206.0f) {
                    _draggingPaletteHue = true;
                    _paletteParams.hue = std::clamp((static_cast<float>(pt.x) - (px + 14.0f)) / 200.0f, 0.0f, 1.0f);
                    auto emb = _timbreEngine.synthesize_palette_embedding(_paletteParams);
                    auto [cx, cy] = _timbreEngine.project_2d(emb);
                    _timbreCursorX = std::clamp(0.50f + cx * 0.34f, 0.16f, 0.84f);
                    _timbreCursorY = std::clamp(0.50f + cy * 0.34f, 0.16f, 0.84f);
                    [self updateTimbreMorphFromCursor];
                    [self renderFrame];
                    return;
                }
                // COPY / PASTE Voice Code buttons (y = py+242..py+268, or code bar y = py+216..py+240)
                if (pt.y >= py + 216.0f && pt.y <= py + 268.0f) {
                    if (pt.x >= px + 116.0f && pt.y >= py + 242.0f) {
                        // PASTE Voice Code from clipboard
                        NSPasteboard* pb = [NSPasteboard generalPasteboard];
                        NSString* clip = [pb stringForType:NSPasteboardTypeString];
                        if (clip && clip.length > 0) {
                            auto dec = kuseu::diffsinger::TimbreSpaceEngine::decode_voice_code([clip UTF8String]);
                            if (dec) {
                                _paletteParams = *dec;
                                auto emb = _timbreEngine.synthesize_palette_embedding(_paletteParams);
                                auto [cx, cy] = _timbreEngine.project_2d(emb);
                                _timbreCursorX = std::clamp(0.50f + cx * 0.34f, 0.16f, 0.84f);
                                _timbreCursorY = std::clamp(0.50f + cy * 0.34f, 0.16f, 0.84f);
                                [self updateTimbreMorphFromCursor];
                                _statusBanner = "Pasted & applied Voice Code [" + std::string([clip UTF8String]) + "]";
                            } else {
                                _statusBanner = "Clipboard does not contain a valid KSV1 Voice Code";
                            }
                        } else {
                            _statusBanner = "Clipboard is empty — copy a KSV1 Voice Code first";
                        }
                    } else {
                        std::string code = kuseu::diffsinger::TimbreSpaceEngine::encode_voice_code(_paletteParams);
                        NSPasteboard* pb = [NSPasteboard generalPasteboard];
                        [pb clearContents];
                        [pb setString:[NSString stringWithUTF8String:code.c_str()] forType:NSPasteboardTypeString];
                        _statusBanner = "Copied Voice Code [" + code + "] to clipboard!";
                    }
                    [self renderFrame];
                    return;
                }
                return;
            }
        }

        // STAGE mode faders & canvas
        float stageCX, stageCY, canvasSX, canvasSY, fpX, ffX;
        [self timbreStageMetricsW:W H:H cx:stageCX cy:stageCY sx:canvasSX sy:canvasSY faderPitchX:fpX faderFormantX:ffX];
        const float sy0 = H * 0.28f;
        const float sy1 = H * 0.68f;
        const float shdX = fpX - 18.0f;
        const float shdY = sy1 + 32.0f;

        // Shadow subtraction toggle pill under dual faders
        if (pt.x >= shdX && pt.x <= shdX + 86.0f && pt.y >= shdY && pt.y <= shdY + 26.0f) {
            _shadowSubtract = !_shadowSubtract;
            [self updateTimbreMorphFromCursor];
            [self renderFrame];
            return;
        }
        // Dual Vertical Fader 1: PITCH
        if (std::fabs(static_cast<float>(pt.x) - fpX) <= 18.0f && pt.y >= sy0 - 10.0f && pt.y <= sy1 + 10.0f) {
            _draggingTimbrePitch = true;
            float norm = 1.0f - (static_cast<float>(pt.y) - sy0) / (sy1 - sy0);
            [self syncMacroToVst:3 value:std::clamp(norm, 0.0f, 1.0f)];
            [self renderFrame];
            return;
        }
        // Dual Vertical Fader 2: FORMANT
        if (std::fabs(static_cast<float>(pt.x) - ffX) <= 18.0f && pt.y >= sy0 - 10.0f && pt.y <= sy1 + 10.0f) {
            _draggingTimbreFormant = true;
            float norm = 1.0f - (static_cast<float>(pt.y) - sy0) / (sy1 - sy0);
            [self syncFormantToSession:norm];
            [self renderFrame];
            return;
        }
        // Drag 2D Timbre Morph Cursor anywhere on active STAGE canvas
        if (pt.y >= headerH && pt.y <= H - 32.0f) {
            _draggingTimbreCursor = true;
            float nx = std::clamp((static_cast<float>(pt.x) - stageCX) / std::max(1.0f, canvasSX), -1.0f, 1.0f);
            float ny = std::clamp((static_cast<float>(pt.y) - stageCY) / std::max(1.0f, canvasSY), -1.0f, 1.0f);
            _timbreCursorX = 0.50f + nx * 0.34f;
            _timbreCursorY = 0.50f + ny * 0.34f;
            [self updateTimbreMorphFromCursor];
            [self renderFrame];
            return;
        }
        return;
    }

    // 0. Header clicks: Voice Hub menu (Import WAV / Clone 5s / UTAU .oto / Save / Export MIDI)
    if (pt.y < headerH && pt.x >= 12.0f && pt.x < 340.0f) {
        [self showVoiceHubMenuAtPoint:NSMakePoint(48.0f, headerH)];
        return;
    }

    // 1. Sub-bar clicks: Segmented Tool switcher (Select / Pitch / Lyric), Vocal Macros, Follow & Zoom (- / +)
    if (pt.y >= headerH && pt.y < headerH + subBarH) {
        if (pt.x >= 12 && pt.x < 85)  { _tool = ToolMode::Select;    [self renderFrame]; return; }
        if (pt.x >= 85 && pt.x < 159) { _tool = ToolMode::PitchDraw; [self renderFrame]; return; }
        if (pt.x >= 159 && pt.x <= 232){ _tool = ToolMode::LyricEdit; [self renderFrame]; return; }

        // Snap Grid (1/4, 1/8, 1/16, Off), Quality (ULT/LQ/MQ/HQ), Follow Playhead & Zoom (- / +) pills
        if (pt.x >= W - 238.0f && pt.x < W - 186.0f) {
            _snapGrid = (_snapGrid + 1) % 4;
            static const char* kSnapNames[4] = {"1/4", "1/8", "1/16", "Off"};
            _statusBanner = std::string("Snap Grid -> ") + kSnapNames[_snapGrid] + " (hold Cmd to bypass)";
            [self renderFrame];
            return;
        }
        if (pt.x >= W - 182.0f && pt.x < W - 138.0f) {
            _renderQuality = (_renderQuality + 1) % 4;
            [self renderFrame];
            return;
        }
        if (pt.x >= W - 134.0f && pt.x < W - 72.0f) {
            _followPlayhead = !_followPlayhead;
            [self renderFrame];
            return;
        }
        if (pt.x >= W - 68.0f && pt.x < W - 42.0f) {
            _pxPerBeat = std::clamp(_pxPerBeat / 1.18f, 28.0f, 140.0f);
            [self renderFrame];
            return;
        }
        if (pt.x >= W - 38.0f && pt.x <= W - 12.0f) {
            _pxPerBeat = std::clamp(_pxPerBeat * 1.18f, 28.0f, 140.0f);
            [self renderFrame];
            return;
        }

        // 4 interactive Vocal Macro sliders in middle of subBar
        float mx0 = 246.0f;
        float mw = [self macroSliderWidthForW:W];
        for (int i = 0; i < 4; ++i) {
            float x = mx0 + i * (mw + 8.0f);
            if (pt.x >= x && pt.x <= x + mw) {
                _draggingMacro = i;
                float norm = (static_cast<float>(pt.x) - x) / mw;
                [self syncMacroToVst:i value:norm];
                [self renderFrame];
                return;
            }
        }
        return;
    }

    // 1.5 Bar/Beat Ruler click -> center viewport around clicked beat
    const float rulerH = 20.0f;
    if (pt.y >= headerH + subBarH && pt.y < headerH + subBarH + rulerH && pt.x >= keyW) {
        float clickedBeat = _scrollX + (static_cast<float>(pt.x) - keyW) / _pxPerBeat;
        _scrollX = std::max(0.0f, clickedBeat - 2.0f);
        [self renderFrame];
        return;
    }

    // 2. Expression Lane header tabs (7 vocal texture lanes), One-click Vocal Presets & painting
    const float laneTop = H - footerH - laneH;
    if (pt.y >= laneTop && pt.y < H - footerH) {
        if (pt.y < laneTop + 24.0f) {
            float tx = keyW + 6.0f;
            const float tabStep = 66.0f;
            for (int l = 0; l < kNumExprLanes; ++l) {
                if (pt.x >= tx + l * tabStep && pt.x < tx + (l + 1) * tabStep - 4.0f) {
                    _activeLane = static_cast<ExprLane>(l);
                    [self renderFrame];
                    return;
                }
            }
            // One-click Articulation Preset pills: Belt / Legato / Breath / Growl / Fals
            if (W >= 960.0f) {
                float px0 = keyW + 6.0f + kNumExprLanes * tabStep + 8.0f;
                for (int p = 0; p < 5; ++p) {
                    if (pt.x >= px0 + p * 48.0f && pt.x < px0 + p * 48.0f + 44.0f) {
                        [self applyPresetIndex:p];
                        return;
                    }
                }
            }
            // One-click [Phonemes] visual picker button on right of expression tab bar
            if (pt.x >= W - 226.0f && pt.x < W - 116.0f && _selectedNote >= 0) {
                [self showPhonemePopoverForNote:_selectedNote phonemeIdx:0 atPoint:pt];
                return;
            }
            // One-click [Render ANE] button (uses selected ULT/LQ/MQ/HQ profile & broadcast loudness)
            if (pt.x >= W - 110.0f && pt.x < W - 12.0f) {
                static const char* kQStr[4] = {"ultra", "lq", "mq", "hq"};
                const char* qstr = kQStr[_renderQuality % 4];
                _autoRendering = true;
                _statusBanner = std::string("Rendering phrase on Apple M6 ANE [") + qstr + " · " + _loudnessStd + "]...";
                [self renderFrame];
                auto sess = _session;
                std::string lstd = _loudnessStd;
                __weak KuSeuVocalStudioView* weakSelf = self;
                dispatch_async(dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^{
                    if (sess) {
                        sess->handle_http_request(
                            "POST", "/v1/render",
                            std::string("{\"start_note\":0,\"count\":12,\"quality\":\"") + qstr +
                            "\",\"loudness_standard\":\"" + lstd + "\"}");
                    }
                    dispatch_async(dispatch_get_main_queue(), ^{
                        KuSeuVocalStudioView* s = weakSelf;
                        if (s) { s->_autoRendering = false; [s renderFrame]; }
                    });
                });
                return;
            }
        } else if (pt.x >= keyW) {
            [self pushUndoSnapshot];
            _draggingLane = true;
            [self paintExprLaneAt:pt];
            [self renderFrame];
            return;
        }
    }

    // 3. Piano-Roll note hit-testing
    const float gridTop = headerH + subBarH + rulerH;
    const float gridH = laneTop - gridTop;
    const int nKeys = _maxMidi - _minMidi + 1;
    const float rowH = gridH / static_cast<float>(nKeys);

    if (pt.y >= gridTop && pt.y < laneTop && pt.x >= keyW) {
        // 3a. Hit-test dedicated 18px expanded phoneme timing strip below currently selected note
        if (_selectedNote >= 0 && static_cast<size_t>(_selectedNote) < _notes.size()) {
            NSRect stripR = [self expandedPhonemeStripRectForNote:_selectedNote W:W H:H];
            if (!NSIsEmptyRect(stripR) &&
                pt.x >= stripR.origin.x - 4.0f && pt.x <= stripR.origin.x + stripR.size.width + 4.0f &&
                pt.y >= stripR.origin.y - 2.0f && pt.y <= stripR.origin.y + stripR.size.height + 2.0f) {
                auto& sn = _notes[static_cast<size_t>(_selectedNote)];
                if (sn.phoneme_ratios.size() != sn.phonemes.size() && !sn.phonemes.empty()) {
                    sn.phoneme_ratios.assign(sn.phonemes.size(), 1.0f / static_cast<float>(sn.phonemes.size()));
                }
                if (sn.phonemes.size() >= 2) {
                    float acc = 0.0f;
                    for (size_t s = 0; s + 1 < sn.phoneme_ratios.size(); ++s) {
                        acc += sn.phoneme_ratios[s];
                        float sepX = static_cast<float>(stripR.origin.x) + acc * static_cast<float>(stripR.size.width);
                        if (std::fabs(static_cast<float>(pt.x) - sepX) <= 7.0f) {
                            if (event.clickCount >= 2) {
                                // Double-click separator: reset phoneme ratios & hand back to dsdur neural timing
                                [self pushUndoSnapshot];
                                sn.phonemes = _phonemizer.lookup_word(sn.raw.lyric);
                                if (!sn.phonemes.empty()) {
                                    sn.phoneme_ratios.assign(sn.phonemes.size(), 1.0f / static_cast<float>(sn.phonemes.size()));
                                } else {
                                    sn.phoneme_ratios.clear();
                                }
                                sn.raw.has_phoneme_override = false;
                                if (_session) {
                                    _session->handle_http_request(
                                        "POST", "/v1/phonemes/reset",
                                        "{\"id\":" + std::to_string(_selectedNote) + "}");
                                }
                                _statusBanner = "Phoneme timing reset -> dsdur neural timing (Auto-Rendering ANE...)";
                                [self scheduleAutoRenderAroundNote:_selectedNote];
                                [self renderFrame];
                                return;
                            }
                            [self pushUndoSnapshot];
                            _draggingPhonemeSep = static_cast<int>(s);
                            [self renderFrame];
                            return;
                        }
                    }
                }
                // Double-clicking inside a phoneme chip opens the visual phoneme picker
                if (event.clickCount >= 2 && !sn.phonemes.empty()) {
                    float relX = std::clamp((static_cast<float>(pt.x) - static_cast<float>(stripR.origin.x)) /
                                            std::max(1.0f, static_cast<float>(stripR.size.width)), 0.0f, 0.999f);
                    float acc = 0.0f;
                    int hitPh = static_cast<int>(sn.phonemes.size()) - 1;
                    for (size_t p = 0; p < sn.phoneme_ratios.size(); ++p) {
                        acc += sn.phoneme_ratios[p];
                        if (relX <= acc) { hitPh = static_cast<int>(p); break; }
                    }
                    [self showPhonemePopoverForNote:_selectedNote phonemeIdx:hitPh atPoint:pt];
                }
                return;
            }
        }

        // 3b. Hit-test notes (Smart Tool in Select mode: left 6px resize, right 6px resize, body move)
        for (int i = 0; i < static_cast<int>(_notes.size()); ++i) {
            const auto& n = _notes[static_cast<size_t>(i)];
            float bx = keyW + (static_cast<float>(n.raw.position_ticks) / 480.0f - _scrollX) * _pxPerBeat;
            float bw = std::max(10.0f, (static_cast<float>(n.raw.duration_ticks) / 480.0f) * _pxPerBeat - 2.0f);
            float by = gridTop + static_cast<float>(_maxMidi - n.raw.midi_note) * rowH;
            if (pt.x >= bx && pt.x <= bx + bw && pt.y >= by && pt.y <= by + rowH) {
                _selectedNote = i;
                if (event.clickCount >= 2 || _tool == ToolMode::LyricEdit) {
                    bool phMode = (event.modifierFlags & NSEventModifierFlagShift) != 0;
                    [self beginInlineEdit:i rect:NSMakeRect(bx, by, std::max(96.0f, bw), std::max(22.0f, rowH)) phonemeMode:phMode];
                } else if (_tool == ToolMode::PitchDraw) {
                    [self pushUndoSnapshot];
                    _draggingPitch = true;
                } else {
                    // Smart Tool in Select mode
                    if (pt.x <= bx + 6.0f && bw >= 12.0f) {
                        _noteDragMode = 2; // resize left edge
                    } else if (pt.x >= bx + bw - 6.0f) {
                        _noteDragMode = 3; // resize right edge
                    } else {
                        _noteDragMode = 1; // move note body
                    }
                    _dragOrigPosTicks = n.raw.position_ticks;
                    _dragOrigDurTicks = n.raw.duration_ticks;
                    _dragOrigMidi = n.raw.midi_note;
                    _dragStartX = static_cast<float>(pt.x);
                    _dragStartY = static_cast<float>(pt.y);
                    _noteDragMoved = false;
                }
                [self renderFrame];
                return;
            }
        }

        // 3c. Double-click empty piano-roll grid -> create new note ("la", 480 ticks) & select it
        if (event.clickCount >= 2) {
            const bool bypassSnap = (event.modifierFlags & NSEventModifierFlagCommand) != 0;
            const double rawTicks = (static_cast<double>(_scrollX) + (static_cast<double>(pt.x) - keyW) / _pxPerBeat) * 480.0;
            const int64_t posTicks = [self snapTicks:rawTicks bypass:bypassSnap];
            const int midi = std::clamp(_maxMidi - static_cast<int>(std::floor((static_cast<float>(pt.y) - gridTop) / rowH)),
                                        _minMidi, _maxMidi);
            [self pushUndoSnapshot];
            VocalNote vn;
            vn.raw.position_ticks = posTicks;
            vn.raw.duration_ticks = 480;
            vn.raw.midi_note = midi;
            vn.raw.lyric = "la";
            vn.raw.delivery = kuseu::diffsinger::VocalDelivery::Sing;
            vn.phonemes = _phonemizer.lookup_word("la");
            if (!vn.phonemes.empty()) {
                vn.phoneme_ratios.assign(vn.phonemes.size(), 1.0f / static_cast<float>(vn.phonemes.size()));
            }
            vn.vibrato_depth = 0.28f;
            auto it = std::upper_bound(_notes.begin(), _notes.end(), posTicks,
                [](int64_t t, const VocalNote& other) { return t < other.raw.position_ticks; });
            const int newIdx = static_cast<int>(std::distance(_notes.begin(), it));
            _notes.insert(it, std::move(vn));
            _selectedNote = newIdx;
            if (_session) {
                _session->handle_http_request(
                    "POST", "/v1/notes/add",
                    "{\"position_ticks\":" + std::to_string(posTicks) +
                    ",\"duration_ticks\":480,\"midi\":" + std::to_string(midi) +
                    ",\"lyric\":\"la\"}");
            }
            _statusBanner = "Added note \"la\" (" + midi_name(midi) + ") · Auto-Rendering ANE...";
            [self scheduleAutoRenderAroundNote:_selectedNote];
            [self renderFrame];
            return;
        }
    }
}

- (void)mouseDragged:(NSEvent*)event {
    NSPoint pt = [self convertPoint:event.locationInWindow fromView:nil];
    const float W = static_cast<float>(self.bounds.size.width);
    const float H = static_cast<float>(self.bounds.size.height);
    if (_draggingPaletteXY) {
        const float px = W - 248.0f, py = 58.0f;
        _paletteParams.gender = std::clamp(((static_cast<float>(pt.x) - (px + 14.0f)) / 200.0f) * 2.0f - 1.0f, -1.0f, 1.0f);
        _paletteParams.weight = std::clamp(1.0f - ((static_cast<float>(pt.y) - (py + 34.0f)) / 130.0f) * 2.0f, -1.0f, 1.0f);
        auto emb = _timbreEngine.synthesize_palette_embedding(_paletteParams);
        auto [cx, cy] = _timbreEngine.project_2d(emb);
        _timbreCursorX = std::clamp(0.50f + cx * 0.34f, 0.16f, 0.84f);
        _timbreCursorY = std::clamp(0.50f + cy * 0.34f, 0.16f, 0.84f);
        [self updateTimbreMorphFromCursor];
        [self renderFrame];
        return;
    }
    if (_draggingPaletteHue) {
        const float px = W - 248.0f;
        _paletteParams.hue = std::clamp((static_cast<float>(pt.x) - (px + 14.0f)) / 200.0f, 0.0f, 1.0f);
        auto emb = _timbreEngine.synthesize_palette_embedding(_paletteParams);
        auto [cx, cy] = _timbreEngine.project_2d(emb);
        _timbreCursorX = std::clamp(0.50f + cx * 0.34f, 0.16f, 0.84f);
        _timbreCursorY = std::clamp(0.50f + cy * 0.34f, 0.16f, 0.84f);
        [self updateTimbreMorphFromCursor];
        [self renderFrame];
        return;
    }
    if (_draggingTimbreCursor) {
        float stageCX, stageCY, canvasSX, canvasSY, fpX, ffX;
        [self timbreStageMetricsW:W H:H cx:stageCX cy:stageCY sx:canvasSX sy:canvasSY faderPitchX:fpX faderFormantX:ffX];
        float nx = std::clamp((static_cast<float>(pt.x) - stageCX) / std::max(1.0f, canvasSX), -1.0f, 1.0f);
        float ny = std::clamp((static_cast<float>(pt.y) - stageCY) / std::max(1.0f, canvasSY), -1.0f, 1.0f);
        _timbreCursorX = 0.50f + nx * 0.34f;
        _timbreCursorY = 0.50f + ny * 0.34f;
        [self updateTimbreMorphFromCursor];
        [self renderFrame];
        return;
    }
    if (_draggingTimbrePitch) {
        const float sy0 = H * 0.28f, sy1 = H * 0.68f;
        float norm = 1.0f - (static_cast<float>(pt.y) - sy0) / (sy1 - sy0);
        [self syncMacroToVst:3 value:std::clamp(norm, 0.0f, 1.0f)];
        [self renderFrame];
        return;
    }
    if (_draggingTimbreFormant) {
        const float sy0 = H * 0.28f, sy1 = H * 0.68f;
        float norm = 1.0f - (static_cast<float>(pt.y) - sy0) / (sy1 - sy0);
        [self syncFormantToSession:norm];
        [self renderFrame];
        return;
    }
    if (_draggingMacro >= 0) {
        float mx0 = 246.0f;
        float mw = [self macroSliderWidthForW:W];
        float x = mx0 + _draggingMacro * (mw + 8.0f);
        [self syncMacroToVst:_draggingMacro value:(static_cast<float>(pt.x) - x) / mw];
        [self renderFrame];
    } else if (_draggingLane) {
        [self paintExprLaneAt:pt];
        [self renderFrame];
    } else if (_draggingPhonemeSep >= 0 && _selectedNote >= 0 && static_cast<size_t>(_selectedNote) < _notes.size()) {
        auto& ratios = _notes[_selectedNote].phoneme_ratios;
        const size_t s = static_cast<size_t>(_draggingPhonemeSep);
        if (s + 1 < ratios.size()) {
            NSRect stripR = [self expandedPhonemeStripRectForNote:_selectedNote W:W H:H];
            float stripW = std::max(24.0f, static_cast<float>(stripR.size.width));
            float delta = static_cast<float>(event.deltaX) / stripW;
            float pairSum = ratios[s] + ratios[s + 1];
            float nextA = std::clamp(ratios[s] + delta, 0.06f, pairSum - 0.06f);
            ratios[s] = nextA;
            ratios[s + 1] = pairSum - nextA;
            [self renderFrame];
        }
    } else if (_noteDragMode > 0 && _selectedNote >= 0 && static_cast<size_t>(_selectedNote) < _notes.size()) {
        const bool bypassSnap = (event.modifierFlags & NSEventModifierFlagCommand) != 0;
        const float dxPx = static_cast<float>(pt.x) - _dragStartX;
        const float dyPx = static_cast<float>(pt.y) - _dragStartY;
        if (!_noteDragMoved && (std::fabs(dxPx) > 2.0f || std::fabs(dyPx) > 2.0f)) {
            [self pushUndoSnapshot];
            _noteDragMoved = true;
        }
        if (_noteDragMoved) {
            float headerH, subBarH, laneH, footerH, keyW;
            [self layoutMetrics:headerH subBarH:subBarH laneH:laneH footerH:footerH keyW:keyW];
            const float gridTop = headerH + subBarH + 20.0f;
            const float laneTop = H - footerH - laneH;
            const float rowH = std::max(1.0f, (laneTop - gridTop) / static_cast<float>(_maxMidi - _minMidi + 1));
            const double dTicks = (static_cast<double>(dxPx) / static_cast<double>(_pxPerBeat)) * 480.0;
            auto& vn = _notes[static_cast<size_t>(_selectedNote)];
            if (_noteDragMode == 1) {
                vn.raw.position_ticks = [self snapTicks:(static_cast<double>(_dragOrigPosTicks) + dTicks) bypass:bypassSnap];
                int dMidi = static_cast<int>(std::lround(-dyPx / rowH));
                vn.raw.midi_note = std::clamp(_dragOrigMidi + dMidi, _minMidi, _maxMidi);
            } else if (_noteDragMode == 2) {
                const int64_t origEnd = _dragOrigPosTicks + _dragOrigDurTicks;
                int64_t newPos = [self snapTicks:(static_cast<double>(_dragOrigPosTicks) + dTicks) bypass:bypassSnap];
                newPos = std::clamp<int64_t>(newPos, 0, origEnd - 120);
                vn.raw.position_ticks = newPos;
                vn.raw.duration_ticks = std::max<int64_t>(120, origEnd - newPos);
            } else if (_noteDragMode == 3) {
                const int64_t origEnd = _dragOrigPosTicks + _dragOrigDurTicks;
                int64_t newEnd = [self snapTicks:(static_cast<double>(origEnd) + dTicks) bypass:bypassSnap];
                vn.raw.duration_ticks = std::max<int64_t>(120, newEnd - _dragOrigPosTicks);
            }
            [self renderFrame];
        }
    } else if (_draggingPitch && _selectedNote >= 0 && static_cast<size_t>(_selectedNote) < _notes.size()) {
        _notes[_selectedNote].pitch_offset = std::clamp(
            _notes[_selectedNote].pitch_offset - static_cast<float>(event.deltaY) * 0.04f, -2.0f, 2.0f);
        [self renderFrame];
    }
}

- (void)mouseUp:(NSEvent*)event {
    (void)event;
    if (_draggingPhonemeSep >= 0 && _selectedNote >= 0 && _session &&
        static_cast<size_t>(_selectedNote) < _notes.size()) {
        const auto& r = _notes[_selectedNote].phoneme_ratios;
        std::string arr;
        for (size_t i = 0; i < r.size(); ++i) {
            if (i > 0) arr += ",";
            arr += std::to_string(r[i]);
        }
        _session->handle_http_request("POST", "/v1/phonemes/timing",
            "{\"id\":" + std::to_string(_selectedNote) + ",\"ratios\":[" + arr + "]}");
        _statusBanner = "Phoneme timing updated (Auto-Rendering ANE...)";
        [self scheduleAutoRenderAroundNote:_selectedNote];
    } else if (_noteDragMode > 0 && _noteDragMoved && _selectedNote >= 0 &&
               static_cast<size_t>(_selectedNote) < _notes.size()) {
        const auto& vn = _notes[static_cast<size_t>(_selectedNote)];
        if (_session) {
            _session->handle_http_request(
                "POST", "/v1/notes/update",
                "{\"id\":" + std::to_string(_selectedNote) +
                ",\"position_ticks\":" + std::to_string(vn.raw.position_ticks) +
                ",\"duration_ticks\":" + std::to_string(vn.raw.duration_ticks) +
                ",\"midi\":" + std::to_string(vn.raw.midi_note) + "}");
        }
        _statusBanner = "Note updated (Auto-Rendering ANE...)";
        [self scheduleAutoRenderAroundNote:_selectedNote];
    } else if (_draggingLane || _draggingPitch || _draggingTimbreCursor || _draggingTimbrePitch || _draggingTimbreFormant || _draggingPaletteXY || _draggingPaletteHue) {
        [self scheduleAutoRenderAroundNote:std::max(0, _selectedNote)];
    }
    const bool needsClearRedraw = (_draggingPhonemeSep >= 0);
    _draggingLane = false;
    _draggingPitch = false;
    _draggingPhonemeSep = -1;
    _draggingMacro = -1;
    _noteDragMode = 0;
    _noteDragMoved = false;
    _draggingTimbreCursor = false;
    _draggingTimbrePitch = false;
    _draggingTimbreFormant = false;
    _draggingPaletteXY = false;
    _draggingPaletteHue = false;
    if (needsClearRedraw) {
        [self renderFrame];
    }
}

- (void)scrollWheel:(NSEvent*)event {
    if (_viewMode == 1 && _showVoiceDrawer) {
        NSPoint pt = [self convertPoint:event.locationInWindow fromView:nil];
        if (pt.x <= 248.0f) {
            auto filtered = [self drawerFilteredPresets];
            const float H = static_cast<float>(self.bounds.size.height);
            const float listH = std::max(80.0f, H - 156.0f);
            const float contentH = static_cast<float>(filtered.size()) * 49.0f;
            const float maxScroll = std::max(0.0f, contentH - listH);
            _drawerScrollY = std::clamp(_drawerScrollY - static_cast<float>(event.scrollingDeltaY) * 1.4f, 0.0f, maxScroll);
            [self renderFrame];
            return;
        }
    }
    if (event.modifierFlags & NSEventModifierFlagOption) {
        _pxPerBeat = std::clamp(_pxPerBeat + static_cast<float>(event.scrollingDeltaY) * 1.5f, 28.0f, 140.0f);
    } else {
        _scrollX = std::max(0.0f, _scrollX - static_cast<float>(event.scrollingDeltaX) * 0.045f);
    }
    [self renderFrame];
}

- (void)updateTrackingAreas {
    [super updateTrackingAreas];
    if (_trackingArea) {
        [self removeTrackingArea:_trackingArea];
        _trackingArea = nil;
    }
    NSTrackingAreaOptions opts = NSTrackingMouseMoved | NSTrackingMouseEnteredAndExited |
                                 NSTrackingActiveInKeyWindow | NSTrackingInVisibleRect;
    _trackingArea = [[NSTrackingArea alloc] initWithRect:self.bounds options:opts owner:self userInfo:nil];
    [self addTrackingArea:_trackingArea];
}

- (void)mouseExited:(NSEvent*)event {
    (void)event;
    if (_hasHover) {
        _hasHover = false;
        _hoverZone = 0;
        [[NSCursor arrowCursor] set];
        [self renderFrame];
    }
}

- (void)mouseMoved:(NSEvent*)event {
    NSPoint pt = [self convertPoint:event.locationInWindow fromView:nil];
    _hoverPt = pt;
    _hasHover = true;

    const float W = static_cast<float>(self.bounds.size.width);
    const float H = static_cast<float>(self.bounds.size.height);
    float headerH, subBarH, laneH, footerH, keyW;
    [self layoutMetrics:headerH subBarH:subBarH laneH:laneH footerH:footerH keyW:keyW];

    bool useResizeLR = false;
    int zone = 0;

    if (_viewMode == 1) {
        int prevHoverPreset = _hoveredPresetIdx;
        _hoveredPresetIdx = -1;
        if (pt.y <= headerH) {
            zone = 100 + static_cast<int>(pt.x / 20.0f);
        } else if (_showVoiceDrawer && pt.x <= 248.0f) {
            zone = 210 + static_cast<int>(pt.y / 24.0f);
        } else if (_timbreSubMode == 1) {
            const float stageX0 = _showVoiceDrawer ? 248.0f : 0.0f;
            const float stageW = W - stageX0;
            const float stageCX = stageX0 + stageW * 0.50f;
            const float stageCY = 46.0f + (H - 78.0f) * 0.46f;
            const float mapSX = stageW * 0.43f;
            const float mapSY = (H - 78.0f) * 0.41f;
            const auto& presets = _timbreEngine.presets();
            float bestD = 20.0f;
            for (size_t i = 0; i < presets.size(); ++i) {
                float sx = stageCX + presets[i].map_x * mapSX;
                float sy = stageCY + presets[i].map_y * mapSY;
                float d = std::hypot(static_cast<float>(pt.x) - sx, static_cast<float>(pt.y) - sy);
                if (d < bestD) { bestD = d; _hoveredPresetIdx = static_cast<int>(i); }
            }
            if (_hoveredPresetIdx >= 0) zone = 500 + _hoveredPresetIdx;
            else if (pt.y >= H - 92.0f && pt.y <= H - 38.0f) zone = 205;
        } else {
            float stageCX, stageCY, canvasSX, canvasSY, fpX, ffX;
            [self timbreStageMetricsW:W H:H cx:stageCX cy:stageCY sx:canvasSX sy:canvasSY faderPitchX:fpX faderFormantX:ffX];
            if (_showPalette && pt.x >= W - 248.0f && pt.x <= W - 20.0f && pt.y >= 58.0f && pt.y <= 334.0f) {
                zone = 201;
            } else {
                float bestD = 18.0f;
                for (const auto& ev : _lastMorph.nodes) {
                    float sx = stageCX + ev.x * canvasSX;
                    float sy = stageCY + ev.y * canvasSY;
                    float d = std::hypot(static_cast<float>(pt.x) - sx, static_cast<float>(pt.y) - sy);
                    if (d < bestD) { bestD = d; _hoveredPresetIdx = ev.preset_idx; }
                }
                if (_hoveredPresetIdx >= 0) zone = 500 + _hoveredPresetIdx;
            }
        }
        if (prevHoverPreset != _hoveredPresetIdx) zone = 900 + _hoveredPresetIdx;
    } else {
        const float rulerH = 20.0f;
        const float gridTop = headerH + subBarH + rulerH;
        const float laneTop = H - footerH - laneH;
        const float gridH = laneTop - gridTop;
        const int nKeys = _maxMidi - _minMidi + 1;
        const float rowH = std::max(1.0f, gridH / static_cast<float>(nKeys));

        if (pt.y < headerH) {
            zone = 10 + static_cast<int>(pt.x / 24.0f);
        } else if (pt.y < headerH + subBarH) {
            zone = 300 + static_cast<int>(pt.x / 20.0f);
        } else if (pt.y >= laneTop && pt.y < laneTop + 26.0f) {
            zone = 600 + static_cast<int>(pt.x / 20.0f);
        } else if (pt.y >= gridTop && pt.y < laneTop && pt.x >= keyW) {
            // Check expanded phoneme strip separator handles
            if (_selectedNote >= 0 && static_cast<size_t>(_selectedNote) < _notes.size()) {
                NSRect stripR = [self expandedPhonemeStripRectForNote:_selectedNote W:W H:H];
                if (!NSIsEmptyRect(stripR) &&
                    pt.y >= stripR.origin.y - 2.0f && pt.y <= stripR.origin.y + stripR.size.height + 2.0f) {
                    const auto& sn = _notes[static_cast<size_t>(_selectedNote)];
                    if (sn.phonemes.size() >= 2) {
                        float acc = 0.0f;
                        for (size_t s = 0; s + 1 < sn.phonemes.size(); ++s) {
                            float frac = (sn.phoneme_ratios.size() == sn.phonemes.size())
                                             ? sn.phoneme_ratios[s]
                                             : (1.0f / static_cast<float>(sn.phonemes.size()));
                            acc += frac;
                            float sepX = static_cast<float>(stripR.origin.x) + acc * static_cast<float>(stripR.size.width);
                            if (std::fabs(static_cast<float>(pt.x) - sepX) <= 7.0f) {
                                useResizeLR = true;
                                break;
                            }
                        }
                    }
                }
            }
            // Check note left/right 6px resize edges in Select mode
            if (!useResizeLR && _tool == ToolMode::Select) {
                for (int i = 0; i < static_cast<int>(_notes.size()); ++i) {
                    const auto& n = _notes[static_cast<size_t>(i)];
                    float bx = keyW + (static_cast<float>(n.raw.position_ticks) / 480.0f - _scrollX) * _pxPerBeat;
                    float bw = std::max(10.0f, (static_cast<float>(n.raw.duration_ticks) / 480.0f) * _pxPerBeat - 2.0f);
                    float by = gridTop + static_cast<float>(_maxMidi - n.raw.midi_note) * rowH;
                    if (pt.x >= bx && pt.x <= bx + bw && pt.y >= by && pt.y <= by + rowH) {
                        if ((pt.x <= bx + 6.0f && bw >= 12.0f) || pt.x >= bx + bw - 6.0f) {
                            useResizeLR = true;
                        }
                        break;
                    }
                }
            }
        }
    }

    if (useResizeLR) {
        [[NSCursor resizeLeftRightCursor] set];
    } else {
        [[NSCursor arrowCursor] set];
    }

    if (zone != _hoverZone) {
        _hoverZone = zone;
        [self renderFrame];
    }
}

- (BOOL)isHoverRectX:(float)x y:(float)y w:(float)w h:(float)h {
    return _hasHover && _hoverPt.x >= x && _hoverPt.x <= x + w && _hoverPt.y >= y && _hoverPt.y <= y + h;
}

- (void)addLabel:(NSString*)text
           frame:(CGRect)frame
            size:(CGFloat)sz
           color:(NSColor*)col
            role:(FontRole)role
           align:(NSTextAlignment)align
            kern:(CGFloat)kernVal {
    if (!text || !_metalLayer) return;
    NSFont* font = nil;
    CGFloat effectiveKern = kernVal;
    switch (role) {
        case FontRole::HeroWide:
            font = [NSFont systemFontOfSize:sz weight:NSFontWeightHeavy width:NSFontWidthExpanded];
            if (effectiveKern == 0.0) effectiveKern = 2.4;
            break;
        case FontRole::Condensed:
            font = [NSFont systemFontOfSize:sz weight:NSFontWeightSemibold width:NSFontWidthCondensed];
            if (effectiveKern == 0.0) effectiveKern = 0.8;
            break;
        case FontRole::CondensedBold:
            font = [NSFont systemFontOfSize:sz weight:NSFontWeightBold width:NSFontWidthCondensed];
            if (effectiveKern == 0.0) effectiveKern = 0.8;
            break;
        case FontRole::TabularMono:
            font = [NSFont monospacedDigitSystemFontOfSize:sz weight:NSFontWeightMedium];
            break;
        case FontRole::TabularMonoBold:
            font = [NSFont monospacedDigitSystemFontOfSize:sz weight:NSFontWeightSemibold];
            break;
        case FontRole::BodyBold:
            font = [NSFont systemFontOfSize:sz weight:NSFontWeightSemibold];
            break;
        case FontRole::Body:
        default:
            font = [NSFont systemFontOfSize:sz weight:NSFontWeightRegular];
            break;
    }
    if (!font) font = [NSFont systemFontOfSize:sz];

    NSMutableParagraphStyle* ps = [[NSMutableParagraphStyle alloc] init];
    ps.alignment = align;
    ps.lineBreakMode = NSLineBreakByTruncatingTail;

    NSMutableDictionary<NSAttributedStringKey, id>* attrs = [NSMutableDictionary dictionaryWithDictionary:@{
        NSFontAttributeName: font,
        NSForegroundColorAttributeName: col,
        NSParagraphStyleAttributeName: ps,
    }];
    if (std::fabs(effectiveKern) > 0.001) {
        attrs[NSKernAttributeName] = @(effectiveKern);
    }

    CATextLayer* tl = [CATextLayer layer];
    tl.string = [[NSAttributedString alloc] initWithString:text attributes:attrs];
    tl.contentsScale = _metalLayer.contentsScale;
    tl.truncationMode = kCATruncationEnd;
    if (align == NSTextAlignmentCenter) {
        tl.alignmentMode = kCAAlignmentCenter;
    } else if (align == NSTextAlignmentRight) {
        tl.alignmentMode = kCAAlignmentRight;
    } else {
        tl.alignmentMode = kCAAlignmentLeft;
    }
    tl.frame = frame;
    [_metalLayer addSublayer:tl];
}

- (void)encodeCurrentFrameToEncoder:(id<MTLRenderCommandEncoder>)enc {
    if (_viewMode == 1 && _timbreBgPipeline) {
        [enc setRenderPipelineState:_timbreBgPipeline];
        [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
    }
    if (!_lastVerts.empty()) {
        [enc setRenderPipelineState:_pipeline];
        id<MTLBuffer> vb = [_device newBufferWithBytes:_lastVerts.data()
                                                length:_lastVerts.size() * sizeof(Vertex2D)
                                               options:MTLResourceStorageModeShared];
        [enc setVertexBuffer:vb offset:0 atIndex:0];
        [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:_lastVerts.size()];
    }
    if (_rrectPipeline && !_lastRRectVerts.empty()) {
        [enc setRenderPipelineState:_rrectPipeline];
        id<MTLBuffer> rb = [_device newBufferWithBytes:_lastRRectVerts.data()
                                                length:_lastRRectVerts.size() * sizeof(RRectVertex)
                                               options:MTLResourceStorageModeShared];
        [enc setVertexBuffer:rb offset:0 atIndex:0];
        [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:_lastRRectVerts.size()];
    }
    if (!_lastMidVerts.empty()) {
        [enc setRenderPipelineState:_pipeline];
        id<MTLBuffer> mb = [_device newBufferWithBytes:_lastMidVerts.data()
                                                length:_lastMidVerts.size() * sizeof(Vertex2D)
                                               options:MTLResourceStorageModeShared];
        [enc setVertexBuffer:mb offset:0 atIndex:0];
        [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:_lastMidVerts.size()];
    }
    if (_sdfPipeline && !_lastSdfVerts.empty()) {
        [enc setRenderPipelineState:_sdfPipeline];
        id<MTLBuffer> sb = [_device newBufferWithBytes:_lastSdfVerts.data()
                                                length:_lastSdfVerts.size() * sizeof(SdfVertex)
                                               options:MTLResourceStorageModeShared];
        [enc setVertexBuffer:sb offset:0 atIndex:0];
        [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:_lastSdfVerts.size()];
    }
    if (_rrectPipeline && !_lastOverlayRRectVerts.empty()) {
        [enc setRenderPipelineState:_rrectPipeline];
        id<MTLBuffer> orb = [_device newBufferWithBytes:_lastOverlayRRectVerts.data()
                                                 length:_lastOverlayRRectVerts.size() * sizeof(RRectVertex)
                                                options:MTLResourceStorageModeShared];
        [enc setVertexBuffer:orb offset:0 atIndex:0];
        [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:_lastOverlayRRectVerts.size()];
    }
    if (!_lastOverlayVerts.empty()) {
        [enc setRenderPipelineState:_pipeline];
        id<MTLBuffer> ovb = [_device newBufferWithBytes:_lastOverlayVerts.data()
                                                 length:_lastOverlayVerts.size() * sizeof(Vertex2D)
                                                options:MTLResourceStorageModeShared];
        [enc setVertexBuffer:ovb offset:0 atIndex:0];
        [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:_lastOverlayVerts.size()];
    }
    if (_sdfPipeline && !_lastOverlaySdfVerts.empty()) {
        [enc setRenderPipelineState:_sdfPipeline];
        id<MTLBuffer> osb = [_device newBufferWithBytes:_lastOverlaySdfVerts.data()
                                                 length:_lastOverlaySdfVerts.size() * sizeof(SdfVertex)
                                                options:MTLResourceStorageModeShared];
        [enc setVertexBuffer:osb offset:0 atIndex:0];
        [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:_lastOverlaySdfVerts.size()];
    }
}

- (void)renderTimbreSpaceW:(float)W H:(float)H {
    std::vector<Vertex2D> verts;
    std::vector<SdfVertex> sdfs;
    std::vector<RRectVertex> rrects;
    std::vector<RRectVertex> overlayRRects;
    std::vector<Vertex2D> overlayVerts;
    std::vector<SdfVertex> overlaySdfs;
    verts.reserve(2048);
    sdfs.reserve(2048);
    rrects.reserve(256);

    auto to_ndc_x = [&](float x) { return (x / W) * 2.0f - 1.0f; };
    auto to_ndc_y = [&](float y) { return 1.0f - (y / H) * 2.0f; };

    auto push_seg = [&](float x0, float y0, float x1, float y1, float thick, float r, float g, float b, float a) {
        float dx = x1 - x0, dy = y1 - y0;
        float len = std::hypot(dx, dy);
        if (len < 0.001f) return;
        float nx = -dy / len * (thick * 0.5f), ny = dx / len * (thick * 0.5f);
        float ax = to_ndc_x(x0 + nx), ay = to_ndc_y(y0 + ny);
        float bx = to_ndc_x(x0 - nx), by = to_ndc_y(y0 - ny);
        float cx = to_ndc_x(x1 + nx), cy = to_ndc_y(y1 + ny);
        float dx2 = to_ndc_x(x1 - nx), dy2 = to_ndc_y(y1 - ny);
        verts.push_back({ax, ay, r, g, b, a}); verts.push_back({cx, cy, r, g, b, a}); verts.push_back({bx, by, r, g, b, a});
        verts.push_back({cx, cy, r, g, b, a}); verts.push_back({dx2, dy2, r, g, b, a}); verts.push_back({bx, by, r, g, b, a});
    };

    auto push_sdf_circle = [&](float cx, float cy, float rad, float r, float g, float b, float a, float inner_r = 0.0f) {
        append_sdf_circle(sdfs, W, H, cx, cy, rad, r, g, b, a, inner_r);
    };

    auto push_rrect = [&](float x, float y, float w, float h, float radius,
                          float fillR, float fillG, float fillB, float fillA,
                          float borderR, float borderG, float borderB, float borderA,
                          float borderW = 1.0f, float spec = 0.0f) {
        append_rrect(rrects, W, H, x, y, w, h, radius,
                     fillR, fillG, fillB, fillA, borderR, borderG, borderB, borderA, borderW, spec);
    };

    auto push_led = [&](float cx, float cy, float rad, float r, float g, float b, bool active) {
        if (active) {
            append_sdf_circle(sdfs, W, H, cx, cy, rad * 2.35f, r, g, b, 0.22f, -1.0f);
            append_sdf_circle(sdfs, W, H, cx, cy, rad * 1.45f, r, g, b, 0.28f, -1.0f);
            append_sdf_circle(sdfs, W, H, cx, cy, rad, r, g, b, 1.0f, 0.0f);
        } else {
            append_sdf_circle(sdfs, W, H, cx, cy, rad * 0.85f, 0.34f, 0.38f, 0.46f, 0.55f, 0.0f);
        }
    };

    auto hover_boost = [&](float x, float y, float w, float h) -> float {
        return [self isHoverRectX:x y:y w:w h:h] ? 0.07f : 0.0f;
    };

    auto push_rect = [&](float x, float y, float w, float h, float r, float g, float b, float a) {
        float x0 = to_ndc_x(x), x1 = to_ndc_x(x + w);
        float y0 = to_ndc_y(y), y1 = to_ndc_y(y + h);
        verts.push_back({x0, y0, r, g, b, a}); verts.push_back({x1, y0, r, g, b, a}); verts.push_back({x0, y1, r, g, b, a});
        verts.push_back({x1, y0, r, g, b, a}); verts.push_back({x1, y1, r, g, b, a}); verts.push_back({x0, y1, r, g, b, a});
    };

    auto push_overlay_rect = [&](float x, float y, float w, float h, float r, float g, float b, float a) {
        float x0 = to_ndc_x(x), x1 = to_ndc_x(x + w);
        float y0 = to_ndc_y(y), y1 = to_ndc_y(y + h);
        overlayVerts.push_back({x0, y0, r, g, b, a}); overlayVerts.push_back({x1, y0, r, g, b, a}); overlayVerts.push_back({x0, y1, r, g, b, a});
        overlayVerts.push_back({x1, y0, r, g, b, a}); overlayVerts.push_back({x1, y1, r, g, b, a}); overlayVerts.push_back({x0, y1, r, g, b, a});
    };

    // =========================================================================
    // 1. MAIN CANVAS: EITHER [MAP (40)] GALAXY OVERVIEW OR [STAGE] FOCUS MORPH
    // =========================================================================
    float stageCX = W * 0.50f, stageCY = H * 0.50f, canvasSX = W * 0.34f, canvasSY = H * 0.34f;
    float fpX = 32.0f, ffX = 72.0f;
    [self timbreStageMetricsW:W H:H cx:stageCX cy:stageCY sx:canvasSX sy:canvasSY faderPitchX:fpX faderFormantX:ffX];

    struct FloatingBadge {
        float x, y, w, h;
        float r, g, b;
        std::string text;
        bool isPinned;
    };
    std::vector<FloatingBadge> floatingBadges;
    int clusterCounts[4] = {0, 0, 0, 0};
    for (const auto& pr : _timbreEngine.presets()) {
        if (pr.cluster_id >= 0 && pr.cluster_id < 4) clusterCounts[pr.cluster_id]++;
    }

    const float sy0 = H * 0.28f;
    const float sy1 = H * 0.68f;
    const float shdX = fpX - 18.0f;
    const float shdY = sy1 + 32.0f;

    if (_timbreSubMode == 1) {
        // ---- MAP (40) CLUSTER GALAXY OVERVIEW ----
        const float mapX0 = _showVoiceDrawer ? 248.0f : 0.0f;
        const float mapW = W - mapX0;
        const float mapCX = mapX0 + mapW * 0.50f;
        const float mapCY = 46.0f + (H - 78.0f) * 0.46f;
        const float mapSX = mapW * 0.43f;
        const float mapSY = (H - 78.0f) * 0.41f;
        const float minR = std::min(mapSX, mapSY);

        // Faint polar coordinate rings & crosshairs
        push_sdf_circle(mapCX, mapCY, minR * 0.34f, 0.45f, 0.58f, 0.78f, 0.10f, 0.985f);
        push_sdf_circle(mapCX, mapCY, minR * 0.68f, 0.45f, 0.58f, 0.78f, 0.08f, 0.990f);
        push_sdf_circle(mapCX, mapCY, minR * 1.02f, 0.45f, 0.58f, 0.78f, 0.06f, 0.993f);
        push_seg(mapCX - mapSX * 0.96f, mapCY, mapCX + mapSX * 0.96f, mapCY, 0.9f, 0.35f, 0.45f, 0.62f, 0.14f);
        push_seg(mapCX, mapCY - mapSY * 0.94f, mapCX, mapCY + mapSY * 0.94f, 0.9f, 0.35f, 0.45f, 0.62f, 0.14f);

        // 4 Translucent Quadrant Semantic Cluster Clouds
        static constexpr float kQCX[4] = { 0.45f,  0.45f, -0.45f, -0.45f};
        static constexpr float kQCY[4] = {-0.38f,  0.38f, -0.38f,  0.38f};
        for (int c = 0; c < 4; ++c) {
            auto cc = kuseu::diffsinger::TimbrePresetCurve::cluster_color(c);
            float qx = mapCX + kQCX[c] * mapSX;
            float qy = mapCY + kQCY[c] * mapSY;
            push_sdf_circle(qx, qy, minR * 0.62f, cc[0], cc[1], cc[2], 0.13f, -1.0f);
            push_sdf_circle(qx, qy, minR * 0.34f, cc[0], cc[1], cc[2], 0.09f, -1.0f);
        }

        // Center morph hub node
        push_sdf_circle(mapCX, mapCY, 16.0f, 0.28f, 0.74f, 0.98f, 0.16f, -1.0f);
        push_sdf_circle(mapCX, mapCY, 5.5f, 0.85f, 0.94f, 1.0f, 0.45f, 0.68f);

        // Preview lines from pinned stars -> center hub + all 40 voice stars
        const auto& presets = _timbreEngine.presets();
        for (size_t i = 0; i < presets.size(); ++i) {
            const auto& pr = presets[i];
            const bool pinned = [self isPresetPinned:static_cast<int>(i)];
            const bool hovered = (_hoveredPresetIdx == static_cast<int>(i));
            const float sx = mapCX + pr.map_x * mapSX;
            const float sy = mapCY + pr.map_y * mapSY;
            auto cc = kuseu::diffsinger::TimbrePresetCurve::cluster_color(pr.cluster_id);

            if (pinned) {
                push_seg(mapCX, mapCY, sx, sy, 1.35f, cc[0], cc[1], cc[2], 0.48f);
            }
            if (pinned || hovered) {
                push_sdf_circle(sx, sy, pinned ? 20.0f : 14.0f, cc[0], cc[1], cc[2], pinned ? 0.32f : 0.22f, -1.0f);
                push_sdf_circle(sx, sy, pinned ? 12.0f : 9.5f, cc[0], cc[1], cc[2], pinned ? 0.85f : 0.55f, 0.82f);
                push_sdf_circle(sx, sy, pinned ? 6.8f : 5.8f,
                                std::min(1.0f, cc[0] + 0.15f), std::min(1.0f, cc[1] + 0.15f), std::min(1.0f, cc[2] + 0.15f),
                                0.98f, 0.0f);
                push_sdf_circle(sx, sy, 2.8f, 0.98f, 0.99f, 1.0f, 0.92f, 0.0f);

                // Floating dark-glass badge cleanly offset so it stays inside canvas
                char bbuf[64];
                std::snprintf(bbuf, sizeof(bbuf), "%s · %.0fHz", pr.id.c_str(), pr.f0_hz);
                const float bw = 112.0f, bh = 20.0f;
                float bx = (sx > mapCX + mapSX * 0.55f) ? (sx - bw - 12.0f) : (sx + 12.0f);
                float by = std::clamp(sy - 10.0f, 54.0f, H - 116.0f);
                bx = std::clamp(bx, mapX0 + 10.0f, W - bw - 10.0f);
                floatingBadges.push_back({bx, by, bw, bh, cc[0], cc[1], cc[2], bbuf, pinned});
            } else {
                push_sdf_circle(sx, sy, 9.0f, cc[0], cc[1], cc[2], 0.12f, -1.0f);
                push_sdf_circle(sx, sy, 4.4f, cc[0] * 0.82f, cc[1] * 0.82f, cc[2] * 0.82f, 0.72f, 0.0f);
            }
        }

        // Draw floating glass badges in overlay layer so they sit cleanly above stars
        for (const auto& b : floatingBadges) {
            append_rrect(overlayRRects, W, H, b.x, b.y, b.w, b.h, 5.0f,
                         0.065f, 0.075f, 0.105f, 0.92f,
                         b.r, b.g, b.b, b.isPinned ? 0.72f : 0.45f, 1.0f, 0.30f);
            append_sdf_circle(overlaySdfs, W, H, b.x + 9.0f, b.y + b.h * 0.5f, 3.0f, b.r, b.g, b.b, 1.0f, 0.0f);
        }

        // Bottom-Center Floating Glass Action Dock: [● ● ● ● 4 PINNED] [MORPH 4 VOICES ->] [+ WAV]
        const float dockW = 340.0f, dockH = 42.0f;
        const float dockX = mapCX - dockW * 0.5f;
        const float dockY = H - 86.0f;
        append_rrect(overlayRRects, W, H, dockX, dockY, dockW, dockH, 10.0f,
                     0.072f, 0.082f, 0.112f, 0.94f,
                     0.26f, 0.34f, 0.46f, 0.80f, 1.0f, 0.45f);
        // Pinned voice color dots inside dock
        for (size_t k = 0; k < std::min<size_t>(_pinnedVoices.size(), 6); ++k) {
            int pidx = _pinnedVoices[k];
            auto cc = (pidx >= 0 && static_cast<size_t>(pidx) < presets.size())
                ? kuseu::diffsinger::TimbrePresetCurve::cluster_color(presets[static_cast<size_t>(pidx)].cluster_id)
                : std::array<float, 3>{0.26f, 0.88f, 0.98f};
            append_sdf_circle(overlaySdfs, W, H, dockX + 18.0f + k * 12.0f, dockY + 21.0f, 4.0f, cc[0], cc[1], cc[2], 0.98f, 0.0f);
        }
        // Primary Cyan CTA: MORPH N VOICES ->
        float hbMorph = hover_boost(dockX + 128.0f, dockY + 7.0f, 138.0f, 28.0f);
        append_rrect(overlayRRects, W, H, dockX + 128.0f, dockY + 7.0f, 138.0f, 28.0f, 6.0f,
                     0.105f + hbMorph, 0.275f + hbMorph, 0.405f + hbMorph, 1.0f,
                     0.26f, 0.84f, 0.98f, 0.90f, 1.0f, 0.65f);
        // Secondary button: + WAV
        float hbWav = hover_boost(dockX + 272.0f, dockY + 7.0f, 60.0f, 28.0f);
        append_rrect(overlayRRects, W, H, dockX + 272.0f, dockY + 7.0f, 60.0f, 28.0f, 6.0f,
                     0.095f + hbWav, 0.110f + hbWav, 0.148f + hbWav, 0.96f,
                     0.30f + hbWav, 0.36f + hbWav, 0.48f + hbWav, 0.72f, 1.0f, 0.35f);
    } else {
        // ---- STAGE FOCUS MORPH MODE ----
        // Subtle Polar Coordinate Compass behind constellation curves
        const float compassR = std::min(canvasSX, canvasSY);
        push_sdf_circle(stageCX, stageCY, compassR * 0.38f, 0.46f, 0.58f, 0.78f, 0.085f, 0.986f);
        push_sdf_circle(stageCX, stageCY, compassR * 0.74f, 0.46f, 0.58f, 0.78f, 0.070f, 0.991f);
        push_sdf_circle(stageCX, stageCY, compassR * 1.08f, 0.46f, 0.58f, 0.78f, 0.055f, 0.994f);
        push_seg(stageCX - compassR * 1.12f, stageCY, stageCX + compassR * 1.12f, stageCY, 0.8f, 0.38f, 0.48f, 0.64f, 0.11f);
        push_seg(stageCX, stageCY - compassR * 1.06f, stageCX, stageCY + compassR * 1.06f, 0.8f, 0.38f, 0.48f, 0.64f, 0.11f);

        float nx = std::clamp((_timbreCursorX - 0.50f) / 0.34f, -1.0f, 1.0f);
        float ny = std::clamp((_timbreCursorY - 0.50f) / 0.34f, -1.0f, 1.0f);
        const float mx = stageCX + nx * canvasSX;
        const float my = stageCY + ny * canvasSY;

        struct Node { float x, y, r, g, b, lit; int arc; };
        std::vector<Node> nodes;
        if (_timbreEngine.loaded()) {
            if (_pinnedVoices.empty()) _pinnedVoices = _timbreEngine.default_pinned_indices(4);
            _lastMorph = _timbreEngine.eval_morph_pinned(nx, ny, _pinnedVoices, 0.58f, _shadowSubtract ? 0.50f : 0.0f);
            for (const auto& ev : _lastMorph.nodes) {
                nodes.push_back({
                    stageCX + ev.x * canvasSX,
                    stageCY + ev.y * canvasSY,
                    ev.r, ev.g, ev.b, ev.lit_factor, ev.preset_idx
                });
            }
        }

        // Luminous circular Light-Zone boundary ring around cursor
        const float lightRadPx = 0.58f * std::min(canvasSX, canvasSY);
        if (_shadowSubtract) {
            push_sdf_circle(mx, my, lightRadPx, 0.34f, 0.68f, 0.94f, 0.055f, -1.0f);
            push_sdf_circle(mx, my, lightRadPx + 3.0f, 0.38f, 0.74f, 0.98f, 0.10f, 0.960f);
            push_sdf_circle(mx, my, lightRadPx, 0.48f, 0.78f, 0.98f, 0.26f, 0.988f);
        }

        // Constellation spine lines
        for (size_t i = 1; i < nodes.size(); ++i) {
            if (nodes[i].arc == nodes[i - 1].arc) {
                const bool isHov = (nodes[i].arc == _hoveredPresetIdx);
                float lAvg = 0.5f * (std::max(0.0f, nodes[i].lit) + std::max(0.0f, nodes[i - 1].lit));
                float alpha = (isHov ? 0.38f : 0.18f) + 0.56f * lAvg;
                push_seg(nodes[i - 1].x, nodes[i - 1].y, nodes[i].x, nodes[i].y, isHov ? 2.2f : 1.5f,
                         nodes[i].r, nodes[i].g, nodes[i].b, alpha);
            }
        }

        // Gravity spokes (Lit additive + Shadow subtractive)
        for (size_t i = 0; i < nodes.size(); ++i) {
            if (nodes[i].lit > 0.08f) {
                float sa = std::clamp(nodes[i].lit * 0.58f, 0.08f, 0.54f);
                push_seg(mx, my, nodes[i].x, nodes[i].y, 1.25f, nodes[i].r, nodes[i].g, nodes[i].b, sa);
            } else if (nodes[i].lit < -0.22f) {
                float sa = std::clamp((-nodes[i].lit - 0.20f) * 0.65f, 0.04f, 0.26f);
                push_seg(mx, my, nodes[i].x, nodes[i].y, 0.85f, 0.78f, 0.36f, 0.52f, sa);
            }
        }

        // Dual-layer SDF bloom constellation dots
        for (size_t i = 0; i < nodes.size(); ++i) {
            const bool isLit = (nodes[i].lit > 0.0f);
            const float act = isLit ? std::clamp(nodes[i].lit * 1.25f, 0.35f, 1.0f) : 0.20f;
            const float rad = isLit ? (6.0f + 2.0f * act) : 5.0f;
            if (isLit) {
                push_sdf_circle(nodes[i].x, nodes[i].y, rad * 2.40f, nodes[i].r, nodes[i].g, nodes[i].b, 0.22f * act, -1.0f);
                push_sdf_circle(nodes[i].x, nodes[i].y, rad * 1.45f, nodes[i].r, nodes[i].g, nodes[i].b, 0.38f * act, -1.0f);
            }
            float dim = isLit ? (0.58f + 0.42f * act) : 0.36f;
            push_sdf_circle(nodes[i].x, nodes[i].y, rad,
                            std::min(1.0f, nodes[i].r * dim + (isLit ? 0.10f * act : 0.0f)),
                            std::min(1.0f, nodes[i].g * dim + (isLit ? 0.10f * act : 0.0f)),
                            std::min(1.0f, nodes[i].b * dim + (isLit ? 0.10f * act : 0.0f)),
                            isLit ? (0.72f + 0.28f * act) : 0.42f, 0.0f);
            if (isLit) {
                push_sdf_circle(nodes[i].x, nodes[i].y, rad * 0.46f,
                                std::min(1.0f, nodes[i].r + 0.32f),
                                std::min(1.0f, nodes[i].g + 0.32f),
                                std::min(1.0f, nodes[i].b + 0.32f),
                                0.52f * act, 0.0f);
            } else if (nodes[i].lit < -0.06f) {
                push_sdf_circle(nodes[i].x, nodes[i].y, rad + 2.2f, 0.76f, 0.36f, 0.50f, 0.38f, 0.78f);
            }
        }

        // Hovered curve floating dark-glass badge
        if (_hoveredPresetIdx >= 0 && static_cast<size_t>(_hoveredPresetIdx) < _timbreEngine.presets().size()) {
            const auto& hp = _timbreEngine.presets()[static_cast<size_t>(_hoveredPresetIdx)];
            char hbuf[80];
            std::snprintf(hbuf, sizeof(hbuf), "%s · %c · %.0fHz · %s",
                          hp.id.c_str(), hp.gender, hp.f0_hz,
                          kuseu::diffsinger::TimbrePresetCurve::cluster_short_name(hp.cluster_id));
            const float bw = 178.0f, bh = 22.0f;
            float bx = std::clamp(static_cast<float>(_hoverPt.x) + 14.0f, stageCX - canvasSX, W - bw - 14.0f);
            float by = std::clamp(static_cast<float>(_hoverPt.y) - 28.0f, 54.0f, H - 62.0f);
            floatingBadges.push_back({bx, by, bw, bh, hp.color[0], hp.color[1], hp.color[2], hbuf, true});
            append_rrect(overlayRRects, W, H, bx, by, bw, bh, 5.0f,
                         0.065f, 0.075f, 0.105f, 0.94f,
                         hp.color[0], hp.color[1], hp.color[2], 0.76f, 1.0f, 0.35f);
            append_sdf_circle(overlaySdfs, W, H, bx + 10.0f, by + bh * 0.5f, 3.2f, hp.color[0], hp.color[1], hp.color[2], 1.0f, 0.0f);
        }

        // Glowing Directional Multi-Color Morph Cursor
        push_sdf_circle(mx, my, 42.0f, 0.36f, 0.74f, 0.98f, 0.24f, -1.0f);
        constexpr int kRingSegs = 24;
        const float rMid = 20.5f;
        for (int s = 0; s < kRingSegs; ++s) {
            float a0 = static_cast<float>(s) / kRingSegs * 6.2831853f;
            float a1 = static_cast<float>(s + 1) / kRingSegs * 6.2831853f;
            float am = 0.5f * (a0 + a1);
            float dirX = std::cos(am), dirY = std::sin(am);
            float cr = 0.25f, cg = 0.45f, cb = 0.65f, csum = 0.15f;
            for (size_t i = 0; i < nodes.size(); ++i) {
                if (nodes[i].lit <= 0.05f) continue;
                float dx = nodes[i].x - mx, dy = nodes[i].y - my;
                float dl = std::max(1.0f, std::hypot(dx, dy));
                float align = std::max(0.0f, (dx / dl) * dirX + (dy / dl) * dirY);
                float kw = nodes[i].lit * (0.25f + align * align * 2.4f);
                cr += nodes[i].r * kw; cg += nodes[i].g * kw; cb += nodes[i].b * kw; csum += kw;
            }
            push_seg(mx + std::cos(a0) * rMid, my + std::sin(a0) * rMid,
                     mx + std::cos(a1) * rMid, my + std::sin(a1) * rMid,
                     4.2f, cr / csum, cg / csum, cb / csum, 0.96f);
        }
        push_sdf_circle(mx, my, 17.5f, 0.10f, 0.12f, 0.16f, 0.96f, 0.0f);
        push_sdf_circle(mx, my, 6.2f, 0.94f, 0.96f, 1.0f, 0.98f, 0.0f);

        // Dual Etched Vertical Micro-Faders: PITCH (emerald) & FORMANT (ice-cyan bipolar)
        auto draw_etched_fader = [&](float fx, float valNorm, float fr, float fg, float fb, bool bipolar) {
            // Recessed groove
            push_rrect(fx - 2.0f, sy0, 4.0f, sy1 - sy0, 2.0f,
                       0.040f, 0.046f, 0.064f, 0.96f,
                       0.22f, 0.26f, 0.34f, 0.55f, 0.8f, 0.0f);
            // 9 etched horizontal tick marks (longer center detent)
            for (int t = 0; t <= 8; ++t) {
                float ty = sy0 + (sy1 - sy0) * (static_cast<float>(t) / 8.0f);
                bool center = (t == 4);
                float tw = center ? 6.0f : 3.5f;
                push_seg(fx - 5.0f - tw, ty, fx - 5.0f, ty, center ? 1.2f : 0.8f, 0.45f, 0.52f, 0.64f, center ? 0.68f : 0.34f);
                push_seg(fx + 5.0f, ty, fx + 5.0f + tw, ty, center ? 1.2f : 0.8f, 0.45f, 0.52f, 0.64f, center ? 0.68f : 0.34f);
            }
            const float ky = sy1 - std::clamp(valNorm, 0.0f, 1.0f) * (sy1 - sy0);
            const float cy = 0.5f * (sy0 + sy1);
            if (bipolar) {
                push_seg(fx, std::min(cy, ky), fx, std::max(cy, ky), 2.8f, fr, fg, fb, 0.95f);
            } else {
                push_seg(fx, ky, fx, sy1, 2.8f, fr, fg, fb, 0.95f);
            }
            // Precision machined circular thumb with luminous rim
            push_sdf_circle(fx, ky, 8.2f, 0.11f, 0.13f, 0.17f, 1.0f, 0.0f);
            push_sdf_circle(fx, ky, 8.6f, fr, fg, fb, 0.92f, 0.74f);
            push_sdf_circle(fx, ky, 2.6f, 0.95f, 0.98f, 1.0f, 0.90f, 0.0f);
        };
        draw_etched_fader(fpX, _macros[3], 0.22f, 0.86f, 0.56f, false);       // PITCH (emerald)
        draw_etched_fader(ffX, _formantShiftNorm, 0.24f, 0.82f, 0.98f, true); // FORMANT (ice-cyan bipolar)

        // SHADOW - LED Indicator Pill under dual faders
        float hbShd = hover_boost(shdX, shdY, 86.0f, 24.0f);
        push_rrect(shdX, shdY, 86.0f, 24.0f, 5.0f,
                   0.082f + hbShd, 0.090f + hbShd, 0.118f + hbShd, 0.94f,
                   (_shadowSubtract ? 0.90f : 0.28f) + hbShd, (_shadowSubtract ? 0.42f : 0.32f) + hbShd, (_shadowSubtract ? 0.58f : 0.40f) + hbShd,
                   _shadowSubtract ? 0.78f : 0.58f, 1.0f, 0.35f);
        push_led(shdX + 12.0f, shdY + 12.0f, 3.0f, 0.92f, 0.42f, 0.58f, _shadowSubtract);

        // Bottom-Right Mini Vocal Spectrum Pulse Bars (14 bars driven by _meterL/_meterR + crisp harmonic silhouette)
        const float spX = W - 118.0f;
        const float spBaseY = H - 40.0f;
        const float spMaxH = 28.0f;
        const float liveAmp = std::max(_meterL, _meterR);
        static constexpr float kHarmonicProfile[14] = {
            0.24f, 0.46f, 0.78f, 0.92f, 0.64f, 0.86f, 0.72f, 0.52f, 0.68f, 0.48f, 0.38f, 0.30f, 0.22f, 0.16f
        };
        for (int b = 0; b < 14; ++b) {
            float lvl = (liveAmp > 0.02f)
                ? std::clamp(kHarmonicProfile[b] * (0.30f + liveAmp * 0.95f), 0.12f, 1.0f)
                : (kHarmonicProfile[b] * 0.48f);
            float bh = std::max(3.0f, lvl * spMaxH);
            float bx = spX + b * 7.0f;
            float t = static_cast<float>(b) / 13.0f;
            push_rrect(bx, spBaseY - bh, 4.2f, bh, 2.0f,
                       0.20f + 0.08f * t, 0.78f + 0.12f * (1.0f - t), 0.98f - 0.34f * t,
                       liveAmp > 0.02f ? 0.86f : 0.42f,
                       0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.25f);
        }
    }

    // =========================================================================
    // 2. COLLAPSIBLE LEFT VOICE LIBRARY DRAWER (x = 0..248, y = 46..H-32)
    // =========================================================================
    std::vector<int> drawerFiltered;
    if (_showVoiceDrawer) {
        drawerFiltered = [self drawerFilteredPresets];
        const float dW = 248.0f;
        const float dTop = 46.0f;
        const float dH = H - 78.0f;
        // Frosted dark-obsidian drawer backdrop
        append_rrect(overlayRRects, W, H, 0.0f, dTop, dW, dH, 0.0f,
                     0.068f, 0.076f, 0.102f, 0.96f,
                     0.24f, 0.30f, 0.40f, 0.65f, 1.0f, 0.0f);

        // Top action row: [+ IMPORT WAV] (10..116), [+ PALETTE] (122..210), [<] (216..238)
        float hbImp = hover_boost(10.0f, 54.0f, 106.0f, 26.0f);
        append_rrect(overlayRRects, W, H, 10.0f, 54.0f, 106.0f, 26.0f, 5.0f,
                     0.095f + hbImp, 0.215f + hbImp, 0.320f + hbImp, 0.98f,
                     0.26f, 0.80f, 0.98f, 0.78f, 1.0f, 0.45f);
        float hbPalD = hover_boost(122.0f, 54.0f, 88.0f, 26.0f);
        append_rrect(overlayRRects, W, H, 122.0f, 54.0f, 88.0f, 26.0f, 5.0f,
                     0.100f + hbPalD, 0.105f + hbPalD, 0.140f + hbPalD, 0.96f,
                     (_showPalette ? 0.96f : 0.34f), (_showPalette ? 0.64f : 0.38f), (_showPalette ? 0.12f : 0.48f),
                     0.75f, 1.0f, 0.35f);
        float hbCol = hover_boost(216.0f, 54.0f, 22.0f, 26.0f);
        append_rrect(overlayRRects, W, H, 216.0f, 54.0f, 22.0f, 26.0f, 5.0f,
                     0.090f + hbCol, 0.100f + hbCol, 0.132f + hbCol, 0.96f,
                     0.28f, 0.33f, 0.42f, 0.65f, 1.0f, 0.25f);

        // Cluster filter chips row (y = 88..110): ALL, BRI, BELT, BRTH, DEEP
        for (int c = 0; c < 5; ++c) {
            int cid = (c == 0) ? -1 : (c - 1);
            bool active = (_drawerClusterFilter == cid);
            float cx = 10.0f + c * 46.0f;
            float hbC = hover_boost(cx, 88.0f, 42.0f, 22.0f);
            auto cc = (cid >= 0) ? kuseu::diffsinger::TimbrePresetCurve::cluster_color(cid)
                                 : std::array<float, 3>{0.26f, 0.84f, 0.98f};
            append_rrect(overlayRRects, W, H, cx, 88.0f, 42.0f, 22.0f, 4.5f,
                         active ? (cc[0] * 0.22f + 0.04f) : (0.085f + hbC),
                         active ? (cc[1] * 0.22f + 0.04f) : (0.095f + hbC),
                         active ? (cc[2] * 0.22f + 0.04f) : (0.125f + hbC), 0.96f,
                         active ? cc[0] : 0.24f, active ? cc[1] : 0.28f, active ? cc[2] : 0.36f,
                         active ? 0.82f : 0.55f, 1.0f, active ? 0.40f : 0.15f);
        }

        // Scrollable Voice Cards (y = 118 .. H - 38)
        const auto& presets = _timbreEngine.presets();
        const float listTop = 118.0f;
        const float listBot = H - 38.0f;
        const float cardH = 44.0f, cardGap = 5.0f;
        for (size_t row = 0; row < drawerFiltered.size(); ++row) {
            float cy = listTop + static_cast<float>(row) * (cardH + cardGap) - _drawerScrollY;
            if (cy < listTop - 2.0f || cy + cardH > listBot) continue;
            int pidx = drawerFiltered[row];
            const auto& pr = presets[static_cast<size_t>(pidx)];
            const bool pinned = [self isPresetPinned:pidx];
            auto cc = kuseu::diffsinger::TimbrePresetCurve::cluster_color(pr.cluster_id);
            float hbCard = hover_boost(10.0f, cy, 228.0f, cardH);

            append_rrect(overlayRRects, W, H, 10.0f, cy, 228.0f, cardH, 6.0f,
                         pinned ? (0.085f + cc[0] * 0.08f + hbCard) : (0.082f + hbCard),
                         pinned ? (0.098f + cc[1] * 0.08f + hbCard) : (0.092f + hbCard),
                         pinned ? (0.132f + cc[2] * 0.08f + hbCard) : (0.120f + hbCard), 0.96f,
                         pinned ? cc[0] : 0.22f, pinned ? cc[1] : 0.26f, pinned ? cc[2] : 0.34f,
                         pinned ? 0.78f : 0.50f, 1.0f, pinned ? 0.35f : 0.15f);

            // Left glowing color LED
            append_sdf_circle(overlaySdfs, W, H, 22.0f, cy + 16.0f, 4.0f, cc[0], cc[1], cc[2], pinned ? 1.0f : 0.65f, 0.0f);

            // Miniature 28x16px real PCA curve sparkline (x = 152..182, y = cy+14..cy+30)
            if (pr.nodes.size() >= 2) {
                const float spx0 = 152.0f, spy0 = cy + 12.0f, spw = 30.0f, sph = 20.0f;
                float minX = 1e9f, maxX = -1e9f, minY = 1e9f, maxY = -1e9f;
                for (const auto& nd : pr.nodes) {
                    minX = std::min(minX, nd.x); maxX = std::max(maxX, nd.x);
                    minY = std::min(minY, nd.y); maxY = std::max(maxY, nd.y);
                }
                float rx = std::max(0.08f, maxX - minX);
                float ry = std::max(0.08f, maxY - minY);
                for (size_t k = 1; k < pr.nodes.size(); ++k) {
                    float ax = spx0 + ((pr.nodes[k - 1].x - minX) / rx) * spw;
                    float ay = spy0 + ((pr.nodes[k - 1].y - minY) / ry) * sph;
                    float bx = spx0 + ((pr.nodes[k].x - minX) / rx) * spw;
                    float by = spy0 + ((pr.nodes[k].y - minY) / ry) * sph;
                    float dx = bx - ax, dy = by - ay;
                    float len = std::max(0.001f, std::hypot(dx, dy));
                    float nxv = -dy / len * 0.85f, nyv = dx / len * 0.85f;
                    float alpha = pinned ? 0.90f : 0.48f;
                    overlayVerts.push_back({to_ndc_x(ax + nxv), to_ndc_y(ay + nyv), cc[0], cc[1], cc[2], alpha});
                    overlayVerts.push_back({to_ndc_x(bx + nxv), to_ndc_y(by + nyv), cc[0], cc[1], cc[2], alpha});
                    overlayVerts.push_back({to_ndc_x(ax - nxv), to_ndc_y(ay - nyv), cc[0], cc[1], cc[2], alpha});
                    overlayVerts.push_back({to_ndc_x(bx + nxv), to_ndc_y(by + nyv), cc[0], cc[1], cc[2], alpha});
                    overlayVerts.push_back({to_ndc_x(bx - nxv), to_ndc_y(by - nyv), cc[0], cc[1], cc[2], alpha});
                    overlayVerts.push_back({to_ndc_x(ax - nxv), to_ndc_y(ay - nyv), cc[0], cc[1], cc[2], alpha});
                }
            }

            // Right PIN badge pill (x = 192..230, y = cy+11..cy+33)
            append_rrect(overlayRRects, W, H, 192.0f, cy + 11.0f, 38.0f, 22.0f, 4.5f,
                         pinned ? 0.11f : 0.065f, pinned ? 0.24f : 0.072f, pinned ? 0.34f : 0.095f, 0.96f,
                         pinned ? cc[0] : 0.28f, pinned ? cc[1] : 0.32f, pinned ? cc[2] : 0.42f,
                         pinned ? 0.85f : 0.55f, 1.0f, pinned ? 0.45f : 0.10f);
        }
    }

    // =========================================================================
    // 3. TOP HEADER BAR (0..46px) & BOTTOM TELEMETRY BAR (H-32..H)
    // =========================================================================
    push_rect(0.0f, 0.0f, W, 46.0f, 0.068f, 0.075f, 0.098f, 0.94f);
    push_rect(0.0f, 0.0f, W, 1.0f, 0.20f, 0.23f, 0.30f, 0.45f);
    push_rect(0.0f, 45.0f, W, 1.0f, 0.22f, 0.26f, 0.35f, 0.58f);
    push_rect(0.0f, H - 32.0f, W, 32.0f, 0.062f, 0.068f, 0.090f, 0.84f);
    push_rect(0.0f, H - 32.0f, W, 1.0f, 0.22f, 0.26f, 0.35f, 0.48f);

    // 4. Unified Pro-Audio Header Pills:
    //    [● VOICES N/40] [MAP (40) | STAGE] [STUDIO | TIMBRE] [● PALETTE] [QUALITY] [● REALTIME]
    {
        // VOICES N/40 Drawer Toggle Pill (x = 122..234)
        float hb = hover_boost(122.0f, 10.0f, 112.0f, 26.0f);
        push_rrect(122.0f, 10.0f, 112.0f, 26.0f, 5.0f,
                   0.082f + hb, 0.090f + hb, 0.118f + hb, 0.96f,
                   (_showVoiceDrawer ? 0.26f : 0.28f) + hb, (_showVoiceDrawer ? 0.84f : 0.34f) + hb, (_showVoiceDrawer ? 0.98f : 0.44f) + hb,
                   _showVoiceDrawer ? 0.86f : 0.68f, 1.0f, 0.35f);
        push_led(134.0f, 23.0f, 3.0f, 0.26f, 0.84f, 0.98f, _showVoiceDrawer);

        // Segmented Sub-mode Control Pill: [MAP (40) | STAGE] (x = 244..382)
        push_rrect(244.0f, 10.0f, 138.0f, 26.0f, 6.0f,
                   0.052f, 0.058f, 0.078f, 0.98f,
                   0.20f, 0.24f, 0.32f, 0.85f, 1.0f, 0.0f);
        if (_timbreSubMode == 1) {
            float hbM = hover_boost(246.5f, 12.5f, 66.5f, 21.0f);
            push_rrect(246.5f, 12.5f, 66.5f, 21.0f, 4.5f,
                       0.105f + hbM, 0.255f + hbM, 0.370f + hbM, 1.0f,
                       0.26f, 0.84f, 0.98f, 0.88f, 1.0f, 0.65f);
        } else {
            float hbS = hover_boost(313.0f, 12.5f, 66.5f, 21.0f);
            push_rrect(313.0f, 12.5f, 66.5f, 21.0f, 4.5f,
                       0.105f + hbS, 0.255f + hbS, 0.370f + hbS, 1.0f,
                       0.26f, 0.84f, 0.98f, 0.88f, 1.0f, 0.65f);
        }

        // Global Segmented Control Pill: [STUDIO | TIMBRE] (x = 460..576)
        if (W >= 920.0f) {
            push_rrect(460.0f, 10.0f, 116.0f, 26.0f, 6.0f,
                       0.055f, 0.060f, 0.080f, 0.96f,
                       0.20f, 0.23f, 0.30f, 0.85f, 1.0f, 0.0f);
            float hbSt = hover_boost(462.5f, 12.5f, 55.5f, 21.0f);
            if (hbSt > 0.0f) {
                push_rrect(462.5f, 12.5f, 55.5f, 21.0f, 4.5f,
                           0.09f + hbSt, 0.10f + hbSt, 0.13f + hbSt, 0.85f,
                           0.32f, 0.36f, 0.46f, 0.55f, 1.0f, 0.20f);
            }
            float hbTm = hover_boost(518.0f, 12.5f, 55.5f, 21.0f);
            push_rrect(518.0f, 12.5f, 55.5f, 21.0f, 4.5f,
                       0.105f + hbTm, 0.255f + hbTm, 0.370f + hbTm, 1.0f,
                       0.220f, 0.741f, 0.973f, 0.88f, 1.0f, 0.65f);

            // PALETTE LED Indicator Pill (x = 590..678)
            float hbPal = hover_boost(590.0f, 10.0f, 88.0f, 26.0f);
            push_rrect(590.0f, 10.0f, 88.0f, 26.0f, 5.0f,
                       0.082f + hbPal, 0.090f + hbPal, 0.118f + hbPal, 0.94f,
                       (_showPalette ? 0.961f : 0.28f) + hbPal, (_showPalette ? 0.620f : 0.32f) + hbPal, (_showPalette ? 0.043f : 0.40f) + hbPal,
                       _showPalette ? 0.82f : 0.65f, 1.0f, 0.35f);
            push_led(603.0f, 23.0f, 3.0f, 0.961f, 0.620f, 0.043f, _showPalette);
        }

        // Quality/Latency selector subtle pill
        hb = hover_boost(W - 228.0f, 10.0f, 114.0f, 26.0f);
        push_rrect(W - 228.0f, 10.0f, 114.0f, 26.0f, 5.0f,
                   0.072f + hb, 0.080f + hb, 0.104f + hb, 0.86f,
                   0.24f + hb, 0.28f + hb, 0.36f + hb, 0.62f, 1.0f, 0.25f);

        // REALTIME LED Indicator Pill
        hb = hover_boost(W - 106.0f, 10.0f, 92.0f, 26.0f);
        push_rrect(W - 106.0f, 10.0f, 92.0f, 26.0f, 5.0f,
                   0.082f + hb, 0.090f + hb, 0.118f + hb, 0.94f,
                   (_realtimeMode ? 0.063f : 0.28f) + hb, (_realtimeMode ? 0.725f : 0.32f) + hb, (_realtimeMode ? 0.506f : 0.40f) + hb,
                   _realtimeMode ? 0.78f : 0.60f, 1.0f, 0.35f);
        push_led(W - 93.0f, 23.0f, 3.2f, 0.063f, 0.725f, 0.506f, _realtimeMode);
    }

    // 5. Optional Floating Vocoflex-style Voice Palette + 16-char Voice Code (COPY & PASTE)
    if (_showPalette && _timbreSubMode == 0) {
        const float px = W - 248.0f, py = 58.0f, pw = 228.0f, ph = 276.0f;
        append_rrect(overlayRRects, W, H, px, py, pw, ph, 8.0f,
                     0.075f, 0.084f, 0.112f, 0.96f,
                     0.30f, 0.36f, 0.46f, 0.80f, 1.0f, 0.45f);

        // 2D Gender (X) x Weight (Y) Gradient Color Pad
        const float gx = px + 14.0f, gy = py + 34.0f, gw = 200.0f, gh = 130.0f;
        constexpr int kCols = 16, kRows = 10;
        for (int r = 0; r < kRows; ++r) {
            for (int c = 0; c < kCols; ++c) {
                float fx = (c + 0.5f) / kCols;
                float fy = (r + 0.5f) / kRows;
                float cr = 0.20f + 0.68f * fx;
                float cg = 0.32f + 0.36f * (1.0f - std::fabs(fx - 0.5f) * 1.4f) + 0.16f * (1.0f - fy);
                float cb = 0.84f - 0.50f * fx + 0.10f * (1.0f - fy);
                push_overlay_rect(gx + c * (gw / kCols), gy + r * (gh / kRows),
                                  gw / kCols + 0.5f, gh / kRows + 0.5f, cr * 0.72f, cg * 0.72f, cb * 0.72f, 0.94f);
            }
        }
        append_rrect(overlayRRects, W, H, gx - 1.0f, gy - 1.0f, gw + 2.0f, gh + 2.0f, 3.0f,
                     0.0f, 0.0f, 0.0f, 0.0f,
                     0.42f, 0.50f, 0.62f, 0.65f, 1.0f, 0.0f);
        float rx = gx + (_paletteParams.gender * 0.5f + 0.5f) * gw;
        float ry = gy + (1.0f - (_paletteParams.weight * 0.5f + 0.5f)) * gh;
        append_sdf_circle(overlaySdfs, W, H, rx, ry, 7.5f, 0.98f, 0.98f, 1.0f, 0.96f, 0.62f);

        // Horizontal Hue Spectrum Bar
        const float hx = px + 14.0f, hy = py + 184.0f, hw = 200.0f, hh = 13.0f;
        constexpr int kHueSegs = 24;
        for (int i = 0; i < kHueSegs; ++i) {
            float h6 = (static_cast<float>(i) / kHueSegs) * 6.0f;
            float hr = std::clamp(std::fabs(h6 - 3.0f) - 1.0f, 0.0f, 1.0f);
            float hg = std::clamp(2.0f - std::fabs(h6 - 2.0f), 0.0f, 1.0f);
            float hb = std::clamp(2.0f - std::fabs(h6 - 4.0f), 0.0f, 1.0f);
            push_overlay_rect(hx + i * (hw / kHueSegs), hy, hw / kHueSegs + 0.5f, hh,
                              0.25f + 0.70f * hr, 0.25f + 0.70f * hg, 0.25f + 0.70f * hb, 0.94f);
        }
        float hKnobX = hx + _paletteParams.hue * hw;
        append_sdf_circle(overlaySdfs, W, H, hKnobX, hy + hh * 0.5f, 8.0f, 0.98f, 0.98f, 1.0f, 0.98f, 0.55f);

        // Shareable Voice Code Readout Box (y = py+216..py+238)
        append_rrect(overlayRRects, W, H, px + 14.0f, py + 216.0f, 200.0f, 22.0f, 4.5f,
                     0.048f, 0.055f, 0.076f, 1.0f,
                     0.220f, 0.741f, 0.973f, 0.58f, 1.0f, 0.15f);

        // Separate COPY and PASTE micro-buttons (y = py+244..py+266)
        float hbCopy = hover_boost(px + 14.0f, py + 244.0f, 96.0f, 22.0f);
        append_rrect(overlayRRects, W, H, px + 14.0f, py + 244.0f, 96.0f, 22.0f, 4.5f,
                     0.095f + hbCopy, 0.205f + hbCopy, 0.305f + hbCopy, 0.98f,
                     0.26f, 0.80f, 0.98f, 0.78f, 1.0f, 0.40f);
        float hbPaste = hover_boost(px + 118.0f, py + 244.0f, 96.0f, 22.0f);
        append_rrect(overlayRRects, W, H, px + 118.0f, py + 244.0f, 96.0f, 22.0f, 4.5f,
                     0.088f + hbPaste, 0.100f + hbPaste, 0.135f + hbPaste, 0.98f,
                     0.34f + hbPaste, 0.40f + hbPaste, 0.52f + hbPaste, 0.72f, 1.0f, 0.30f);
    }

    _lastVerts = std::move(verts);
    _lastMidVerts.clear();
    _lastRRectVerts = std::move(rrects);
    _lastSdfVerts = std::move(sdfs);
    _lastOverlayRRectVerts = std::move(overlayRRects);
    _lastOverlayVerts = std::move(overlayVerts);
    _lastOverlaySdfVerts = std::move(overlaySdfs);

    [self syncMetalDrawableSize];
    id<CAMetalDrawable> drawable = [_metalLayer nextDrawable];
    if (!drawable) return;

    MTLRenderPassDescriptor* rp = [MTLRenderPassDescriptor renderPassDescriptor];
    rp.colorAttachments[0].texture = drawable.texture;
    rp.colorAttachments[0].loadAction = MTLLoadActionClear;
    rp.colorAttachments[0].storeAction = MTLStoreActionStore;
    rp.colorAttachments[0].clearColor = MTLClearColorMake(0.055, 0.063, 0.082, 1.0);

    id<MTLCommandBuffer> cb = [_queue commandBuffer];
    id<MTLRenderCommandEncoder> enc = [cb renderCommandEncoderWithDescriptor:rp];
    [self encodeCurrentFrameToEncoder:enc];
    [enc endEncoding];
    [cb presentDrawable:drawable];
    [cb commit];

    // =========================================================================
    // 6. TYPOGRAPHY OVERLAY (Hero Wide + Condensed Rack + Tabular Monospace)
    // =========================================================================
    [CATransaction begin];
    [CATransaction setDisableActions:YES];
    _metalLayer.sublayers = nil;

    auto add_hero = [&](NSString* s, CGRect f, CGFloat sz, NSColor* col) {
        [self addLabel:s frame:f size:sz color:col role:FontRole::HeroWide align:NSTextAlignmentLeft kern:2.4];
    };
    auto add_cond = [&](NSString* s, CGRect f, CGFloat sz, NSColor* col, NSTextAlignment align = NSTextAlignmentCenter, BOOL bold = NO) {
        [self addLabel:s frame:f size:sz color:col role:(bold ? FontRole::CondensedBold : FontRole::Condensed) align:align kern:0.8];
    };
    auto add_mono = [&](NSString* s, CGRect f, CGFloat sz, NSColor* col, NSTextAlignment align = NSTextAlignmentLeft, BOOL bold = NO) {
        [self addLabel:s frame:f size:sz color:col role:(bold ? FontRole::TabularMonoBold : FontRole::TabularMono) align:align kern:0.0];
    };

    // Top Header Labels
    add_hero(@"KU-SEU", CGRectMake(18, 13, 102, 20), 13.5, [NSColor colorWithWhite:0.96 alpha:1.0]);
    const int nPinned = static_cast<int>(_pinnedVoices.size());
    const int nTotal = std::max(1, static_cast<int>(_timbreEngine.presets().size()));
    add_cond([NSString stringWithFormat:@"VOICES %d/%d", nPinned, nTotal],
             CGRectMake(141, 16.5, 90, 14), 9.5,
             _showVoiceDrawer ? [NSColor colorWithRed:0.42 green:0.90 blue:1.0 alpha:1.0]
                              : [NSColor colorWithWhite:0.84 alpha:1.0],
             NSTextAlignmentCenter, YES);

    add_cond([NSString stringWithFormat:@"MAP (%d)", nTotal],
             CGRectMake(246.5f, 16.5f, 66.5f, 14.0f), 9.5,
             _timbreSubMode == 1 ? [NSColor colorWithRed:0.86 green:0.96 blue:1.0 alpha:1.0]
                                 : [NSColor colorWithWhite:0.60 alpha:1.0],
             NSTextAlignmentCenter, _timbreSubMode == 1);
    add_cond(@"STAGE", CGRectMake(313.0f, 16.5f, 66.5f, 14.0f), 9.5,
             _timbreSubMode == 0 ? [NSColor colorWithRed:0.86 green:0.96 blue:1.0 alpha:1.0]
                                 : [NSColor colorWithWhite:0.60 alpha:1.0],
             NSTextAlignmentCenter, _timbreSubMode == 0);

    if (W >= 920.0f) {
        add_cond(@"STUDIO", CGRectMake(462.5f, 16.5f, 55.5f, 14.0f), 9.5,
                 [NSColor colorWithWhite:0.60 alpha:1.0], NSTextAlignmentCenter, NO);
        add_cond(@"TIMBRE", CGRectMake(518.0f, 16.5f, 55.5f, 14.0f), 9.5,
                 [NSColor colorWithRed:0.86 green:0.96 blue:1.0 alpha:1.0], NSTextAlignmentCenter, YES);
        add_cond(@"PALETTE", CGRectMake(610.0f, 16.5f, 64.0f, 14.0f), 9.5,
                 _showPalette ? [NSColor colorWithRed:0.98 green:0.74 blue:0.24 alpha:1.0]
                              : [NSColor colorWithWhite:0.76 alpha:1.0], NSTextAlignmentCenter, _showPalette);
    }

    NSArray<NSString*>* latLabels = @[@"ULTRA 2-STEP ▾", @"LOW LATENCY ▾", @"BALANCED MQ ▾", @"STUDIO HQ ▾"];
    add_cond(latLabels[_renderQuality % 4], CGRectMake(W - 228.0f, 16.5f, 114.0f, 14.0f), 9.5,
             [NSColor colorWithWhite:0.78 alpha:1.0], NSTextAlignmentCenter, NO);
    add_cond(_realtimeMode ? @"REALTIME" : @"OFFLINE", CGRectMake(W - 86.0f, 16.5f, 68.0f, 14.0f), 9.5,
             _realtimeMode ? [NSColor colorWithRed:0.26 green:0.92 blue:0.68 alpha:1.0]
                           : [NSColor colorWithWhite:0.62 alpha:1.0], NSTextAlignmentCenter, _realtimeMode);

    if (_timbreSubMode == 1) {
        // MAP (40) Quadrant Semantic Cluster Titles + Floating Badges + Dock Labels
        const float mapX0 = _showVoiceDrawer ? 248.0f : 0.0f;
        const float mapW = W - mapX0;
        const float mapCX = mapX0 + mapW * 0.50f;
        const float mapCY = 46.0f + (H - 78.0f) * 0.46f;
        add_cond([NSString stringWithFormat:@"WARM & BREATHY · %d", clusterCounts[2]],
                 CGRectMake(mapX0 + 22, 60, 170, 15), 10.0,
                 [NSColor colorWithRed:0.74 green:0.60 blue:1.0 alpha:0.86], NSTextAlignmentLeft, YES);
        add_cond([NSString stringWithFormat:@"BRIGHT & AIRY · %d", clusterCounts[0]],
                 CGRectMake(W - 192, 60, 170, 15), 10.0,
                 [NSColor colorWithRed:0.36 green:0.90 blue:1.0 alpha:0.86], NSTextAlignmentRight, YES);
        add_cond([NSString stringWithFormat:@"DEEP & RESONANT · %d", clusterCounts[3]],
                 CGRectMake(mapX0 + 22, H - 106, 170, 15), 10.0,
                 [NSColor colorWithRed:0.30 green:0.88 blue:0.68 alpha:0.86], NSTextAlignmentLeft, YES);
        add_cond([NSString stringWithFormat:@"BELT & POWER · %d", clusterCounts[1]],
                 CGRectMake(W - 192, H - 106, 170, 15), 10.0,
                 [NSColor colorWithRed:1.0 green:0.68 blue:0.34 alpha:0.86], NSTextAlignmentRight, YES);
        (void)mapCY;

        // Floating glass badge text for pinned / hovered stars
        for (const auto& b : floatingBadges) {
            add_mono([NSString stringWithUTF8String:b.text.c_str()],
                     CGRectMake(b.x + 17.0f, b.y + 3.5f, b.w - 20.0f, 13.0f), 8.8,
                     [NSColor colorWithWhite:0.92 alpha:0.96], NSTextAlignmentLeft, b.isPinned);
        }

        // Bottom-Center Dock Labels
        const float dockW = 340.0f;
        const float dockX = mapCX - dockW * 0.5f;
        const float dockY = H - 86.0f;
        add_cond([NSString stringWithFormat:@"%d PINNED", nPinned],
                 CGRectMake(dockX + 68.0f, dockY + 14.0f, 58.0f, 14.0f), 9.0,
                 [NSColor colorWithWhite:0.74 alpha:1.0], NSTextAlignmentRight, YES);
        add_cond([NSString stringWithFormat:@"MORPH %d VOICES →", nPinned],
                 CGRectMake(dockX + 128.0f, dockY + 14.0f, 138.0f, 14.0f), 9.5,
                 [NSColor colorWithRed:0.90 green:0.98 blue:1.0 alpha:1.0], NSTextAlignmentCenter, YES);
        add_cond(@"+ WAV", CGRectMake(dockX + 272.0f, dockY + 14.0f, 60.0f, 14.0f), 9.2,
                 [NSColor colorWithWhite:0.84 alpha:1.0], NSTextAlignmentCenter, YES);
    } else {
        // STAGE Mode Semantic Compass Edge Labels
        const float compassR = std::min(canvasSX, canvasSY);
        add_cond(@"BREATHY · AIRY", CGRectMake(stageCX - 64.0f, std::max(54.0f, stageCY - compassR * 1.12f - 16.0f), 128.0f, 13.0f),
                 8.5, [NSColor colorWithWhite:0.46 alpha:0.88], NSTextAlignmentCenter, YES);
        add_cond(@"BELT · CHEST", CGRectMake(stageCX - 64.0f, std::min(H - 50.0f, stageCY + compassR * 1.10f + 4.0f), 128.0f, 13.0f),
                 8.5, [NSColor colorWithWhite:0.46 alpha:0.88], NSTextAlignmentCenter, YES);
        add_cond(@"DEEP", CGRectMake(std::max(ffX + 22.0f, stageCX - compassR * 1.14f - 44.0f), stageCY - 7.0f, 40.0f, 13.0f),
                 8.5, [NSColor colorWithWhite:0.46 alpha:0.88], NSTextAlignmentRight, YES);
        add_cond(@"BRIGHT", CGRectMake(std::min(W - 56.0f, stageCX + compassR * 1.14f + 4.0f), stageCY - 7.0f, 48.0f, 13.0f),
                 8.5, [NSColor colorWithWhite:0.46 alpha:0.88], NSTextAlignmentLeft, YES);

        // Dual Fader Labels & Tabular Mono Readouts
        add_cond(@"PITCH", CGRectMake(fpX - 20.0f, sy0 - 20.0f, 40.0f, 13.0f), 8.5,
                 [NSColor colorWithRed:0.34 green:0.90 blue:0.64 alpha:0.88], NSTextAlignmentCenter, YES);
        add_mono([NSString stringWithFormat:@"%+.1f", (_macros[3] - 0.5f) * 24.0f],
                 CGRectMake(fpX - 22.0f, sy1 + 8.0f, 44.0f, 14.0f), 9.0,
                 [NSColor colorWithWhite:0.70 alpha:1.0], NSTextAlignmentCenter, NO);

        add_cond(@"FORMANT", CGRectMake(ffX - 24.0f, sy0 - 20.0f, 48.0f, 13.0f), 8.5,
                 [NSColor colorWithRed:0.36 green:0.86 blue:1.0 alpha:0.88], NSTextAlignmentCenter, YES);
        add_mono([NSString stringWithFormat:@"%+.1f", (_formantShiftNorm - 0.5f) * 24.0f],
                 CGRectMake(ffX - 22.0f, sy1 + 8.0f, 44.0f, 14.0f), 9.0,
                 [NSColor colorWithWhite:0.70 alpha:1.0], NSTextAlignmentCenter, NO);

        add_cond(_shadowSubtract ? @"SHADOW -" : @"LIT ONLY",
                 CGRectMake(shdX + 20.0f, shdY + 5.5f, 60.0f, 14.0f), 9.0,
                 _shadowSubtract ? [NSColor colorWithRed:0.96 green:0.54 blue:0.68 alpha:1.0]
                                 : [NSColor colorWithWhite:0.62 alpha:1.0], NSTextAlignmentCenter, _shadowSubtract);

        // Hovered curve floating tag text
        for (const auto& b : floatingBadges) {
            add_mono([NSString stringWithUTF8String:b.text.c_str()],
                     CGRectMake(b.x + 18.0f, b.y + 4.5f, b.w - 22.0f, 13.0f), 8.8,
                     [NSColor colorWithWhite:0.94 alpha:1.0], NSTextAlignmentLeft, YES);
        }
    }

    // Left Voice Library Drawer Typography
    if (_showVoiceDrawer) {
        add_cond(@"+ IMPORT WAV", CGRectMake(10.0f, 60.5f, 106.0f, 14.0f), 9.0,
                 [NSColor colorWithRed:0.86 green:0.96 blue:1.0 alpha:1.0], NSTextAlignmentCenter, YES);
        add_cond(@"+ PALETTE", CGRectMake(122.0f, 60.5f, 88.0f, 14.0f), 9.0,
                 [NSColor colorWithWhite:0.86 alpha:1.0], NSTextAlignmentCenter, YES);
        add_cond(@"‹", CGRectMake(216.0f, 59.0f, 22.0f, 16.0f), 12.0,
                 [NSColor colorWithWhite:0.76 alpha:1.0], NSTextAlignmentCenter, YES);

        NSArray<NSString*>* chipNames = @[@"ALL", @"BRI", @"BELT", @"BRTH", @"DEEP"];
        for (int c = 0; c < 5; ++c) {
            int cid = (c == 0) ? -1 : (c - 1);
            bool active = (_drawerClusterFilter == cid);
            add_cond(chipNames[c], CGRectMake(10.0f + c * 46.0f, 92.5f, 42.0f, 13.0f), 8.5,
                     active ? [NSColor colorWithWhite:0.98 alpha:1.0] : [NSColor colorWithWhite:0.62 alpha:1.0],
                     NSTextAlignmentCenter, active);
        }

        const auto& presets = _timbreEngine.presets();
        const float listTop = 118.0f;
        const float listBot = H - 38.0f;
        const float cardH = 44.0f, cardGap = 5.0f;
        for (size_t row = 0; row < drawerFiltered.size(); ++row) {
            float cy = listTop + static_cast<float>(row) * (cardH + cardGap) - _drawerScrollY;
            if (cy < listTop - 2.0f || cy + cardH > listBot) continue;
            int pidx = drawerFiltered[row];
            const auto& pr = presets[static_cast<size_t>(pidx)];
            const bool pinned = [self isPresetPinned:pidx];
            add_mono([NSString stringWithUTF8String:pr.id.c_str()],
                     CGRectMake(32.0f, cy + 8.0f, 114.0f, 14.0f), 10.0,
                     [NSColor colorWithWhite:(pinned ? 0.96 : 0.80) alpha:1.0], NSTextAlignmentLeft, pinned);
            add_cond([NSString stringWithFormat:@"%c · %.0fHz · %s", pr.gender, pr.f0_hz,
                      kuseu::diffsinger::TimbrePresetCurve::cluster_short_name(pr.cluster_id)],
                     CGRectMake(32.0f, cy + 24.0f, 116.0f, 12.0f), 8.2,
                     [NSColor colorWithWhite:0.54 alpha:1.0], NSTextAlignmentLeft, NO);
            add_cond(pinned ? @"PINNED" : @"PIN",
                     CGRectMake(192.0f, cy + 16.0f, 38.0f, 12.0f), 8.0,
                     pinned ? [NSColor colorWithRed:0.42 green:0.92 blue:1.0 alpha:1.0]
                            : [NSColor colorWithWhite:0.62 alpha:1.0],
                     NSTextAlignmentCenter, pinned);
        }
    }

    // Voice Palette Typography (with separate COPY and PASTE buttons)
    if (_showPalette && _timbreSubMode == 0) {
        const float px = W - 248.0f, py = 58.0f;
        add_cond(@"VOICE PALETTE", CGRectMake(px + 14, py + 11, 130, 15), 10.5,
                 [NSColor colorWithWhite:0.94 alpha:1.0], NSTextAlignmentLeft, YES);
        add_cond(@"NEW VOICE", CGRectMake(px + 144, py + 12, 70, 13), 8.5,
                 [NSColor colorWithRed:0.220 green:0.741 blue:0.973 alpha:0.90], NSTextAlignmentRight, YES);
        add_cond(@"DEEP / MALE", CGRectMake(px + 14, py + 168, 84, 12), 8.5,
                 [NSColor colorWithWhite:0.58 alpha:1.0], NSTextAlignmentLeft, NO);
        add_cond(@"BRIGHT / FEM", CGRectMake(px + 130, py + 168, 84, 12), 8.5,
                 [NSColor colorWithWhite:0.58 alpha:1.0], NSTextAlignmentRight, NO);
        add_cond(@"TEXTURE HUE (BREATH ↔ BELT)", CGRectMake(px + 14, py + 200, 200, 12), 8.5,
                 [NSColor colorWithWhite:0.58 alpha:1.0], NSTextAlignmentLeft, NO);
        std::string code = kuseu::diffsinger::TimbreSpaceEngine::encode_voice_code(_paletteParams);
        add_mono([NSString stringWithUTF8String:code.c_str()],
                 CGRectMake(px + 14, py + 220, 200, 15), 9.8,
                 [NSColor colorWithRed:0.26 green:0.84 blue:0.98 alpha:1.0], NSTextAlignmentCenter, YES);
        add_cond(@"COPY CODE", CGRectMake(px + 14, py + 249, 96, 13), 8.6,
                 [NSColor colorWithRed:0.88 green:0.96 blue:1.0 alpha:1.0], NSTextAlignmentCenter, YES);
        add_cond(@"PASTE CODE", CGRectMake(px + 118, py + 249, 96, 13), 8.6,
                 [NSColor colorWithWhite:0.82 alpha:1.0], NSTextAlignmentCenter, YES);
    }

    NSString* bottomHint = (_timbreSubMode == 1)
        ? [NSString stringWithFormat:@"CAM++ 40-Voice Cluster Galaxy  ·  %d Voices Pinned  ·  Click any star to pin/unpin across clusters, then click 'MORPH'", nPinned]
        : [NSString stringWithFormat:@"STAGE (%d/%d Pinned)  ·  Lit: %d / Shadow: %d  ·  Gender %d%% · Belt %d%% · Breath %d%%  ·  Formant %+.1fst",
           nPinned, nTotal, _lastMorph.lit_count, _lastMorph.shadow_count,
           static_cast<int>(_lastMorph.out_gender * 100.0f),
           static_cast<int>(_lastMorph.out_tension * 100.0f),
           static_cast<int>(_lastMorph.out_breath * 100.0f),
           (_formantShiftNorm - 0.5f) * 24.0f];
    add_mono(bottomHint, CGRectMake(20, H - 24, W - 40, 14), 9.5, [NSColor colorWithWhite:0.56 alpha:1.0], NSTextAlignmentLeft, NO);

    [CATransaction commit];
}

- (void)renderFrame {
    if (!_metalLayer || !_pipeline || !_queue) return;
    const float W = static_cast<float>(self.bounds.size.width);
    const float H = static_cast<float>(self.bounds.size.height);
    if (W < 40.0f || H < 40.0f) return;

    if (_viewMode == 1) {
        [self renderTimbreSpaceW:W H:H];
        return;
    }
    _lastMidVerts.clear();
    _lastSdfVerts.clear();
    _lastRRectVerts.clear();
    _lastOverlayRRectVerts.clear();
    _lastOverlayVerts.clear();
    _lastOverlaySdfVerts.clear();

    float headerH, subBarH, laneH, footerH, keyW;
    [self layoutMetrics:headerH subBarH:subBarH laneH:laneH footerH:footerH keyW:keyW];
    const float rulerH = 20.0f;
    const float rulerTop = headerH + subBarH;
    const float gridTop = rulerTop + rulerH;
    const float laneTop = H - footerH - laneH;
    const float gridH = laneTop - gridTop;
    const int nKeys = _maxMidi - _minMidi + 1;
    const float rowH = gridH / static_cast<float>(nKeys);

    std::vector<Vertex2D> verts;
    std::vector<Vertex2D> midVerts;
    std::vector<Vertex2D> overlayVerts;
    std::vector<RRectVertex> rrects;
    std::vector<RRectVertex> overlayRRects;
    std::vector<SdfVertex> sdfs;
    verts.reserve(16384);
    midVerts.reserve(4096);
    overlayVerts.reserve(256);
    rrects.reserve(512);
    overlayRRects.reserve(64);
    sdfs.reserve(256);

    auto to_ndc_x = [&](float x) { return (x / W) * 2.0f - 1.0f; };
    auto to_ndc_y = [&](float y) { return 1.0f - (y / H) * 2.0f; };

    auto push_rect_to = [&](std::vector<Vertex2D>& dst, float x, float y, float w, float h, float r, float g, float b, float a) {
        float x0 = to_ndc_x(x), x1 = to_ndc_x(x + w);
        float y0 = to_ndc_y(y), y1 = to_ndc_y(y + h);
        dst.push_back({x0, y0, r, g, b, a});
        dst.push_back({x1, y0, r, g, b, a});
        dst.push_back({x0, y1, r, g, b, a});
        dst.push_back({x1, y0, r, g, b, a});
        dst.push_back({x1, y1, r, g, b, a});
        dst.push_back({x0, y1, r, g, b, a});
    };
    auto push_rect = [&](float x, float y, float w, float h, float r, float g, float b, float a) {
        push_rect_to(verts, x, y, w, h, r, g, b, a);
    };

    auto push_rrect = [&](float x, float y, float w, float h, float radius,
                          float fillR, float fillG, float fillB, float fillA,
                          float borderR, float borderG, float borderB, float borderA,
                          float borderW = 1.0f, float spec = 0.0f) {
        append_rrect(rrects, W, H, x, y, w, h, radius,
                     fillR, fillG, fillB, fillA, borderR, borderG, borderB, borderA, borderW, spec);
    };

    auto push_led = [&](float cx, float cy, float rad, float r, float g, float b, bool active) {
        if (active) {
            append_sdf_circle(sdfs, W, H, cx, cy, rad * 2.35f, r, g, b, 0.22f, -1.0f);
            append_sdf_circle(sdfs, W, H, cx, cy, rad * 1.45f, r, g, b, 0.28f, -1.0f);
            append_sdf_circle(sdfs, W, H, cx, cy, rad, r, g, b, 1.0f, 0.0f);
        } else {
            append_sdf_circle(sdfs, W, H, cx, cy, rad * 0.85f, 0.34f, 0.38f, 0.46f, 0.55f, 0.0f);
        }
    };

    auto hover_boost = [&](float x, float y, float w, float h) -> float {
        return [self isHoverRectX:x y:y w:w h:h] ? 0.07f : 0.0f;
    };

    auto push_seg_to = [&](std::vector<Vertex2D>& dst, float x0, float y0, float x1, float y1, float thick, float r, float g, float b, float a) {
        float dx = x1 - x0, dy = y1 - y0;
        float len = std::hypot(dx, dy);
        if (len < 0.001f) return;
        float nx = -dy / len * (thick * 0.5f);
        float ny =  dx / len * (thick * 0.5f);
        float ax = to_ndc_x(x0 + nx), ay = to_ndc_y(y0 + ny);
        float bx = to_ndc_x(x0 - nx), by = to_ndc_y(y0 - ny);
        float cx = to_ndc_x(x1 + nx), cy = to_ndc_y(y1 + ny);
        float dx2 = to_ndc_x(x1 - nx), dy2 = to_ndc_y(y1 - ny);
        dst.push_back({ax, ay, r, g, b, a});
        dst.push_back({cx, cy, r, g, b, a});
        dst.push_back({bx, by, r, g, b, a});
        dst.push_back({cx, cy, r, g, b, a});
        dst.push_back({dx2, dy2, r, g, b, a});
        dst.push_back({bx, by, r, g, b, a});
    };
    auto push_seg = [&](float x0, float y0, float x1, float y1, float thick, float r, float g, float b, float a) {
        push_seg_to(verts, x0, y0, x1, y1, thick, r, g, b, a);
    };

    auto push_bevel_rect = [&](float x, float y, float w, float h,
                               float r, float g, float b, float a,
                               float br = 0.24f, float bg = 0.27f, float bb = 0.34f, float ba = 0.55f) {
        push_rrect(x, y, w, h, 4.0f, r, g, b, a, br, bg, bb, ba, 1.0f, 0.30f);
    };

    // Restrained Pro-Audio Palette constants
    // Deep Charcoal #15171E -> (0.082, 0.090, 0.118)
    // Primary Ice-Cyan #38BDF8 -> (0.220, 0.741, 0.973)
    // ANE Emerald #10B981 -> (0.063, 0.725, 0.506)
    // F0/Vowel Amber #F59E0B -> (0.961, 0.620, 0.043)

    // 1. Header Bar (Deep Charcoal Anodized Chassis + Vocalist Identity + Segmented Switcher + LED VU + ANE Status)
    push_rect(0, 0, W, headerH, 0.082f, 0.090f, 0.118f, 1.0f);
    push_rect(0, 0, W, 1.0f, 0.20f, 0.23f, 0.30f, 0.65f);
    push_rect(0, headerH - 1, W, 1, 0.04f, 0.045f, 0.06f, 1.0f);
    // Singer avatar badge (SDF rounded bezel)
    {
        float hb = hover_boost(12, 9, 28, 28);
        push_rrect(12, 9, 28, 28, 6.0f,
                   0.10f + hb, 0.16f + hb, 0.25f + hb, 1.0f,
                   0.22f + hb, 0.74f + hb * 0.5f, 0.97f, 0.72f, 1.0f, 0.55f);
    }

    // Unified Segmented Control Pill in Studio header: [STUDIO | TIMBRE]
    if (W >= 920.0f) {
        push_rrect(460.0f, 10.0f, 116.0f, 26.0f, 6.0f,
                   0.055f, 0.060f, 0.080f, 1.0f,
                   0.20f, 0.23f, 0.30f, 0.85f, 1.0f, 0.0f);
        float hbSt = hover_boost(462.5f, 12.5f, 55.5f, 21.0f);
        push_rrect(462.5f, 12.5f, 55.5f, 21.0f, 4.5f,
                   0.105f + hbSt, 0.255f + hbSt, 0.370f + hbSt, 1.0f,
                   0.220f, 0.741f, 0.973f, 0.88f, 1.0f, 0.65f);
        float hbTm = hover_boost(518.0f, 12.5f, 55.5f, 21.0f);
        if (hbTm > 0.0f) {
            push_rrect(518.0f, 12.5f, 55.5f, 21.0f, 4.5f,
                       0.09f + hbTm, 0.10f + hbTm, 0.13f + hbTm, 0.85f,
                       0.32f, 0.36f, 0.46f, 0.55f, 1.0f, 0.2f);
        }
    }

    // 12-Segment Pro-Audio Stereo LED Peak VU Meter (L/R) beside ANE badge
    if (W >= 820.0f) {
        const float vuX = W - 344.0f;
        const float vuW = 98.0f;
        push_rrect(vuX, 10.0f, vuW, 26.0f, 5.0f,
                   0.048f, 0.052f, 0.068f, 1.0f,
                   0.18f, 0.21f, 0.28f, 0.80f, 1.0f, 0.0f);
        constexpr int kSegs = 12;
        const float segW = 5.5f;
        const float segGap = 1.8f;
        auto draw_led_bar = [&](float yBar, float level) {
            const float dbfs = (level > 1e-5f) ? (20.0f * std::log10(level)) : -60.0f;
            const float norm_db = std::clamp((dbfs + 48.0f) / 48.0f, 0.0f, 1.0f);
            for (int s = 0; s < kSegs; ++s) {
                const float thresh = static_cast<float>(s + 1) / static_cast<float>(kSegs);
                const bool lit = (norm_db >= thresh - 0.04f);
                const float sx = vuX + 6.0f + s * (segW + segGap);
                float cr = (s >= 10) ? 0.96f : (s >= 7 ? 0.961f : 0.063f);
                float cg = (s >= 10) ? 0.26f : (s >= 7 ? 0.620f : 0.725f);
                float cb = (s >= 10) ? 0.28f : (s >= 7 ? 0.043f : 0.506f);
                float dim = lit ? 1.0f : 0.16f;
                push_rect_to(overlayVerts, sx, yBar, segW, 5.0f, cr * dim, cg * dim, cb * dim, 1.0f);
            }
        };
        draw_led_bar(16.0f, _meterL);
        draw_led_bar(24.0f, _meterR);
    }
    // ANE M6 hardware status pill (LED indicator pill: emerald idle / amber auto-rendering)
    if (_autoRendering) {
        push_rrect(W - 234.0f, 10.0f, 222.0f, 26.0f, 5.0f,
                   0.16f, 0.12f, 0.055f, 1.0f,
                   0.961f, 0.620f, 0.043f, 0.78f, 1.0f, 0.45f);
        push_led(W - 221.0f, 23.0f, 3.3f, 0.961f, 0.620f, 0.043f, true);
    } else {
        push_rrect(W - 234.0f, 10.0f, 222.0f, 26.0f, 5.0f,
                   0.062f, 0.128f, 0.112f, 1.0f,
                   0.063f, 0.725f, 0.506f, 0.68f, 1.0f, 0.40f);
        push_led(W - 221.0f, 23.0f, 3.3f, 0.063f, 0.725f, 0.506f, true);
    }

    // 2. Vocal Studio Sub-Bar (Segmented Tool Switcher + Bipolar Macro Tracks + LED Indicator Pills)
    push_rect(0, headerH, W, subBarH, 0.095f, 0.103f, 0.128f, 1.0f);
    push_rect(0, rulerTop - 1, W, 1, 0.045f, 0.050f, 0.065f, 1.0f);

    // Segmented Tool Switcher: [SELECT | PITCH | LYRIC]
    {
        push_rrect(12.0f, headerH + 4.0f, 220.0f, 26.0f, 6.0f,
                   0.055f, 0.060f, 0.080f, 1.0f,
                   0.20f, 0.23f, 0.30f, 0.85f, 1.0f, 0.0f);
        const float segW = 215.0f / 3.0f;
        for (int t = 0; t < 3; ++t) {
            const float sx = 14.5f + t * segW;
            const bool active = (static_cast<int>(_tool) == t);
            const float hb = hover_boost(sx, headerH + 6.5f, segW, 21.0f);
            if (active) {
                push_rrect(sx, headerH + 6.5f, segW, 21.0f, 4.5f,
                           0.105f + hb, 0.255f + hb, 0.370f + hb, 1.0f,
                           0.220f, 0.741f, 0.973f, 0.88f, 1.0f, 0.65f);
            } else if (hb > 0.0f) {
                push_rrect(sx, headerH + 6.5f, segW, 21.0f, 4.5f,
                           0.085f + hb, 0.095f + hb, 0.125f + hb, 0.85f,
                           0.30f, 0.34f, 0.44f, 0.55f, 1.0f, 0.20f);
            }
        }
    }

    // 7 Vocal Expression Colors (restrained pro-audio palette)
    const float macroCol[kNumExprLanes][3] = {
        {0.961f, 0.620f, 0.043f}, // Tension (F0/Vowel Amber #F59E0B)
        {0.220f, 0.741f, 0.973f}, // Breath (Primary Ice-Cyan #38BDF8)
        {0.063f, 0.725f, 0.506f}, // Expression/Dynamics (ANE Emerald #10B981)
        {0.580f, 0.520f, 0.960f}, // Pitch/Gender (Soft Violet)
        {0.940f, 0.340f, 0.380f}, // Growl (Crimson)
        {0.900f, 0.540f, 0.840f}, // Falsetto (Rose)
        {0.480f, 0.860f, 0.420f}, // Voicing (Lime)
    };
    float mx0 = 244.0f;
    float mw = [self macroSliderWidthForW:W];
    for (int i = 0; i < 4; ++i) {
        float x = mx0 + i * (mw + 8.0f);
        float hb = hover_boost(x, headerH + 4.0f, mw, 26.0f);
        push_rrect(x, headerH + 4.0f, mw, 26.0f, 5.0f,
                   0.064f + hb * 0.4f, 0.070f + hb * 0.4f, 0.092f + hb * 0.4f, 1.0f,
                   0.18f + hb, 0.21f + hb, 0.28f + hb, 0.85f, 1.0f, 0.15f);

        // Sleek 5px rounded dark slot
        const float tx = x + 6.0f;
        const float ty = headerH + 20.5f;
        const float tw = std::max(16.0f, mw - 12.0f);
        const float th = 5.0f;
        push_rrect(tx, ty, tw, th, 2.5f,
                   0.032f, 0.036f, 0.050f, 1.0f,
                   0.14f, 0.17f, 0.23f, 0.85f, 0.8f, 0.0f);

        const bool bipolar = (i == 0 || i == 1 || i == 3); // Tension, Breath, Pitch are bipolar; Expression is unipolar
        const float vx = tx + tw * std::clamp(_macros[i], 0.0f, 1.0f);
        if (bipolar) {
            const float cx = tx + tw * 0.5f;
            const float fx = std::min(cx, vx);
            const float fw = std::max(2.5f, std::fabs(vx - cx));
            push_rrect(fx, ty, fw, th, 2.5f,
                       macroCol[i][0], macroCol[i][1], macroCol[i][2], 0.92f,
                       macroCol[i][0], macroCol[i][1], macroCol[i][2], 0.0f, 0.0f, 0.25f);
            // Crisp center detent tick
            push_rrect(cx - 0.75f, ty - 1.5f, 1.5f, th + 3.0f, 0.75f,
                       0.52f, 0.58f, 0.68f, 0.85f,
                       0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f);
        } else {
            const float fw = std::max(3.0f, vx - tx);
            push_rrect(tx, ty, fw, th, 2.5f,
                       macroCol[i][0], macroCol[i][1], macroCol[i][2], 0.92f,
                       macroCol[i][0], macroCol[i][1], macroCol[i][2], 0.0f, 0.0f, 0.25f);
        }
        // Rounded luminous thumb
        const float thumbX = std::clamp(vx - 3.0f, tx, tx + tw - 6.0f);
        push_rrect(thumbX, ty - 2.0f, 6.0f, 9.0f, 3.0f,
                   0.95f, 0.97f, 1.0f, 0.98f,
                   macroCol[i][0], macroCol[i][1], macroCol[i][2], 0.85f, 1.0f, 0.50f);
    }

    // LED Indicator Pills: [1/8] [HQ] [FOLLOW] [-] [+]
    {
        // 1/8 Snap Grid pill
        const bool snapOn = (_snapGrid != 3);
        float hb = hover_boost(W - 238.0f, headerH + 5.0f, 52.0f, 24.0f);
        push_rrect(W - 238.0f, headerH + 5.0f, 52.0f, 24.0f, 5.0f,
                   0.082f + hb, 0.090f + hb, 0.118f + hb, 1.0f,
                   (snapOn ? 0.220f : 0.24f) + hb, (snapOn ? 0.741f : 0.27f) + hb, (snapOn ? 0.973f : 0.34f) + hb, snapOn ? 0.68f : 0.55f,
                   1.0f, 0.35f);
        push_led(W - 227.0f, headerH + 17.0f, 3.0f, 0.220f, 0.741f, 0.973f, snapOn);

        // Quality (ULT/LQ/MQ/HQ) pill
        float qr = (_renderQuality == 0) ? 0.220f : (_renderQuality == 3 ? 0.063f : 0.961f);
        float qg = (_renderQuality == 0) ? 0.741f : (_renderQuality == 3 ? 0.725f : 0.620f);
        float qb = (_renderQuality == 0) ? 0.973f : (_renderQuality == 3 ? 0.506f : 0.043f);
        hb = hover_boost(W - 182.0f, headerH + 5.0f, 44.0f, 24.0f);
        push_rrect(W - 182.0f, headerH + 5.0f, 44.0f, 24.0f, 5.0f,
                   0.082f + hb, 0.090f + hb, 0.118f + hb, 1.0f,
                   std::min(1.0f, qr + hb), std::min(1.0f, qg + hb), std::min(1.0f, qb + hb), 0.70f,
                   1.0f, 0.35f);
        push_led(W - 171.0f, headerH + 17.0f, 3.0f, qr, qg, qb, true);

        // FOLLOW pill
        hb = hover_boost(W - 134.0f, headerH + 5.0f, 62.0f, 24.0f);
        push_rrect(W - 134.0f, headerH + 5.0f, 62.0f, 24.0f, 5.0f,
                   0.082f + hb, 0.090f + hb, 0.118f + hb, 1.0f,
                   (_followPlayhead ? 0.220f : 0.24f) + hb, (_followPlayhead ? 0.741f : 0.27f) + hb, (_followPlayhead ? 0.973f : 0.34f) + hb, _followPlayhead ? 0.68f : 0.55f,
                   1.0f, 0.35f);
        push_led(W - 123.0f, headerH + 17.0f, 3.0f, 0.220f, 0.741f, 0.973f, _followPlayhead);

        // Zoom - / + pills
        hb = hover_boost(W - 68.0f, headerH + 5.0f, 26.0f, 24.0f);
        push_rrect(W - 68.0f, headerH + 5.0f, 26.0f, 24.0f, 5.0f,
                   0.082f + hb, 0.090f + hb, 0.118f + hb, 1.0f,
                   0.24f + hb, 0.27f + hb, 0.35f + hb, 0.65f, 1.0f, 0.35f);
        hb = hover_boost(W - 38.0f, headerH + 5.0f, 26.0f, 24.0f);
        push_rrect(W - 38.0f, headerH + 5.0f, 26.0f, 24.0f, 5.0f,
                   0.082f + hb, 0.090f + hb, 0.118f + hb, 1.0f,
                   0.24f + hb, 0.27f + hb, 0.35f + hb, 0.65f, 1.0f, 0.35f);
    }

    // 2.5 Bar/Beat Timeline Ruler
    push_rect(0, rulerTop, W, rulerH, 0.055f, 0.065f, 0.095f, 1.0f);
    push_rect(0, gridTop - 1, W, 1, 0.18f, 0.24f, 0.34f, 1.0f);
    push_rect(0, rulerTop, keyW, rulerH, 0.048f, 0.058f, 0.082f, 1.0f);
    for (int b = static_cast<int>(std::floor(_scrollX)); b <= static_cast<int>(std::ceil(_scrollX + (W - keyW) / _pxPerBeat)); ++b) {
        float x = keyW + (static_cast<float>(b) - _scrollX) * _pxPerBeat;
        if (x < keyW || x > W) continue;
        bool bar = (b % 4 == 0);
        push_rect(x, bar ? rulerTop + 3.0f : rulerTop + 12.0f, 1.0f, bar ? rulerH - 3.0f : 8.0f,
                  bar ? 0.34f : 0.18f, bar ? 0.46f : 0.22f, bar ? 0.64f : 0.30f, 1.0f);
    }

    // 3. Refined Piano Keybed + Pitch Lanes
    for (int m = _minMidi; m <= _maxMidi; ++m) {
        float y = gridTop + static_cast<float>(_maxMidi - m) * rowH;
        bool blk = is_black_key(m);
        if (blk) {
            // Ivory keybed backdrop behind rounded black key
            push_rect(0, y, keyW, rowH, 0.78f, 0.81f, 0.86f, 1.0f);
            push_rect(0, y + rowH - 1.0f, keyW, 1.0f, 0.60f, 0.64f, 0.72f, 0.85f);
            push_rect(keyW - 1.0f, y, 1.0f, rowH, 0.24f, 0.28f, 0.36f, 0.90f);
            // Black key with rounded right edge (overlapping slightly left) + subtle dark drop-shadow hairline
            const float bkW = keyW * 0.76f + 4.0f;
            push_rrect(-4.0f, y + 1.6f, bkW + 1.4f, std::max(4.0f, rowH - 1.4f), 2.5f,
                       0.02f, 0.025f, 0.04f, 0.45f,
                       0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f);
            push_rrect(-4.0f, y + 0.5f, bkW, std::max(4.0f, rowH - 2.0f), 2.5f,
                       0.11f, 0.125f, 0.16f, 1.0f,
                       0.24f, 0.27f, 0.35f, 0.72f, 0.9f, 0.45f);
        } else {
            // White key with subtle 1px top highlight and 1px bottom separator
            push_rect(0, y, keyW, rowH, 0.84f, 0.87f, 0.92f, 1.0f);
            push_rect(0, y, keyW, 1.0f, 0.94f, 0.96f, 0.99f, 0.70f);
            push_rect(0, y + rowH - 1.0f, keyW, 1.0f, 0.56f, 0.60f, 0.68f, 0.95f);
            push_rect(keyW - 1.0f, y, 1.0f, rowH, 0.24f, 0.28f, 0.36f, 0.90f);
        }
        push_rect(keyW, y, W - keyW, rowH, blk ? 0.082f : 0.102f, blk ? 0.092f : 0.116f, blk ? 0.122f : 0.152f, 1.0f);
        push_rect(keyW, y + rowH - 0.7f, W - keyW, 0.7f, 0.14f, 0.17f, 0.22f, 1.0f);
    }

    // 4. Vertical Bar & Beat Grid
    int firstBeat = static_cast<int>(std::floor(_scrollX));
    int visBeats = static_cast<int>(std::ceil((W - keyW) / _pxPerBeat)) + 2;
    for (int b = firstBeat; b <= firstBeat + visBeats; ++b) {
        float x = keyW + (static_cast<float>(b) - _scrollX) * _pxPerBeat;
        if (x < keyW || x > W) continue;
        bool bar = (b % 4 == 0);
        push_rect(x, gridTop, bar ? 1.5f : 0.7f, gridH,
                  bar ? 0.26f : 0.15f, bar ? 0.32f : 0.18f, bar ? 0.44f : 0.24f, 1.0f);
    }

    // 4.5 Translucent Cyan Waveform Backdrop on Piano Roll (rendered ANE PCM or note-synced energy envelope)
    {
        const float gridW = std::max(1.0f, W - keyW);
        const float waveCenterY = gridTop + gridH * 0.52f;
        const float maxWaveAmp = gridH * 0.32f;
        const int numCols = std::clamp(static_cast<int>(gridW / 3.0f), 40, 420);
        const float colStep = gridW / static_cast<float>(numCols);
        const float barW = std::max(1.2f, colStep - 1.0f);

        // Faint 0dB centerline
        push_rect(keyW, waveCenterY, gridW, 0.8f, 0.22f, 0.74f, 0.94f, 0.08f);

        bool drewRealPcm = false;
        if (_session && _session->timeline().phrase_count() > 0) {
            const double secPerBeat = 60.0 / std::max(10.0, _bpm);
            const double tStart = static_cast<double>(_scrollX) * secPerBeat;
            const double tSpan = std::max(0.02, (static_cast<double>(gridW) / static_cast<double>(_pxPerBeat)) * secPerBeat);
            constexpr int kSub = 4;
            const int totalSamples = numCols * kSub;
            const double sampleRate = std::clamp(static_cast<double>(totalSamples) / tSpan, 200.0, 8000.0);
            std::vector<float> waveBuf(static_cast<size_t>(totalSamples), 0.0f);
            _session->timeline().mix_into_seconds(tStart, sampleRate, waveBuf.data(), nullptr, totalSamples, 1.0f);
            float maxAbs = 0.0f;
            for (float v : waveBuf) maxAbs = std::max(maxAbs, std::fabs(v));
            if (maxAbs > 1e-4f) {
                drewRealPcm = true;
                const float norm = 1.0f / std::max(0.25f, maxAbs);
                for (int c = 0; c < numCols; ++c) {
                    float peak = 0.0f;
                    for (int k = 0; k < kSub; ++k) {
                        peak = std::max(peak, std::fabs(waveBuf[static_cast<size_t>(c * kSub + k)]));
                    }
                    const float amp = std::clamp(peak * norm, 0.0f, 1.0f);
                    if (amp > 0.015f) {
                        const float x = keyW + static_cast<float>(c) * colStep;
                        const float halfH = amp * maxWaveAmp;
                        push_rect(x, waveCenterY - halfH, barW, halfH * 2.0f, 0.20f, 0.78f, 0.96f, 0.13f);
                        push_rect(x, waveCenterY - halfH * 0.55f, barW, halfH * 1.10f, 0.36f, 0.90f, 1.0f, 0.09f);
                    }
                }
            }
        }
        if (!drewRealPcm && !_notes.empty()) {
            for (int c = 0; c < numCols; ++c) {
                const float x = keyW + static_cast<float>(c) * colStep;
                const float beat = _scrollX + (x + barW * 0.5f - keyW) / _pxPerBeat;
                float env = 0.0f;
                for (const auto& vn : _notes) {
                    const float bStart = static_cast<float>(vn.raw.position_ticks) / 480.0f;
                    const float bDur = std::max(0.05f, static_cast<float>(vn.raw.duration_ticks) / 480.0f);
                    if (beat >= bStart && beat <= bStart + bDur) {
                        const float u = (beat - bStart) / bDur;
                        const float att = std::min(1.0f, u / 0.12f);
                        const float rel = std::min(1.0f, (1.0f - u) / 0.16f);
                        const float mod = 0.60f + 0.24f * std::sin(beat * 26.0f + static_cast<float>(vn.raw.midi_note) * 0.65f)
                                        + 0.16f * std::cos(beat * 61.0f);
                        env = std::max(env, att * rel * mod * 0.72f);
                        break;
                    }
                }
                if (env > 0.02f) {
                    const float halfH = env * maxWaveAmp;
                    push_rect(x, waveCenterY - halfH, barW, halfH * 2.0f, 0.20f, 0.78f, 0.96f, 0.11f);
                    push_rect(x, waveCenterY - halfH * 0.52f, barW, halfH * 1.04f, 0.36f, 0.90f, 1.0f, 0.08f);
                }
            }
        }
    }

    // 5. Vocal Notes + Phoneme Strips + Continuous F0 Pitch & Vibrato Curve
    float prevEndX = -1.0f, prevEndY = -1.0f;
    for (int i = 0; i < static_cast<int>(_notes.size()); ++i) {
        const auto& vn = _notes[static_cast<size_t>(i)];
        float bStart = static_cast<float>(vn.raw.position_ticks) / 480.0f;
        float bDur = static_cast<float>(vn.raw.duration_ticks) / 480.0f;
        float x = keyW + (bStart - _scrollX) * _pxPerBeat;
        float w = std::max(8.0f, bDur * _pxPerBeat - 2.0f);
        if (x + w < keyW || x > W) continue;
        if (vn.raw.midi_note < _minMidi || vn.raw.midi_note > _maxMidi) continue;

        float y = gridTop + static_cast<float>(_maxMidi - vn.raw.midi_note) * rowH + 1.5f;
        float h = std::max(6.0f, rowH - 3.0f);
        bool sel = (i == _selectedNote);

        float cx = std::max(keyW, x);
        float cw = std::max(0.0f, (x + w) - cx);
        if (cw > 1.0f) {
            // Glassmorphic rounded delivery-coded note body: Sing (Deep Cyan), Rap (Violet), Spoken (Warm Amber)
            float nr = sel ? 0.14f : 0.09f, ng = sel ? 0.48f : 0.35f, nb = sel ? 0.72f : 0.56f;
            float br = sel ? 0.48f : 0.28f, bg = sel ? 0.90f : 0.80f, bb = 1.0f;
            if (vn.raw.delivery == kuseu::diffsinger::VocalDelivery::Rap) {
                nr = sel ? 0.44f : 0.30f; ng = sel ? 0.24f : 0.16f; nb = sel ? 0.76f : 0.58f;
                br = sel ? 0.82f : 0.68f; bg = sel ? 0.58f : 0.44f; bb = 1.0f;
            } else if (vn.raw.delivery == kuseu::diffsinger::VocalDelivery::Spoken) {
                nr = sel ? 0.62f : 0.46f; ng = sel ? 0.42f : 0.30f; nb = sel ? 0.18f : 0.14f;
                br = 1.0f; bg = sel ? 0.82f : 0.68f; bb = sel ? 0.38f : 0.26f;
            }
            push_rrect(cx, y, cw, h, 4.0f,
                       nr, ng, nb, sel ? 0.74f : 0.58f,
                       br, bg, bb, sel ? 0.96f : 0.86f,
                       1.0f, 1.0f);
            // Subtle Smart Tool resize edge handles on selected note in Select mode
            if (sel && _tool == ToolMode::Select && cw >= 12.0f) {
                push_rect_to(midVerts, cx + 1.5f, y + 3.0f, 1.8f, std::max(2.0f, h - 6.0f), 0.92f, 0.97f, 1.0f, 0.72f);
                push_rect_to(midVerts, cx + cw - 3.3f, y + 3.0f, 1.8f, std::max(2.0f, h - 6.0f), 0.92f, 0.97f, 1.0f, 0.72f);
            }

            // Sleek translucent phoneme color strip along the bottom edge of the note
            if (!vn.phonemes.empty()) {
                float curX = cx + 2.0f;
                const float innerW = std::max(2.0f, cw - 4.0f);
                for (size_t p = 0; p < vn.phonemes.size(); ++p) {
                    float frac = (vn.phoneme_ratios.size() == vn.phonemes.size())
                                     ? vn.phoneme_ratios[p]
                                     : (1.0f / static_cast<float>(vn.phonemes.size()));
                    float pw = innerW * frac;
                    bool vow = is_vowel_phoneme(vn.phonemes[p]);
                    push_rect_to(midVerts, curX + 0.5f, y + h - 2.6f, std::max(1.5f, pw - 1.0f), 1.8f,
                                 vow ? 0.98f : 0.28f, vow ? 0.74f : 0.88f, vow ? 0.24f : 0.84f, 0.65f);
                    curX += pw;
                }
            }
        }

        // Continuous F0 Pitch + Vibrato Curve (glowing gold shining cleanly over glassmorphic notes!)
        const int segs = std::max(6, static_cast<int>(w / 5.0f));
        float baseY = y + h * 0.5f - vn.pitch_offset * rowH;
        if (prevEndX > keyW && (x - prevEndX) < _pxPerBeat * 1.2f && x > keyW) {
            push_seg_to(midVerts, prevEndX, prevEndY, x, baseY, 4.4f, 1.0f, 0.74f, 0.18f, 0.16f);
            push_seg_to(midVerts, prevEndX, prevEndY, x, baseY, 1.9f, 1.0f, 0.82f, 0.28f, 0.80f);
        }
        float lx = x, ly = baseY;
        for (int s = 1; s <= segs; ++s) {
            float t = static_cast<float>(s) / static_cast<float>(segs);
            float px = x + t * w;
            // Subtle natural onset scoop + vibrato after 35% of held notes
            float scoop = (t < 0.18f) ? (-0.25f * (1.0f - t / 0.18f)) : 0.0f;
            float vibEnv = std::max(0.0f, (t - 0.30f) / 0.70f);
            float vib = vibEnv * vn.vibrato_depth * std::sin(t * bDur * 18.0f);
            float py = baseY - (scoop + vib) * rowH;
            if (px >= keyW && lx >= keyW) {
                // Dual-layer luminous F0 curve: soft outer golden halo + crisp bright core
                push_seg_to(midVerts, lx, ly, px, py, 5.2f, 1.0f, 0.76f, 0.18f, 0.22f);
                push_seg_to(midVerts, lx, ly, px, py, 2.0f, 1.0f, 0.86f, 0.34f, 0.98f);
            }
            lx = px; ly = py;
        }
        prevEndX = lx; prevEndY = ly;
    }

    // 5.5 Framed Rounded 18px Expanded Phoneme Timing Strip below Selected Note + Grip Handles + Sleek ms Tooltip
    NSString* activePhonemeTooltip = nil;
    CGRect tooltipRect = CGRectZero;
    if (_selectedNote >= 0 && static_cast<size_t>(_selectedNote) < _notes.size()) {
        const auto& sn = _notes[static_cast<size_t>(_selectedNote)];
        NSRect stripR = [self expandedPhonemeStripRectForNote:_selectedNote W:W H:H];
        if (!NSIsEmptyRect(stripR) && !sn.phonemes.empty()) {
            const float sx = static_cast<float>(stripR.origin.x);
            const float sy = static_cast<float>(stripR.origin.y);
            const float sw = static_cast<float>(stripR.size.width);
            const float sh = static_cast<float>(stripR.size.height);
            // Rounded dark-glass outer capsule with subtle grip pockets on left/right edges
            const float capX = std::max(keyW + 1.0f, sx - 6.5f);
            const float capR = std::min(W - 2.0f, sx + sw + 6.5f);
            const float capW = std::max(sw + 4.0f, capR - capX);
            append_rrect(overlayRRects, W, H, capX, sy - 1.5f, capW, sh + 3.0f, 4.0f,
                         0.062f, 0.082f, 0.118f, 0.94f,
                         0.220f, 0.741f, 0.973f, 0.82f, 1.0f, 0.60f);
            // Subtle vertical grip lines (||) on left and right capsule edges
            if (sx - capX >= 5.0f) {
                push_rect_to(overlayVerts, capX + 2.2f, sy + 2.5f, 1.0f, sh - 5.0f, 0.62f, 0.86f, 0.98f, 0.68f);
                push_rect_to(overlayVerts, capX + 4.2f, sy + 2.5f, 1.0f, sh - 5.0f, 0.62f, 0.86f, 0.98f, 0.68f);
            }
            if (capR - (sx + sw) >= 5.0f) {
                push_rect_to(overlayVerts, capR - 5.2f, sy + 2.5f, 1.0f, sh - 5.0f, 0.62f, 0.86f, 0.98f, 0.68f);
                push_rect_to(overlayVerts, capR - 3.2f, sy + 2.5f, 1.0f, sh - 5.0f, 0.62f, 0.86f, 0.98f, 0.68f);
            }
            float curX = sx;
            float dragSepX = sx + sw * 0.5f;
            for (size_t p = 0; p < sn.phonemes.size(); ++p) {
                float frac = (sn.phoneme_ratios.size() == sn.phonemes.size())
                                 ? sn.phoneme_ratios[p]
                                 : (1.0f / static_cast<float>(sn.phonemes.size()));
                float pw = sw * frac;
                bool vow = is_vowel_phoneme(sn.phonemes[p]);
                // Rounded inner phoneme pills (radius=2.5px, teal consonant / amber vowel)
                append_rrect(overlayRRects, W, H,
                             curX + 1.0f, sy + 1.0f, std::max(3.0f, pw - 2.0f), sh - 2.0f, 2.5f,
                             vow ? 0.96f : 0.18f, vow ? 0.70f : 0.75f, vow ? 0.22f : 0.76f, 0.95f,
                             vow ? 1.0f : 0.44f, vow ? 0.88f : 0.94f, vow ? 0.48f : 0.96f, 0.72f,
                             0.8f, 0.60f);
                if (p + 1 < sn.phonemes.size()) {
                    float sepX = curX + pw;
                    bool isDrag = (_draggingPhonemeSep == static_cast<int>(p));
                    if (isDrag) dragSepX = sepX;
                    // Clear vertical drag handle between phoneme pills
                    push_rect_to(overlayVerts, sepX - 1.5f, sy + 1.0f, 3.0f, sh - 2.0f, 0.04f, 0.05f, 0.08f, 0.88f);
                    push_rect_to(overlayVerts, sepX - (isDrag ? 1.0f : 0.6f), sy + 2.0f, isDrag ? 2.0f : 1.2f, sh - 4.0f,
                                 isDrag ? 1.0f : 0.94f, isDrag ? 0.90f : 0.97f, isDrag ? 0.36f : 1.0f, 0.95f);
                }
                curX += pw;
            }
            // Live floating rounded dark-glass millisecond tooltip while dragging a phoneme boundary
            if (_draggingPhonemeSep >= 0) {
                const size_t s = static_cast<size_t>(_draggingPhonemeSep);
                if (s + 1 < sn.phonemes.size() && sn.phoneme_ratios.size() == sn.phonemes.size()) {
                    const double noteMs = (static_cast<double>(sn.raw.duration_ticks) / 480.0) * (60000.0 / std::max(10.0, _bpm));
                    const int msA = static_cast<int>(std::lround(noteMs * sn.phoneme_ratios[s]));
                    const int msB = static_cast<int>(std::lround(noteMs * sn.phoneme_ratios[s + 1]));
                    activePhonemeTooltip = [NSString stringWithFormat:@"%s: %dms  |  %s: %dms",
                                            sn.phonemes[s].c_str(), msA,
                                            sn.phonemes[s + 1].c_str(), msB];
                    const float tipW = std::max(168.0f, static_cast<float>([activePhonemeTooltip length]) * 6.2f + 18.0f);
                    const float tipH = 20.0f;
                    const float noteY = gridTop + static_cast<float>(_maxMidi - sn.raw.midi_note) * rowH;
                    const float tipX = std::clamp(dragSepX - tipW * 0.5f, keyW + 4.0f, W - tipW - 4.0f);
                    const float tipY = std::max(gridTop + 2.0f, noteY - tipH - 6.0f);
                    tooltipRect = CGRectMake(tipX, tipY, tipW, tipH);
                    append_rrect(overlayRRects, W, H, tipX, tipY, tipW, tipH, 4.5f,
                                 0.062f, 0.078f, 0.118f, 0.94f,
                                 0.961f, 0.740f, 0.280f, 0.88f, 1.0f, 0.40f);
                }
            }
        }
    }

    // 6. Bottom Vocal Expression Lane Deck (Tension / Breathiness / Dynamics / Gender)
    push_rect(0, laneTop, W, laneH, 0.065f, 0.075f, 0.105f, 1.0f);
    push_rect(0, laneTop, W, 1.5f, 0.22f, 0.28f, 0.40f, 1.0f);
    push_rect(0, laneTop, keyW, laneH, 0.055f, 0.065f, 0.092f, 1.0f);

    // 7 Vocal Expression Lane Selector Tabs (restrained matte charcoal SDF pills + LED dot + active accent bar)
    const float tabStep = 66.0f;
    for (int l = 0; l < kNumExprLanes; ++l) {
        bool act = (static_cast<int>(_activeLane) == l);
        float tx = keyW + 6.0f + l * tabStep;
        float tw = tabStep - 4.0f;
        float hb = hover_boost(tx, laneTop + 3.0f, tw, 20.0f);
        push_rrect(tx, laneTop + 3.0f, tw, 20.0f, 4.5f,
                   (act ? 0.115f : 0.082f) + hb, (act ? 0.128f : 0.090f) + hb, (act ? 0.165f : 0.118f) + hb, 1.0f,
                   act ? macroCol[l][0] : (0.20f + hb), act ? macroCol[l][1] : (0.23f + hb), act ? macroCol[l][2] : (0.30f + hb), act ? 0.72f : 0.50f,
                   1.0f, act ? 0.35f : 0.15f);
        push_led(tx + 8.5f, laneTop + 13.0f, 2.6f, macroCol[l][0], macroCol[l][1], macroCol[l][2], act);
        if (act) {
            push_rrect(tx + 4.0f, laneTop + 21.0f, tw - 8.0f, 2.0f, 1.0f,
                       macroCol[l][0], macroCol[l][1], macroCol[l][2], 1.0f,
                       0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f);
        }
    }
    // 5 One-click Vocal Articulation Preset pills: Belt / Leg / Brth / Grwl / Fals (restrained matte charcoal)
    if (W >= 960.0f) {
        float px0 = keyW + 6.0f + kNumExprLanes * tabStep + 8.0f;
        for (int p = 0; p < 5; ++p) {
            bool pact = (_activePresetIdx == p);
            float px = px0 + p * 48.0f;
            float hb = hover_boost(px, laneTop + 3.0f, 44.0f, 20.0f);
            push_rrect(px, laneTop + 3.0f, 44.0f, 20.0f, 4.5f,
                       (pact ? 0.135f : 0.082f) + hb, (pact ? 0.125f : 0.090f) + hb, (pact ? 0.195f : 0.118f) + hb, 1.0f,
                       pact ? 0.220f : (0.20f + hb), pact ? 0.741f : (0.23f + hb), pact ? 0.973f : (0.30f + hb), pact ? 0.78f : 0.50f,
                       1.0f, pact ? 0.35f : 0.15f);
            if (pact) {
                push_rrect(px + 6.0f, laneTop + 21.0f, 32.0f, 2.0f, 1.0f,
                           0.220f, 0.741f, 0.973f, 1.0f,
                           0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f);
            }
        }
    }
    // Secondary [PHONEMES] pill (matte charcoal + amber border & LED) & Single Hero Primary CTA [RENDER ANE] (solid ANE Emerald!)
    {
        float hbPh = hover_boost(W - 226.0f, laneTop + 3.0f, 108.0f, 20.0f);
        push_rrect(W - 226.0f, laneTop + 3.0f, 108.0f, 20.0f, 5.0f,
                   0.082f + hbPh, 0.090f + hbPh, 0.118f + hbPh, 1.0f,
                   0.961f, 0.620f, 0.043f, 0.68f + hbPh, 1.0f, 0.30f);
        push_led(W - 214.0f, laneTop + 13.0f, 2.8f, 0.961f, 0.620f, 0.043f, true);

        float hbRen = hover_boost(W - 110.0f, laneTop + 3.0f, 98.0f, 20.0f);
        push_rrect(W - 110.0f, laneTop + 3.0f, 98.0f, 20.0f, 5.0f,
                   std::min(1.0f, 0.063f + hbRen), std::min(1.0f, 0.725f + hbRen), std::min(1.0f, 0.506f + hbRen), 1.0f,
                   0.24f, 0.92f, 0.68f, 0.90f, 1.0f, 0.85f);
    }

    // Paint active expression curve with 25% / 50% / 75% subtle horizontal guides
    const int li = static_cast<int>(_activeLane);
    const auto& curve = _exprCurves[li];
    const float laneBodyTop = laneTop + 26.0f;
    const float laneInnerH = laneH - 32.0f;
    push_rect(keyW, laneBodyTop + laneInnerH * 0.25f, W - keyW, 0.6f, 0.12f, 0.15f, 0.21f, 1.0f);
    push_rect(keyW, laneBodyTop + laneInnerH * 0.50f, W - keyW, 0.9f, 0.18f, 0.22f, 0.31f, 1.0f);
    push_rect(keyW, laneBodyTop + laneInnerH * 0.75f, W - keyW, 0.6f, 0.12f, 0.15f, 0.21f, 1.0f);

    int i0 = std::max(0, static_cast<int>(std::floor(_scrollX * kExprResolution)));
    int i1 = std::min(static_cast<int>(curve.size()) - 1,
                      static_cast<int>(std::ceil((_scrollX + (W - keyW) / _pxPerBeat) * kExprResolution)));
    for (int i = i0; i < i1; ++i) {
        float x0 = keyW + (static_cast<float>(i) / kExprResolution - _scrollX) * _pxPerBeat;
        float x1 = keyW + (static_cast<float>(i + 1) / kExprResolution - _scrollX) * _pxPerBeat;
        float y0 = laneBodyTop + (1.0f - curve[static_cast<size_t>(i)]) * laneInnerH;
        float y1 = laneBodyTop + (1.0f - curve[static_cast<size_t>(i + 1)]) * laneInnerH;
        if (x0 < keyW || x1 > W) continue;
        // Multi-band soft vertical gradient glow under curve
        const float topY = std::min(y0, y1);
        const float fillH = (laneBodyTop + laneInnerH) - topY;
        const float segW = std::max(1.0f, x1 - x0);
        push_rect(x0, topY, segW, fillH * 0.45f, macroCol[li][0], macroCol[li][1], macroCol[li][2], 0.20f);
        push_rect(x0, topY + fillH * 0.45f, segW, fillH * 0.55f, macroCol[li][0], macroCol[li][1], macroCol[li][2], 0.08f);
        push_seg(x0, y0, x1, y1, 5.0f, macroCol[li][0], macroCol[li][1], macroCol[li][2], 0.18f);
        push_seg(x0, y0, x1, y1, 2.2f, macroCol[li][0], macroCol[li][1], macroCol[li][2], 0.98f);
    }

    // 6.5 Live DAW Transport Playhead Cursor (synced to Ableton Live ProcessContext::projectTimeMusic)
    if (_dawConnected && (_dawPlaying || _dawBeat > 0.001)) {
        float px = keyW + (static_cast<float>(_dawBeat) - _scrollX) * _pxPerBeat;
        if (px >= keyW && px <= W) {
            push_rect(px - 4.0f, gridTop, 8.0f, (H - footerH) - gridTop, 0.35f, 0.88f, 1.0f, 0.14f);
            push_rect(px - 1.0f, gridTop, 2.0f, (H - footerH) - gridTop, 0.92f, 0.98f, 1.0f, 0.95f);
            push_rect(px - 5.0f, gridTop, 10.0f, 6.0f, 0.26f, 0.92f, 0.72f, 1.0f);
        }
    }

    // 7. Footer Status Bar
    push_rect(0, H - footerH, W, footerH, 0.05f, 0.06f, 0.085f, 1.0f);

    // 8. Submit Metal Draw Call (unified encoder for flat verts, SDF rounded rects, mid F0, LEDs & overlay)
    _lastVerts = std::move(verts);
    _lastMidVerts = std::move(midVerts);
    _lastRRectVerts = std::move(rrects);
    _lastOverlayRRectVerts = std::move(overlayRRects);
    _lastSdfVerts = std::move(sdfs);
    _lastOverlayVerts = std::move(overlayVerts);
    [self syncMetalDrawableSize];
    id<CAMetalDrawable> drawable = [_metalLayer nextDrawable];
    if (!drawable) {
        KUSEU_LOG_THROTTLED(Warn, 5000, "ui", "next_drawable_nil", "CAMetalLayer nextDrawable returned nil");
        return;
    }
    static bool s_logged_first = false;
    if (!s_logged_first) {
        s_logged_first = true;
        char kv[160];
        std::snprintf(kv, sizeof(kv), "\"w\":%.0f,\"h\":%.0f,\"dw\":%.0f,\"dh\":%.0f,\"verts\":%zu,\"notes\":%zu",
                      W, H, _metalLayer.drawableSize.width, _metalLayer.drawableSize.height,
                      _lastVerts.size(), _notes.size());
        KUSEU_LOG_KV(Info, "ui", "metal_frame_ok", "", 0, kv);
    }

    MTLRenderPassDescriptor* rp = [MTLRenderPassDescriptor renderPassDescriptor];
    rp.colorAttachments[0].texture = drawable.texture;
    rp.colorAttachments[0].loadAction = MTLLoadActionClear;
    rp.colorAttachments[0].storeAction = MTLStoreActionStore;
    rp.colorAttachments[0].clearColor = MTLClearColorMake(0.075, 0.080, 0.098, 1.0);

    id<MTLCommandBuffer> cb = [_queue commandBuffer];
    id<MTLRenderCommandEncoder> enc = [cb renderCommandEncoderWithDescriptor:rp];
    [self encodeCurrentFrameToEncoder:enc];
    [enc endEncoding];
    [cb presentDrawable:drawable];
    [cb commit];

    // 9. Expressive Hero Wide, Condensed Rack & Tabular Monospace Typography Overlay
    [CATransaction begin];
    [CATransaction setDisableActions:YES];
    _metalLayer.sublayers = nil;

    auto add_txt = [&](NSString* s, CGRect f, CGFloat sz, NSColor* col, BOOL bold) {
        [self addLabel:s frame:f size:sz color:col role:(bold ? FontRole::BodyBold : FontRole::Body) align:NSTextAlignmentLeft kern:0.0];
    };
    auto add_hero = [&](NSString* s, CGRect f, CGFloat sz, NSColor* col) {
        [self addLabel:s frame:f size:sz color:col role:FontRole::HeroWide align:NSTextAlignmentLeft kern:2.4];
    };
    auto add_cond = [&](NSString* s, CGRect f, CGFloat sz, NSColor* col, NSTextAlignment align = NSTextAlignmentCenter, BOOL bold = NO) {
        [self addLabel:s frame:f size:sz color:col role:(bold ? FontRole::CondensedBold : FontRole::Condensed) align:align kern:0.8];
    };
    auto add_mono = [&](NSString* s, CGRect f, CGFloat sz, NSColor* col, NSTextAlignment align = NSTextAlignmentLeft, BOOL bold = NO) {
        [self addLabel:s frame:f size:sz color:col role:(bold ? FontRole::TabularMonoBold : FontRole::TabularMono) align:align kern:0.0];
    };

    // Header labels: Avatar, Hero Wide KU-SEU wordmark, tabular version, subtitle
    add_cond(@"CH", CGRectMake(12, 16, 28, 16), 10.5, [NSColor colorWithRed:0.220 green:0.741 blue:0.973 alpha:1.0], NSTextAlignmentCenter, YES);
    add_hero(@"KU-SEU", CGRectMake(48, 6, 108, 18), 13.5, [NSColor colorWithWhite:0.97 alpha:1.0]);
#if defined(KUSEU_IS_DEV) && KUSEU_IS_DEV
    add_mono([NSString stringWithFormat:@"DEV · v%s", KUSEU_VERSION_STRING],
             CGRectMake(160, 9.5, 110, 14), 9.5, [NSColor colorWithRed:0.961 green:0.620 blue:0.043 alpha:1.0], NSTextAlignmentLeft, YES);
#else
    add_mono([NSString stringWithFormat:@"v%s", KUSEU_VERSION_STRING],
             CGRectMake(160, 9.5, 76, 14), 9.5, [NSColor colorWithWhite:0.52 alpha:1.0], NSTextAlignmentLeft, NO);
#endif
    NSString* dirtyDot = _dirty ? @" ●" : @"";
    NSString* dawSuffix = _dawConnected
        ? (_dawPlaying ? @"  ·  DAW SYNC ▶" : @"  ·  DAW SYNC")
        : @"";
    const float subTitleW = (W >= 920.0f) ? 402.0f : std::max(240.0f, W - 395.0f);
    add_mono([NSString stringWithFormat:@"%@ ▾  ·  %@%@  ·  %.1f BPM%@",
              [NSString stringWithUTF8String:_activeVoiceColor.c_str()],
              [NSString stringWithUTF8String:_projectName.c_str()], dirtyDot, _bpm, dawSuffix],
             CGRectMake(48, 26, subTitleW, 15), 9.5,
             _dawPlaying ? [NSColor colorWithRed:0.063 green:0.725 blue:0.506 alpha:1.0]
                         : [NSColor colorWithWhite:0.70 alpha:1.0], NSTextAlignmentLeft, NO);
    add_cond(_autoRendering ? @"ANE M6 · AUTO-RENDERING..." : @"ANE M6 · 7.09 TFLOPS · 131X RT",
             CGRectMake(W - 211, 16, 194, 15), 9.5,
             _autoRendering ? [NSColor colorWithRed:0.98 green:0.74 blue:0.24 alpha:1.0]
                            : [NSColor colorWithRed:0.24 green:0.92 blue:0.68 alpha:1.0], NSTextAlignmentLeft, YES);

    // Segmented Tool labels: SELECT | PITCH | LYRIC
    {
        const float segW = 215.0f / 3.0f;
        NSArray<NSString*>* toolLabels = @[@"SELECT", @"PITCH", @"LYRIC"];
        for (int t = 0; t < 3; ++t) {
            bool active = (static_cast<int>(_tool) == t);
            add_cond(toolLabels[t], CGRectMake(14.5f + t * segW, headerH + 10.5f, segW, 14), 10.0,
                     active ? [NSColor colorWithRed:0.86 green:0.96 blue:1.0 alpha:1.0]
                            : [NSColor colorWithWhite:0.62 alpha:1.0], NSTextAlignmentCenter, active);
        }
    }

    // Macro slider labels (Condensed uppercase name on left + Tabular Mono readout on right)
    NSArray<NSString*>* macroNames = @[@"TENSION", @"BREATH", @"EXPRESSION", @"PITCH"];
    for (int i = 0; i < 4; ++i) {
        float x = mx0 + i * (mw + 8.0f);
        NSString* valStr = (i == 3)
            ? [NSString stringWithFormat:@"%+.1fst", (_macros[i] - 0.5f) * 24.0f]
            : [NSString stringWithFormat:@"%.0f%%", _macros[i] * 100.0f];
        [self addLabel:macroNames[i]
                 frame:CGRectMake(x + 6.0f, headerH + 6.5f, mw * 0.62f, 13.0f)
                  size:8.5
                 color:[NSColor colorWithWhite:0.74 alpha:1.0]
                  role:FontRole::Condensed
                 align:NSTextAlignmentLeft
                  kern:0.5];
        add_mono(valStr, CGRectMake(x + mw * 0.56f, headerH + 6.5f, mw * 0.44f - 6.0f, 13.0f), 8.5,
                 [NSColor colorWithWhite:0.94 alpha:1.0], NSTextAlignmentRight, YES);
    }

    // Unified Segmented Switcher labels: STUDIO | TIMBRE
    if (W >= 920.0f) {
        add_cond(@"STUDIO", CGRectMake(462.5f, 16.5f, 55.5f, 14.0f), 9.5,
                 [NSColor colorWithRed:0.86 green:0.96 blue:1.0 alpha:1.0], NSTextAlignmentCenter, YES);
        add_cond(@"TIMBRE", CGRectMake(518.0f, 16.5f, 55.5f, 14.0f), 9.5,
                 [NSColor colorWithWhite:0.60 alpha:1.0], NSTextAlignmentCenter, NO);
    }

    // Live Broadcast LUFS badge right beside the 12-segment dBFS LED meter
    if (W >= 820.0f) {
        NSString* stdTag = (_loudnessStd == "ebu_r128") ? @"R128"
                         : (_loudnessStd == "gyt_262")  ? @"GY262"
                         : (_loudnessStd == "atsc_a85") ? @"A85"
                         : (_loudnessStd == "streaming")? @"STRM"
                         : @"STEM";
        add_cond([NSString stringWithFormat:@"%@ %.0f", stdTag, _lastLufs],
                 CGRectMake(W - 422.0f, 16.5f, 68.0f, 14.0f), 9.5,
                 [NSColor colorWithRed:0.62 green:0.78 blue:0.94 alpha:0.90], NSTextAlignmentRight, YES);
    }

    // Snap Grid (1/4, 1/8, 1/16, OFF), Quality (ULT/LQ/MQ/HQ), FOLLOW & Zoom (- / +) labels
    NSArray<NSString*>* snapLabels = @[@"1/4", @"1/8", @"1/16", @"OFF"];
    add_mono(snapLabels[_snapGrid % 4], CGRectMake(W - 220.0f, headerH + 10.5f, 32.0f, 14.0f), 9.5,
             _snapGrid == 3 ? [NSColor colorWithWhite:0.60 alpha:1.0]
                            : [NSColor colorWithRed:0.78 green:0.94 blue:1.0 alpha:1.0], NSTextAlignmentCenter, YES);
    NSArray<NSString*>* qLabels = @[@"ULT", @"LQ", @"MQ", @"HQ"];
    add_cond(qLabels[_renderQuality % 4], CGRectMake(W - 165.0f, headerH + 10.5f, 25.0f, 14.0f), 9.5,
             _renderQuality == 0 ? [NSColor colorWithRed:0.42 green:0.88 blue:1.0 alpha:1.0]
                                 : (_renderQuality == 3 ? [NSColor colorWithRed:0.32 green:0.94 blue:0.72 alpha:1.0]
                                                        : [NSColor colorWithRed:0.98 green:0.74 blue:0.24 alpha:1.0]),
             NSTextAlignmentCenter, YES);
    add_cond(@"FOLLOW", CGRectMake(W - 117.0f, headerH + 10.5f, 43.0f, 14.0f), 9.5,
             _followPlayhead ? [NSColor colorWithRed:0.78 green:0.95 blue:1.0 alpha:1.0]
                             : [NSColor colorWithWhite:0.58 alpha:1.0], NSTextAlignmentCenter, _followPlayhead);
    add_mono(@"−", CGRectMake(W - 68.0f, headerH + 8.5f, 26.0f, 16.0f), 12.5, [NSColor colorWithWhite:0.86 alpha:1.0], NSTextAlignmentCenter, YES);
    add_mono(@"+", CGRectMake(W - 38.0f, headerH + 8.5f, 26.0f, 16.0f), 12.5, [NSColor colorWithWhite:0.86 alpha:1.0], NSTextAlignmentCenter, YES);

    // Bar/Beat Ruler labels (Condensed uppercase)
    add_cond(@"BAR", CGRectMake(12, rulerTop + 4, 36, 12), 8.5, [NSColor colorWithWhite:0.50 alpha:1.0], NSTextAlignmentLeft, YES);
    for (int b = static_cast<int>(std::floor(_scrollX)); b <= static_cast<int>(std::ceil(_scrollX + (W - keyW) / _pxPerBeat)); ++b) {
        if (b % 4 != 0) continue;
        float x = keyW + (static_cast<float>(b) - _scrollX) * _pxPerBeat;
        if (x < keyW || x > W - 36.0f) continue;
        add_cond([NSString stringWithFormat:@"BAR %d", b / 4 + 1],
                 CGRectMake(x + 4.0f, rulerTop + 4.0f, 48.0f, 13.0f), 9.0,
                 [NSColor colorWithRed:0.62 green:0.74 blue:0.92 alpha:0.90], NSTextAlignmentLeft, YES);
    }

    // Piano key C-note labels
    for (int m = _minMidi; m <= _maxMidi; ++m) {
        if (m % 12 == 0 || m == 61 || m == 73) { // C4/C5 + Db4/Db5 (Our Time tonic!)
            float y = gridTop + static_cast<float>(_maxMidi - m) * rowH + 1.0f;
            add_mono([NSString stringWithUTF8String:midi_name(m).c_str()],
                     CGRectMake(6, y, 42, 13), 9.0,
                     is_black_key(m) ? [NSColor colorWithRed:0.220 green:0.741 blue:0.973 alpha:1.0]
                                     : [NSColor colorWithWhite:0.22 alpha:1.0], NSTextAlignmentLeft, YES);
        }
    }

    // Lyrics & phoneme chips on visible notes
    NSRect selStripR = (_selectedNote >= 0 && static_cast<size_t>(_selectedNote) < _notes.size())
                           ? [self expandedPhonemeStripRectForNote:_selectedNote W:W H:H]
                           : NSZeroRect;
    for (int i = 0; i < static_cast<int>(_notes.size()); ++i) {
        const auto& vn = _notes[static_cast<size_t>(i)];
        float x = keyW + (static_cast<float>(vn.raw.position_ticks) / 480.0f - _scrollX) * _pxPerBeat;
        float w = (static_cast<float>(vn.raw.duration_ticks) / 480.0f) * _pxPerBeat;
        if (x < keyW - 4.0f || x > W - 24.0f) continue;
        if (vn.raw.midi_note < _minMidi || vn.raw.midi_note > _maxMidi) continue;
        float y = gridTop + static_cast<float>(_maxMidi - vn.raw.midi_note) * rowH;

        if (!vn.raw.lyric.empty()) {
            CGRect lyrRect = CGRectMake(x + 2, y + 2, std::max(20.0f, w - 2.0f), 14);
            if (i == _selectedNote || NSIsEmptyRect(selStripR) || !CGRectIntersectsRect(lyrRect, NSRectToCGRect(selStripR))) {
                CGFloat lyrFont = (w < 34.0f) ? 8.8 : 10.2;
                add_txt([NSString stringWithUTF8String:vn.raw.lyric.c_str()],
                        lyrRect, lyrFont, [NSColor whiteColor], YES);
            }
        }
        // Compact phoneme readout right below wide non-selected notes (selected note uses 18px interactive strip)
        if (i != _selectedNote && w >= 42.0f) {
            CGRect phRect = CGRectMake(x + 4, y + rowH + 1, std::max(44.0f, w + 10.0f), 12);
            if (NSIsEmptyRect(selStripR) || !CGRectIntersectsRect(phRect, NSRectToCGRect(selStripR))) {
                std::string phLine;
                for (size_t p = 0; p < vn.phonemes.size(); ++p) {
                    auto sl = vn.phonemes[p].find('/');
                    if (p > 0) phLine += " ";
                    phLine += (sl != std::string::npos) ? vn.phonemes[p].substr(sl + 1) : vn.phonemes[p];
                }
                add_txt([NSString stringWithUTF8String:phLine.c_str()],
                        phRect,
                        8.5, [NSColor colorWithRed:0.96 green:0.78 blue:0.38 alpha:0.92], NO);
            }
        }
    }

    // Selected note 18px expanded phoneme timing strip labels + live ms tooltip
    if (_selectedNote >= 0 && static_cast<size_t>(_selectedNote) < _notes.size()) {
        const auto& sn = _notes[static_cast<size_t>(_selectedNote)];
        NSRect stripR = [self expandedPhonemeStripRectForNote:_selectedNote W:W H:H];
        if (!NSIsEmptyRect(stripR) && !sn.phonemes.empty()) {
            float curX = static_cast<float>(stripR.origin.x);
            const float sy = static_cast<float>(stripR.origin.y);
            const float sw = static_cast<float>(stripR.size.width);
            for (size_t p = 0; p < sn.phonemes.size(); ++p) {
                float frac = (sn.phoneme_ratios.size() == sn.phonemes.size())
                                 ? sn.phoneme_ratios[p]
                                 : (1.0f / static_cast<float>(sn.phonemes.size()));
                float pw = sw * frac;
                if (pw >= 12.0f) {
                    auto sl = sn.phonemes[p].find('/');
                    std::string core = (sl != std::string::npos) ? sn.phonemes[p].substr(sl + 1) : sn.phonemes[p];
                    add_txt([NSString stringWithUTF8String:core.c_str()],
                            CGRectMake(curX + 3.0f, sy + 3.0f, std::max(10.0f, pw - 5.0f), 13.0f),
                            9.5, [NSColor colorWithRed:0.05 green:0.06 blue:0.08 alpha:1.0], YES);
                }
                curX += pw;
            }
        }
        if (activePhonemeTooltip && !CGRectIsEmpty(tooltipRect)) {
            add_mono(activePhonemeTooltip,
                     CGRectMake(tooltipRect.origin.x + 8.0f, tooltipRect.origin.y + 4.0f,
                                tooltipRect.size.width - 12.0f, 14.0f),
                     9.5, [NSColor colorWithRed:1.0 green:0.90 blue:0.52 alpha:1.0], NSTextAlignmentCenter, YES);
        }
    }

    // 7 Expression lane tab labels + active lane readout in left gutter
    NSArray<NSString*>* laneNames = @[@"TENSION", @"BREATH", @"DYN", @"GENDER", @"GROWL", @"FALS", @"VOIC"];
    add_cond(@"EXPR", CGRectMake(12, laneTop + 7, 40, 13), 9.0, [NSColor colorWithWhite:0.55 alpha:1.0], NSTextAlignmentLeft, YES);
    const int sampleIdx = std::clamp(static_cast<int>(_scrollX * kExprResolution), 0, static_cast<int>(curve.size()) - 1);
    const int pct = static_cast<int>(std::lround(curve[static_cast<size_t>(sampleIdx)] * 100.0f));
    add_cond(laneNames[li], CGRectMake(6, laneBodyTop + 12, 48, 13), 8.5,
             [NSColor colorWithRed:macroCol[li][0] green:macroCol[li][1] blue:macroCol[li][2] alpha:0.95], NSTextAlignmentLeft, YES);
    add_mono([NSString stringWithFormat:@"%d%%", pct], CGRectMake(6, laneBodyTop + 26, 48, 13), 9.0,
             [NSColor colorWithWhite:0.86 alpha:1.0], NSTextAlignmentLeft, YES);

    for (int l = 0; l < kNumExprLanes; ++l) {
        bool act = (static_cast<int>(_activeLane) == l);
        add_cond(laneNames[l], CGRectMake(keyW + 20.0f + l * tabStep, laneTop + 6.5f, tabStep - 22.0f, 14.0f),
                 9.0, act ? [NSColor whiteColor] : [NSColor colorWithWhite:0.60 alpha:1.0], NSTextAlignmentLeft, act);
    }
    if (W >= 960.0f) {
        NSArray<NSString*>* presetLabels = @[@"BELT", @"LEG", @"BRTH", @"GRWL", @"FALS"];
        float px0 = keyW + 6.0f + kNumExprLanes * tabStep + 8.0f;
        for (int p = 0; p < 5; ++p) {
            bool pact = (_activePresetIdx == p);
            add_cond(presetLabels[p], CGRectMake(px0 + p * 48.0f, laneTop + 6.5f, 44.0f, 14.0f),
                     9.0, pact ? [NSColor colorWithRed:0.78 green:0.94 blue:1.0 alpha:1.0]
                               : [NSColor colorWithWhite:0.64 alpha:1.0], NSTextAlignmentCenter, pact);
        }
    }
    add_cond(@"PHONEMES ▾", CGRectMake(W - 208.0f, laneTop + 6.5f, 84.0f, 14.0f),
             9.5, [NSColor colorWithRed:0.98 green:0.76 blue:0.28 alpha:1.0], NSTextAlignmentCenter, YES);
    add_cond(@"RENDER ANE", CGRectMake(W - 110.0f, laneTop + 6.5f, 98.0f, 14.0f),
             9.5, [NSColor colorWithRed:0.03 green:0.11 blue:0.08 alpha:1.0], NSTextAlignmentCenter, YES);

    // Selected note vocal inspector in footer
    NSString* footerMsg = @"Double-click any note to edit lyric (live re-phonemize)  ·  Drag expression lane to paint  ·  Option+Scroll to zoom";
    if (_selectedNote >= 0 && static_cast<size_t>(_selectedNote) < _notes.size()) {
        const auto& sn = _notes[static_cast<size_t>(_selectedNote)];
        std::string phs;
        for (size_t p = 0; p < sn.phonemes.size(); ++p) {
            if (p > 0) phs += " · ";
            phs += sn.phonemes[p];
        }
        footerMsg = [NSString stringWithFormat:@"Note #%d  \"%@\"  (%@)  |  Phonemes: [%@]  |  Pitch Bend: %+.2f st  |  Double-click lyric to edit",
                     _selectedNote + 1,
                     [NSString stringWithUTF8String:sn.raw.lyric.c_str()],
                     [NSString stringWithUTF8String:midi_name(sn.raw.midi_note).c_str()],
                     [NSString stringWithUTF8String:phs.c_str()],
                     sn.pitch_offset];
    }
    add_mono(footerMsg, CGRectMake(12, H - footerH + 6, W - 24, 15), 9.5, [NSColor colorWithWhite:0.68 alpha:1.0], NSTextAlignmentLeft, NO);

    [CATransaction commit];
}

- (BOOL)saveScreenshotToPath:(NSString*)path {
    if (!_device || !_queue || !_pipeline || !_metalLayer) return NO;
    [self syncMetalDrawableSize];
    [self renderFrame];

    const NSUInteger pw = static_cast<NSUInteger>(_metalLayer.drawableSize.width);
    const NSUInteger ph = static_cast<NSUInteger>(_metalLayer.drawableSize.height);
    const CGFloat scale = _metalLayer.contentsScale > 0 ? _metalLayer.contentsScale : 2.0;
    if (pw < 10 || ph < 10) return NO;

    MTLTextureDescriptor* td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm
                                                                                  width:pw
                                                                                 height:ph
                                                                              mipmapped:NO];
    td.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
    td.storageMode = MTLStorageModeShared;
    id<MTLTexture> tex = [_device newTextureWithDescriptor:td];
    if (!tex) return NO;

    MTLRenderPassDescriptor* rp = [MTLRenderPassDescriptor renderPassDescriptor];
    rp.colorAttachments[0].texture = tex;
    rp.colorAttachments[0].loadAction = MTLLoadActionClear;
    rp.colorAttachments[0].storeAction = MTLStoreActionStore;
    rp.colorAttachments[0].clearColor = MTLClearColorMake(0.075, 0.080, 0.098, 1.0);

    id<MTLCommandBuffer> cb = [_queue commandBuffer];
    id<MTLRenderCommandEncoder> enc = [cb renderCommandEncoderWithDescriptor:rp];
    [self encodeCurrentFrameToEncoder:enc];
    [enc endEncoding];
    [cb commit];
    [cb waitUntilCompleted];

    std::vector<uint8_t> pixels(pw * ph * 4);
    [tex getBytes:pixels.data() bytesPerRow:pw * 4 fromRegion:MTLRegionMake2D(0, 0, pw, ph) mipmapLevel:0];

    CGColorSpaceRef cs = CGColorSpaceCreateDeviceRGB();
    CGContextRef ctx = CGBitmapContextCreate(
        pixels.data(), pw, ph, 8, pw * 4, cs,
        static_cast<uint32_t>(kCGBitmapByteOrder32Little) |
        static_cast<uint32_t>(kCGImageAlphaPremultipliedFirst));
    CGColorSpaceRelease(cs);
    if (!ctx) return NO;

    // Composite CoreAnimation CATextLayer sublayers in top-down coordinates
    CGContextSaveGState(ctx);
    CGContextTranslateCTM(ctx, 0, static_cast<CGFloat>(ph));
    CGContextScaleCTM(ctx, scale, -scale);
    for (CALayer* sub in _metalLayer.sublayers) {
        CGContextSaveGState(ctx);
        CGContextTranslateCTM(ctx, sub.frame.origin.x, sub.frame.origin.y);
        [sub renderInContext:ctx];
        CGContextRestoreGState(ctx);
    }
    CGContextRestoreGState(ctx);

    CGImageRef cgImg = CGBitmapContextCreateImage(ctx);
    CGContextRelease(ctx);
    if (!cgImg) return NO;

    NSBitmapImageRep* rep = [[NSBitmapImageRep alloc] initWithCGImage:cgImg];
    CGImageRelease(cgImg);
    NSData* png = [rep representationUsingType:NSBitmapImageFileTypePNG properties:@{}];
    return [png writeToFile:path atomically:YES];
}

@end

namespace kuseu::vst3 {

using namespace Steinberg;

namespace {
const Steinberg::ViewRect kStudioViewRect(0, 0, 1020, 620);
}

KuSeuMetalView::KuSeuMetalView(Steinberg::Vst::EditController* controller)
    : CPluginView(&kStudioViewRect), controller_(controller) {}

KuSeuMetalView::~KuSeuMetalView() {
    removed();
}

tresult PLUGIN_API KuSeuMetalView::isPlatformTypeSupported(FIDString type) {
    if (type && std::strcmp(type, kPlatformTypeNSView) == 0) {
        return kResultTrue;
    }
    return kResultFalse;
}

tresult PLUGIN_API KuSeuMetalView::attached(void* parent, FIDString type) {
    if (!parent || isPlatformTypeSupported(type) != kResultTrue) return kResultFalse;

    NSView* parentView = (__bridge NSView*)parent;
    parentView.wantsLayer = YES;
    NSRect frame = NSMakeRect(0, 0, rect.getWidth(), rect.getHeight());
    KuSeuVocalStudioView* view = [[KuSeuVocalStudioView alloc] initWithFrame:frame controller:controller_];
    view.autoresizingMask = NSViewWidthSizable | NSViewHeightSizable;
    [parentView addSubview:view];
    [view syncMetalDrawableSize];
    [view renderFrame];
    ns_view_ = (__bridge_retained void*)view;
    return CPluginView::attached(parent, type);
}

tresult PLUGIN_API KuSeuMetalView::removed() {
    if (ns_view_) {
        KuSeuVocalStudioView* view = (__bridge_transfer KuSeuVocalStudioView*)ns_view_;
        [view removeFromSuperview];
        ns_view_ = nullptr;
    }
    return CPluginView::removed();
}

tresult PLUGIN_API KuSeuMetalView::onSize(ViewRect* newSize) {
    if (newSize && ns_view_) {
        KuSeuVocalStudioView* view = (__bridge KuSeuVocalStudioView*)ns_view_;
        [view setFrame:NSMakeRect(0, 0, newSize->getWidth(), newSize->getHeight())];
        [view syncMetalDrawableSize];
        [view renderFrame];
    }
    return CPluginView::onSize(newSize);
}

tresult PLUGIN_API KuSeuMetalView::checkSizeConstraint(ViewRect* r) {
    if (!r) return kInvalidArgument;
    constexpr int32 kMinW = 760, kMinH = 460;
    constexpr int32 kMaxW = 2400, kMaxH = 1500;
    if (r->right - r->left < kMinW) r->right = r->left + kMinW;
    if (r->bottom - r->top < kMinH) r->bottom = r->top + kMinH;
    if (r->right - r->left > kMaxW) r->right = r->left + kMaxW;
    if (r->bottom - r->top > kMaxH) r->bottom = r->top + kMaxH;
    return kResultTrue;
}

bool KuSeuMetalView::save_screenshot(const char* png_path) {
    if (!ns_view_ || !png_path) return false;
    KuSeuVocalStudioView* view = (__bridge KuSeuVocalStudioView*)ns_view_;
    return [view saveScreenshotToPath:[NSString stringWithUTF8String:png_path]] == YES;
}

void KuSeuMetalView::set_view_mode(int mode) {
    if (!ns_view_) return;
    KuSeuVocalStudioView* view = (__bridge KuSeuVocalStudioView*)ns_view_;
    [view setViewMode:mode];
}

} // namespace kuseu::vst3
