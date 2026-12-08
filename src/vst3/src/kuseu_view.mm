#import <AppKit/AppKit.h>
#import <Metal/Metal.h>
#import <QuartzCore/QuartzCore.h>

#include "kuseu_view.hpp"
#include "kuseu/agent/agent_server.hpp"
#include "kuseu/diffsinger/ustx.hpp"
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
enum class ExprLane { Tension = 0, Breathiness = 1, Dynamics = 2, Gender = 3 };

struct VocalNote {
    kuseu::diffsinger::UstxNote raw;
    std::vector<std::string> phonemes;
    std::vector<float> phoneme_ratios;
    float vibrato_depth = 0.28f; // semitones
    float pitch_offset = 0.0f;   // user sculpted pitch bend (semitones)
};

constexpr int kExprResolution = 4; // 4 control points per beat
constexpr int kMaxBeats = 380;

} // namespace

@interface KuSeuVocalStudioView : NSView <NSTextFieldDelegate> {
    id<MTLDevice> _device;
    id<MTLCommandQueue> _queue;
    id<MTLRenderPipelineState> _pipeline;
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

    // 4 paintable expression lanes (0..1 per quarter-beat)
    std::vector<float> _exprCurves[4];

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
    bool _dawConnected;
    bool _dawPlaying;
    double _dawBeat;
    float _meterL;
    float _meterR;
}
- (instancetype)initWithFrame:(NSRect)frame controller:(Steinberg::Vst::EditController*)ctrl;
- (void)syncMetalDrawableSize;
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
        _editingNoteIdx = -1;
        _editingPhonemes = false;
        _session = kuseu::agent::global_session();
        _lastSeenRev = 0;
        _dawConnected = false;
        _dawPlaying = false;
        _dawBeat = 0.0;
        _meterL = 0.0f;
        _meterR = 0.0f;
        _statusBanner = "Agent API :59990 Ready · Click [Phonemes] or Double-click Note";

        _macros[0] = 0.58f; // Tension (Broadway belt warmth)
        _macros[1] = 0.28f; // Breathiness
        _macros[2] = 0.88f; // Expression
        _macros[3] = 0.50f; // Pitch Shift (0 st)

        const size_t nPts = kMaxBeats * kExprResolution;
        for (int l = 0; l < 4; ++l) {
            _exprCurves[l].resize(nPts);
            for (size_t i = 0; i < nPts; ++i) {
                float b = static_cast<float>(i) / kExprResolution;
                if (l == 0) _exprCurves[l][i] = 0.55f + 0.14f * std::sin(b * 0.45f);      // Tension
                if (l == 1) _exprCurves[l][i] = 0.25f + 0.10f * std::cos(b * 0.35f);      // Breathiness
                if (l == 2) _exprCurves[l][i] = 0.72f + 0.16f * std::sin(b * 0.28f + 0.5f);// Dynamics
                if (l == 3) _exprCurves[l][i] = 0.50f;                                     // Gender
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
                std::fprintf(stderr, "[kuseu::ui] MSL compile error: %s\n",
                             err ? [[err localizedDescription] UTF8String] : "nil");
                std::fflush(stderr);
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
                    std::fprintf(stderr, "[kuseu::ui] Pipeline error: %s\n",
                                 err ? [[err localizedDescription] UTF8String] : "nil");
                    std::fflush(stderr);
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

- (void)commitInlineLyricEdit {
    if (_lyricField && _editingNoteIdx >= 0 && static_cast<size_t>(_editingNoteIdx) < _notes.size()) {
        std::string txt = [[_lyricField stringValue] UTF8String];
        if (_editingPhonemes) {
            auto vr = _phonemizer.parse_and_validate_phonemes(txt, "en");
            if (vr.valid && !vr.resolved.empty()) {
                _notes[_editingNoteIdx].phonemes.clear();
                for (const auto& s : vr.resolved) _notes[_editingNoteIdx].phonemes.push_back(s.symbol);
                _notes[_editingNoteIdx].raw.has_phoneme_override = true;
                _statusBanner = "Phonemes updated & validated OK";
                if (_session) {
                    _session->handle_http_request("POST", "/v1/phonemes/set",
                        "{\"id\":" + std::to_string(_editingNoteIdx) + ",\"phonemes\":\"" + txt + "\"}");
                }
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
    (void)obj;
    [self commitInlineLyricEdit];
    [self renderFrame];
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

- (void)mouseDown:(NSEvent*)event {
    [self commitInlineLyricEdit];
    NSPoint pt = [self convertPoint:event.locationInWindow fromView:nil];
    const float W = static_cast<float>(self.bounds.size.width);
    const float H = static_cast<float>(self.bounds.size.height);
    float headerH, subBarH, laneH, footerH, keyW;
    [self layoutMetrics:headerH subBarH:subBarH laneH:laneH footerH:footerH keyW:keyW];

    // 1. Sub-bar clicks: Tool buttons (Select / Pitch / Lyric) & Vocal Macros
    if (pt.y >= headerH && pt.y < headerH + subBarH) {
        if (pt.x >= 12 && pt.x < 78)  { _tool = ToolMode::Select;    [self renderFrame]; return; }
        if (pt.x >= 82 && pt.x < 156) { _tool = ToolMode::PitchDraw; [self renderFrame]; return; }
        if (pt.x >= 160 && pt.x < 232){ _tool = ToolMode::LyricEdit; [self renderFrame]; return; }

        // 4 interactive Vocal Macro sliders on the right of subBar
        float mx0 = 260.0f;
        float mw = std::min(125.0f, (W - mx0 - 20.0f) / 4.0f - 8.0f);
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

    // 2. Expression Lane header tabs & painting
    const float laneTop = H - footerH - laneH;
    if (pt.y >= laneTop && pt.y < H - footerH) {
        if (pt.y < laneTop + 24.0f) {
            float tx = keyW + 8.0f;
            for (int l = 0; l < 4; ++l) {
                if (pt.x >= tx + l * 96.0f && pt.x < tx + (l + 1) * 96.0f - 6.0f) {
                    _activeLane = static_cast<ExprLane>(l);
                    [self renderFrame];
                    return;
                }
            }
            // One-click [Edit Phonemes] button on right of expression tab bar
            if (pt.x >= W - 226.0f && pt.x < W - 116.0f && _selectedNote >= 0) {
                [self beginInlineEdit:_selectedNote rect:NSMakeRect(W - 320.0f, laneTop - 26.0f, 200.0f, 22.0f) phonemeMode:true];
                [self renderFrame];
                return;
            }
            // One-click [Render ANE] button
            if (pt.x >= W - 110.0f && pt.x < W - 12.0f) {
                _statusBanner = "Rendering phrase on Apple M6 ANE...";
                [self renderFrame];
                auto sess = _session;
                dispatch_async(dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^{
                    if (sess) {
                        sess->handle_http_request("POST", "/v1/render", "{\"start_note\":0,\"count\":12,\"steps\":20}");
                    }
                });
                return;
            }
        } else if (pt.x >= keyW) {
            _draggingLane = true;
            [self paintExprLaneAt:pt];
            [self renderFrame];
            return;
        }
    }

    // 3. Piano-Roll note hit-testing
    const float gridTop = headerH + subBarH;
    const float gridH = laneTop - gridTop;
    const int nKeys = _maxMidi - _minMidi + 1;
    const float rowH = gridH / static_cast<float>(nKeys);

    if (pt.y >= gridTop && pt.y < laneTop && pt.x >= keyW) {
        for (int i = 0; i < static_cast<int>(_notes.size()); ++i) {
            const auto& n = _notes[static_cast<size_t>(i)];
            float bx = keyW + (static_cast<float>(n.raw.position_ticks) / 480.0f - _scrollX) * _pxPerBeat;
            float bw = std::max(10.0f, (static_cast<float>(n.raw.duration_ticks) / 480.0f) * _pxPerBeat - 2.0f);
            float by = gridTop + static_cast<float>(_maxMidi - n.raw.midi_note) * rowH;
            if (pt.x >= bx && pt.x <= bx + bw && pt.y >= by && pt.y <= by + rowH) {
                _selectedNote = i;
                // Check if user clicked on the bottom 7px phoneme strip to drag a phoneme boundary
                if (pt.y >= by + rowH - 7.0f && n.phonemes.size() >= 2) {
                    if (_notes[i].phoneme_ratios.size() != n.phonemes.size()) {
                        _notes[i].phoneme_ratios.assign(n.phonemes.size(), 1.0f / static_cast<float>(n.phonemes.size()));
                    }
                    float relX = (static_cast<float>(pt.x) - bx) / bw;
                    float acc = 0.0f;
                    for (size_t s = 0; s + 1 < _notes[i].phoneme_ratios.size(); ++s) {
                        acc += _notes[i].phoneme_ratios[s];
                        if (std::fabs(relX - acc) < 0.14f) {
                            _draggingPhonemeSep = static_cast<int>(s);
                            [self renderFrame];
                            return;
                        }
                    }
                }
                if (event.clickCount >= 2 || _tool == ToolMode::LyricEdit) {
                    bool phMode = (event.modifierFlags & NSEventModifierFlagShift) != 0;
                    [self beginInlineEdit:i rect:NSMakeRect(bx, by, std::max(96.0f, bw), std::max(22.0f, rowH)) phonemeMode:phMode];
                } else if (_tool == ToolMode::PitchDraw) {
                    _draggingPitch = true;
                }
                [self renderFrame];
                return;
            }
        }
    }
}

- (void)mouseDragged:(NSEvent*)event {
    NSPoint pt = [self convertPoint:event.locationInWindow fromView:nil];
    const float W = static_cast<float>(self.bounds.size.width);
    if (_draggingMacro >= 0) {
        float mx0 = 260.0f;
        float mw = std::min(125.0f, (W - mx0 - 20.0f) / 4.0f - 8.0f);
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
            float bw = std::max(20.0f, (static_cast<float>(_notes[_selectedNote].raw.duration_ticks) / 480.0f) * _pxPerBeat);
            float delta = static_cast<float>(event.deltaX) / bw;
            float pairSum = ratios[s] + ratios[s + 1];
            float nextA = std::clamp(ratios[s] + delta, 0.06f, pairSum - 0.06f);
            ratios[s] = nextA;
            ratios[s + 1] = pairSum - nextA;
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
        _statusBanner = "Phoneme timing updated";
    }
    _draggingLane = false;
    _draggingPitch = false;
    _draggingPhonemeSep = -1;
    _draggingMacro = -1;
}

- (void)scrollWheel:(NSEvent*)event {
    if (event.modifierFlags & NSEventModifierFlagOption) {
        _pxPerBeat = std::clamp(_pxPerBeat + static_cast<float>(event.scrollingDeltaY) * 1.5f, 28.0f, 140.0f);
    } else {
        _scrollX = std::max(0.0f, _scrollX - static_cast<float>(event.scrollingDeltaX) * 0.045f);
    }
    [self renderFrame];
}

- (void)renderFrame {
    if (!_metalLayer || !_pipeline || !_queue) return;
    const float W = static_cast<float>(self.bounds.size.width);
    const float H = static_cast<float>(self.bounds.size.height);
    if (W < 40.0f || H < 40.0f) return;

    float headerH, subBarH, laneH, footerH, keyW;
    [self layoutMetrics:headerH subBarH:subBarH laneH:laneH footerH:footerH keyW:keyW];
    const float gridTop = headerH + subBarH;
    const float laneTop = H - footerH - laneH;
    const float gridH = laneTop - gridTop;
    const int nKeys = _maxMidi - _minMidi + 1;
    const float rowH = gridH / static_cast<float>(nKeys);

    std::vector<Vertex2D> verts;
    verts.reserve(16384);

    auto to_ndc_x = [&](float x) { return (x / W) * 2.0f - 1.0f; };
    auto to_ndc_y = [&](float y) { return 1.0f - (y / H) * 2.0f; };

    auto push_rect = [&](float x, float y, float w, float h, float r, float g, float b, float a) {
        float x0 = to_ndc_x(x), x1 = to_ndc_x(x + w);
        float y0 = to_ndc_y(y), y1 = to_ndc_y(y + h);
        verts.push_back({x0, y0, r, g, b, a});
        verts.push_back({x1, y0, r, g, b, a});
        verts.push_back({x0, y1, r, g, b, a});
        verts.push_back({x1, y0, r, g, b, a});
        verts.push_back({x1, y1, r, g, b, a});
        verts.push_back({x0, y1, r, g, b, a});
    };

    auto push_seg = [&](float x0, float y0, float x1, float y1, float thick, float r, float g, float b, float a) {
        float dx = x1 - x0, dy = y1 - y0;
        float len = std::hypot(dx, dy);
        if (len < 0.001f) return;
        float nx = -dy / len * (thick * 0.5f);
        float ny =  dx / len * (thick * 0.5f);
        float ax = to_ndc_x(x0 + nx), ay = to_ndc_y(y0 + ny);
        float bx = to_ndc_x(x0 - nx), by = to_ndc_y(y0 - ny);
        float cx = to_ndc_x(x1 + nx), cy = to_ndc_y(y1 + ny);
        float dx2 = to_ndc_x(x1 - nx), dy2 = to_ndc_y(y1 - ny);
        verts.push_back({ax, ay, r, g, b, a});
        verts.push_back({cx, cy, r, g, b, a});
        verts.push_back({bx, by, r, g, b, a});
        verts.push_back({cx, cy, r, g, b, a});
        verts.push_back({dx2, dy2, r, g, b, a});
        verts.push_back({bx, by, r, g, b, a});
    };

    // 1. Header Bar (Vocalist Identity + ANE Telemetry)
    push_rect(0, 0, W, headerH, 0.06f, 0.07f, 0.10f, 1.0f);
    push_rect(0, headerH - 1, W, 1, 0.16f, 0.21f, 0.30f, 1.0f);
    // Singer avatar pill
    push_rect(12, 9, 28, 28, 0.20f, 0.45f, 0.78f, 1.0f);
    push_rect(14, 11, 24, 24, 0.12f, 0.22f, 0.38f, 1.0f);
    // Stereo Output Peak VU Meter (L/R) beside ANE badge (visible when width >= 820)
    if (W >= 820.0f) {
        const float vuX = W - 332.0f;
        const float vuW = 86.0f;
        push_rect(vuX, 11, vuW, 24, 0.045f, 0.055f, 0.08f, 1.0f);
        auto draw_meter_bar = [&](float yBar, float level) {
            push_rect(vuX + 6.0f, yBar, vuW - 12.0f, 5.0f, 0.11f, 0.13f, 0.18f, 1.0f);
            float fill = std::clamp(level, 0.0f, 1.0f) * (vuW - 12.0f);
            if (fill > 0.5f) {
                float r = (level > 0.85f) ? 0.96f : (level > 0.65f ? 0.96f : 0.22f);
                float g = (level > 0.85f) ? 0.28f : (level > 0.65f ? 0.72f : 0.90f);
                float b = (level > 0.85f) ? 0.28f : (level > 0.65f ? 0.20f : 0.62f);
                push_rect(vuX + 6.0f, yBar, fill, 5.0f, r, g, b, 0.95f);
            }
        };
        draw_meter_bar(16.0f, _meterL);
        draw_meter_bar(24.0f, _meterR);
    }
    // ANE M6 badge
    push_rect(W - 234, 10, 222, 26, 0.06f, 0.24f, 0.20f, 1.0f);
    push_rect(W - 224, 19, 8, 8, 0.22f, 0.94f, 0.64f, 1.0f);

    // 2. Vocal Studio Sub-Bar (Tools + 4 Vocal Macro Sliders)
    push_rect(0, headerH, W, subBarH, 0.08f, 0.095f, 0.13f, 1.0f);
    push_rect(0, gridTop - 1, W, 1, 0.17f, 0.22f, 0.31f, 1.0f);
    const float toolX[3] = {12, 82, 160};
    const float toolW[3] = {64, 72, 70};
    for (int t = 0; t < 3; ++t) {
        bool active = (static_cast<int>(_tool) == t);
        push_rect(toolX[t], headerH + 5, toolW[t], 24,
                  active ? 0.18f : 0.12f, active ? 0.48f : 0.14f, active ? 0.76f : 0.19f, 1.0f);
    }

    // 4 Vocal Macro Sliders (Tension, Breath, Expr, Pitch)
    const float macroCol[4][3] = {
        {0.96f, 0.62f, 0.20f}, // Tension (amber)
        {0.32f, 0.78f, 0.96f}, // Breath (sky)
        {0.24f, 0.86f, 0.58f}, // Expression (emerald)
        {0.72f, 0.50f, 0.96f}, // Pitch Shift (violet)
    };
    float mx0 = 260.0f;
    float mw = std::min(125.0f, (W - mx0 - 20.0f) / 4.0f - 8.0f);
    for (int i = 0; i < 4; ++i) {
        float x = mx0 + i * (mw + 8.0f);
        push_rect(x, headerH + 6, mw, 22, 0.11f, 0.13f, 0.18f, 1.0f);
        push_rect(x, headerH + 22, mw * _macros[i], 6, macroCol[i][0], macroCol[i][1], macroCol[i][2], 0.95f);
    }

    // 3. Piano Keybed + Pitch Lanes
    for (int m = _minMidi; m <= _maxMidi; ++m) {
        float y = gridTop + static_cast<float>(_maxMidi - m) * rowH;
        bool blk = is_black_key(m);
        push_rect(0, y, keyW, rowH - 1.0f, blk ? 0.10f : 0.84f, blk ? 0.11f : 0.87f, blk ? 0.14f : 0.92f, 1.0f);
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
            // Note body
            push_rect(cx, y, cw, h,
                      sel ? 0.22f : 0.13f, sel ? 0.68f : 0.48f, sel ? 0.94f : 0.74f, 0.88f);
            // Top glossy accent
            push_rect(cx, y, cw, 2.0f, sel ? 0.75f : 0.42f, 0.92f, 1.0f, 1.0f);

            // Phoneme color strip along the bottom of the note (proportional to duration_ratio!)
            if (!vn.phonemes.empty()) {
                float curX = cx;
                for (size_t p = 0; p < vn.phonemes.size(); ++p) {
                    float frac = (vn.phoneme_ratios.size() == vn.phonemes.size())
                                     ? vn.phoneme_ratios[p]
                                     : (1.0f / static_cast<float>(vn.phonemes.size()));
                    float pw = cw * frac;
                    bool vow = is_vowel_phoneme(vn.phonemes[p]);
                    push_rect(curX + 0.5f, y + h - 4.5f, std::max(2.0f, pw - 1.5f), 4.0f,
                              vow ? 0.98f : 0.24f, vow ? 0.72f : 0.86f, vow ? 0.24f : 0.78f, 0.96f);
                    curX += pw;
                }
            }
        }

        // Continuous F0 Pitch + Vibrato Curve (glowing gold)
        const int segs = std::max(6, static_cast<int>(w / 5.0f));
        float baseY = y + h * 0.5f - vn.pitch_offset * rowH;
        if (prevEndX > keyW && (x - prevEndX) < _pxPerBeat * 1.2f && x > keyW) {
            push_seg(prevEndX, prevEndY, x, baseY, 2.0f, 1.0f, 0.78f, 0.24f, 0.65f);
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
                push_seg(lx, ly, px, py, 2.2f, 1.0f, 0.82f, 0.26f, 0.96f);
            }
            lx = px; ly = py;
        }
        prevEndX = lx; prevEndY = ly;
    }

    // 6. Bottom Vocal Expression Lane Deck (Tension / Breathiness / Dynamics / Gender)
    push_rect(0, laneTop, W, laneH, 0.065f, 0.075f, 0.105f, 1.0f);
    push_rect(0, laneTop, W, 1.5f, 0.22f, 0.28f, 0.40f, 1.0f);
    push_rect(0, laneTop, keyW, laneH, 0.055f, 0.065f, 0.092f, 1.0f);

    // 4 Lane Selector Tabs
    for (int l = 0; l < 4; ++l) {
        bool act = (static_cast<int>(_activeLane) == l);
        float tx = keyW + 8.0f + l * 96.0f;
        push_rect(tx, laneTop + 4.0f, 90.0f, 18.0f,
                  act ? macroCol[l][0] * 0.35f : 0.10f,
                  act ? macroCol[l][1] * 0.35f : 0.12f,
                  act ? macroCol[l][2] * 0.35f : 0.16f, 1.0f);
        if (act) {
            push_rect(tx, laneTop + 20.0f, 90.0f, 2.0f, macroCol[l][0], macroCol[l][1], macroCol[l][2], 1.0f);
        }
    }
    // One-click [Edit Phonemes] & [Render ANE] action pills
    push_rect(W - 226.0f, laneTop + 4.0f, 108.0f, 18.0f, 0.28f, 0.22f, 0.10f, 1.0f);
    push_rect(W - 110.0f, laneTop + 4.0f, 98.0f, 18.0f, 0.08f, 0.34f, 0.24f, 1.0f);

    // Paint active expression curve
    const int li = static_cast<int>(_activeLane);
    const auto& curve = _exprCurves[li];
    const float laneBodyTop = laneTop + 26.0f;
    const float laneInnerH = laneH - 32.0f;
    // Midline (50%)
    push_rect(keyW, laneBodyTop + laneInnerH * 0.5f, W - keyW, 0.8f, 0.16f, 0.20f, 0.28f, 1.0f);

    int i0 = std::max(0, static_cast<int>(std::floor(_scrollX * kExprResolution)));
    int i1 = std::min(static_cast<int>(curve.size()) - 1,
                      static_cast<int>(std::ceil((_scrollX + (W - keyW) / _pxPerBeat) * kExprResolution)));
    for (int i = i0; i < i1; ++i) {
        float x0 = keyW + (static_cast<float>(i) / kExprResolution - _scrollX) * _pxPerBeat;
        float x1 = keyW + (static_cast<float>(i + 1) / kExprResolution - _scrollX) * _pxPerBeat;
        float y0 = laneBodyTop + (1.0f - curve[static_cast<size_t>(i)]) * laneInnerH;
        float y1 = laneBodyTop + (1.0f - curve[static_cast<size_t>(i + 1)]) * laneInnerH;
        if (x0 < keyW || x1 > W) continue;
        // Soft area fill under curve
        push_rect(x0, std::min(y0, y1), std::max(1.0f, x1 - x0), (laneBodyTop + laneInnerH) - std::min(y0, y1),
                  macroCol[li][0], macroCol[li][1], macroCol[li][2], 0.16f);
        push_seg(x0, y0, x1, y1, 2.4f, macroCol[li][0], macroCol[li][1], macroCol[li][2], 0.98f);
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

    // 8. Submit Metal Draw Call
    _lastVerts = verts;
    [self syncMetalDrawableSize];
    id<CAMetalDrawable> drawable = [_metalLayer nextDrawable];
    if (!drawable) {
        std::fprintf(stderr, "[kuseu::ui] WARN: nextDrawable returned nil (bounds=%.0fx%.0f, drawable=%.0fx%.0f)\n",
                     W, H, _metalLayer.drawableSize.width, _metalLayer.drawableSize.height);
        return;
    }
    static bool s_logged_first = false;
    if (!s_logged_first) {
        s_logged_first = true;
        std::fprintf(stderr, "[kuseu::ui] Metal frame OK: bounds=%.0fx%.0f drawable=%.0fx%.0f verts=%zu notes=%zu\n",
                     W, H, _metalLayer.drawableSize.width, _metalLayer.drawableSize.height,
                     verts.size(), _notes.size());
        std::fflush(stderr);
    }

    MTLRenderPassDescriptor* rp = [MTLRenderPassDescriptor renderPassDescriptor];
    rp.colorAttachments[0].texture = drawable.texture;
    rp.colorAttachments[0].loadAction = MTLLoadActionClear;
    rp.colorAttachments[0].storeAction = MTLStoreActionStore;
    rp.colorAttachments[0].clearColor = MTLClearColorMake(0.07, 0.08, 0.11, 1.0);

    id<MTLCommandBuffer> cb = [_queue commandBuffer];
    id<MTLRenderCommandEncoder> enc = [cb renderCommandEncoderWithDescriptor:rp];
    [enc setRenderPipelineState:_pipeline];
    if (!verts.empty()) {
        id<MTLBuffer> vb = [_device newBufferWithBytes:verts.data()
                                                length:verts.size() * sizeof(Vertex2D)
                                               options:MTLResourceStorageModeShared];
        [enc setVertexBuffer:vb offset:0 atIndex:0];
        [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:verts.size()];
    }
    [enc endEncoding];
    [cb presentDrawable:drawable];
    [cb commit];

    // 9. Crisp CoreAnimation Typography Overlay
    [CATransaction begin];
    [CATransaction setDisableActions:YES];
    _metalLayer.sublayers = nil;

    auto add_txt = [&](NSString* s, CGRect f, CGFloat sz, NSColor* col, BOOL bold) {
        CATextLayer* tl = [CATextLayer layer];
        tl.string = s;
        tl.fontSize = sz;
        tl.font = (__bridge CFTypeRef)(bold ? [NSFont boldSystemFontOfSize:sz] : [NSFont systemFontOfSize:sz]);
        tl.foregroundColor = col.CGColor;
        tl.contentsScale = _metalLayer.contentsScale;
        tl.truncationMode = kCATruncationEnd;
        tl.frame = f;
        [_metalLayer addSublayer:tl];
    };

    // Header labels
    add_txt(@"CH", CGRectMake(17, 15, 22, 16), 11, [NSColor colorWithRed:0.55 green:0.86 blue:1.0 alpha:1.0], YES);
    add_txt(@"ku-seu", CGRectMake(48, 8, 86, 20), 15, [NSColor whiteColor], YES);
    NSString* dawSuffix = _dawConnected
        ? (_dawPlaying ? @"  ·  DAW SYNC ▶" : @"  ·  DAW SYNC")
        : @"";
    add_txt([NSString stringWithFormat:@"Chiaki v1.7 (EN/JA/ZH)  ·  %@  ·  %.1f BPM%@",
             [NSString stringWithUTF8String:_projectName.c_str()], _bpm, dawSuffix],
            CGRectMake(48, 26, std::max(260.0f, W - 395.0f), 15), 10,
            _dawPlaying ? [NSColor colorWithRed:0.45 green:0.95 blue:0.78 alpha:1.0]
                        : [NSColor colorWithWhite:0.68 alpha:1.0], NO);
    add_txt(@"ANE M6 · 7.09 TFLOPS · 131x RT",
            CGRectMake(W - 210, 16, 194, 15), 10, [NSColor colorWithRed:0.32 green:0.96 blue:0.70 alpha:1.0], YES);

    // Tool labels
    add_txt(@"Select", CGRectMake(25, headerH + 10, 44, 15), 10, [NSColor whiteColor], YES);
    add_txt(@"Pitch F0", CGRectMake(93, headerH + 10, 56, 15), 10, [NSColor whiteColor], YES);
    add_txt(@"Lyric", CGRectMake(179, headerH + 10, 40, 15), 10, [NSColor whiteColor], YES);

    // Macro slider labels
    NSArray<NSString*>* macroNames = @[@"Tension", @"Breath", @"Expression", @"Pitch"];
    for (int i = 0; i < 4; ++i) {
        float x = mx0 + i * (mw + 8.0f);
        NSString* valStr = (i == 3)
            ? [NSString stringWithFormat:@"%+.1fst", (_macros[i] - 0.5f) * 24.0f]
            : [NSString stringWithFormat:@"%.0f%%", _macros[i] * 100.0f];
        add_txt([NSString stringWithFormat:@"%@  %@", macroNames[i], valStr],
                CGRectMake(x + 6, headerH + 8, mw - 10, 14), 10, [NSColor colorWithWhite:0.90 alpha:1.0], YES);
    }

    // Piano key C-note labels
    for (int m = _minMidi; m <= _maxMidi; ++m) {
        if (m % 12 == 0 || m == 61 || m == 73) { // C4/C5 + Db4/Db5 (Our Time tonic!)
            float y = gridTop + static_cast<float>(_maxMidi - m) * rowH + 1.0f;
            add_txt([NSString stringWithUTF8String:midi_name(m).c_str()],
                    CGRectMake(6, y, 42, 13), 9,
                    is_black_key(m) ? [NSColor colorWithRed:0.45 green:0.85 blue:1.0 alpha:1.0]
                                    : [NSColor colorWithWhite:0.22 alpha:1.0], YES);
        }
    }

    // Lyrics & phoneme chips on visible notes
    for (int i = 0; i < static_cast<int>(_notes.size()); ++i) {
        const auto& vn = _notes[static_cast<size_t>(i)];
        float x = keyW + (static_cast<float>(vn.raw.position_ticks) / 480.0f - _scrollX) * _pxPerBeat;
        float w = (static_cast<float>(vn.raw.duration_ticks) / 480.0f) * _pxPerBeat;
        if (x < keyW - 4.0f || x > W - 24.0f) continue;
        if (vn.raw.midi_note < _minMidi || vn.raw.midi_note > _maxMidi) continue;
        float y = gridTop + static_cast<float>(_maxMidi - vn.raw.midi_note) * rowH;

        if (!vn.raw.lyric.empty()) {
            add_txt([NSString stringWithUTF8String:vn.raw.lyric.c_str()],
                    CGRectMake(x + 3, y + 2, std::max(18.0f, w - 4.0f), 14), 10.5, [NSColor whiteColor], YES);
        }
        // Compact phoneme readout right below the note when selected or wide enough
        if (i == _selectedNote || w >= 42.0f) {
            std::string phLine;
            for (size_t p = 0; p < vn.phonemes.size(); ++p) {
                auto sl = vn.phonemes[p].find('/');
                if (p > 0) phLine += " ";
                phLine += (sl != std::string::npos) ? vn.phonemes[p].substr(sl + 1) : vn.phonemes[p];
            }
            add_txt([NSString stringWithUTF8String:phLine.c_str()],
                    CGRectMake(x + 4, y + rowH + 1, std::max(44.0f, w + 10.0f), 12),
                    8.5, [NSColor colorWithRed:0.96 green:0.78 blue:0.38 alpha:0.92], NO);
        }
    }

    // Expression lane tab labels
    NSArray<NSString*>* laneNames = @[@"Tension", @"Breathiness", @"Dynamics", @"Gender"];
    add_txt(@"EXPR", CGRectMake(12, laneTop + 7, 40, 14), 9, [NSColor colorWithWhite:0.55 alpha:1.0], YES);
    for (int l = 0; l < 4; ++l) {
        add_txt(laneNames[l], CGRectMake(keyW + 16.0f + l * 96.0f, laneTop + 6.0f, 80, 14),
                10, (static_cast<int>(_activeLane) == l) ? [NSColor whiteColor] : [NSColor colorWithWhite:0.60 alpha:1.0], YES);
    }
    add_txt(@"Edit Phonemes", CGRectMake(W - 214.0f, laneTop + 6.0f, 92, 14),
            10, [NSColor colorWithRed:1.0 green:0.84 blue:0.42 alpha:1.0], YES);
    add_txt(@"Render ANE", CGRectMake(W - 96.0f, laneTop + 6.0f, 80, 14),
            10, [NSColor colorWithRed:0.36 green:0.98 blue:0.72 alpha:1.0], YES);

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
    add_txt(footerMsg, CGRectMake(12, H - footerH + 6, W - 24, 15), 10, [NSColor colorWithWhite:0.72 alpha:1.0], NO);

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
    rp.colorAttachments[0].clearColor = MTLClearColorMake(0.07, 0.08, 0.11, 1.0);

    id<MTLCommandBuffer> cb = [_queue commandBuffer];
    id<MTLRenderCommandEncoder> enc = [cb renderCommandEncoderWithDescriptor:rp];
    [enc setRenderPipelineState:_pipeline];
    if (!_lastVerts.empty()) {
        id<MTLBuffer> vb = [_device newBufferWithBytes:_lastVerts.data()
                                                length:_lastVerts.size() * sizeof(Vertex2D)
                                               options:MTLResourceStorageModeShared];
        [enc setVertexBuffer:vb offset:0 atIndex:0];
        [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:_lastVerts.size()];
    }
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

} // namespace kuseu::vst3
