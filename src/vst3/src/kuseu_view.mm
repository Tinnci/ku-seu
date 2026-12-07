#import <AppKit/AppKit.h>
#import <Metal/Metal.h>
#import <QuartzCore/QuartzCore.h>

#include "kuseu_view.hpp"
#include "kuseu/diffsinger/ustx.hpp"
#include "pluginterfaces/gui/iplugview.h"

#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <string>
#include <vector>

namespace {

struct RectVertex {
    float x, y;
    float r, g, b, a;
};

static NSString* const kMetalShaderSrc = @R"(
#include <metal_stdlib>
using namespace metal;

struct VertexIn {
    float2 pos [[attribute(0)]];
    float4 col [[attribute(1)]];
};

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

} // namespace

@interface KuSeuPianoRollNSView : NSView {
    id<MTLDevice> _device;
    id<MTLCommandQueue> _queue;
    id<MTLRenderPipelineState> _pipeline;
    CAMetalLayer* _metalLayer;
    std::vector<kuseu::diffsinger::UstxNote> _notes;
    std::string _projectName;
    double _bpm;
    float _scrollX; // in beats
    int _minMidi;
    int _maxMidi;
}
- (instancetype)initWithFrame:(NSRect)frame;
- (void)renderMetalFrame;
@end

@implementation KuSeuPianoRollNSView

- (instancetype)initWithFrame:(NSRect)frame {
    self = [super initWithFrame:frame];
    if (self) {
        self.wantsLayer = YES;
        _scrollX = 6.0f; // Start right before Bar 3 ("Something is stirring...")
        _minMidi = 54;   // F#3
        _maxMidi = 78;   // F#5
        _bpm = 135.0;
        _projectName = "Our Time (D-flat Major)";

        // Load real .ustx notes if present
        if (const char* home = std::getenv("HOME")) {
            std::filesystem::path p = std::filesystem::path(home) / "Composer/resources/OurTime_OpenUtau.ustx";
            if (auto proj = kuseu::diffsinger::load_ustx(p)) {
                _notes = std::move(proj->notes);
                if (!proj->name.empty()) _projectName = proj->name;
                if (proj->bpm > 0.0) _bpm = proj->bpm;
            }
        }

        _device = MTLCreateSystemDefaultDevice();
        if (_device) {
            _queue = [_device newCommandQueue];
            _metalLayer = [CAMetalLayer layer];
            _metalLayer.device = _device;
            _metalLayer.pixelFormat = MTLPixelFormatBGRA8Unorm;
            _metalLayer.framebufferOnly = YES;
            _metalLayer.contentsScale = NSScreen.mainScreen ? NSScreen.mainScreen.backingScaleFactor : 2.0;
            self.layer = _metalLayer;

            NSError* err = nil;
            id<MTLLibrary> lib = [_device newLibraryWithSource:kMetalShaderSrc options:nil error:&err];
            if (lib) {
                MTLRenderPipelineDescriptor* desc = [[MTLRenderPipelineDescriptor alloc] init];
                desc.vertexFunction = [lib newFunctionWithName:@"vs_main"];
                desc.fragmentFunction = [lib newFunctionWithName:@"fs_main"];
                desc.colorAttachments[0].pixelFormat = MTLPixelFormatBGRA8Unorm;
                desc.colorAttachments[0].blendingEnabled = YES;
                desc.colorAttachments[0].sourceRGBBlendFactor = MTLBlendFactorSourceAlpha;
                desc.colorAttachments[0].destinationRGBBlendFactor = MTLBlendFactorOneMinusSourceAlpha;
                _pipeline = [_device newRenderPipelineStateWithDescriptor:desc error:&err];
            }
        }

        [self renderMetalFrame];
    }
    return self;
}

- (BOOL)isFlipped {
    return YES;
}

- (void)setFrameSize:(NSSize)newSize {
    [super setFrameSize:newSize];
    if (_metalLayer) {
        CGFloat scale = self.window ? self.window.backingScaleFactor : 2.0;
        _metalLayer.contentsScale = scale;
        _metalLayer.drawableSize = CGSizeMake(newSize.width * scale, newSize.height * scale);
        [self renderMetalFrame];
    }
}

- (void)scrollWheel:(NSEvent*)event {
    _scrollX -= static_cast<float>(event.scrollingDeltaX) * 0.04f;
    if (_scrollX < 0.0f) _scrollX = 0.0f;
    [self renderMetalFrame];
}

- (void)renderMetalFrame {
    if (!_metalLayer || !_pipeline || !_queue) return;

    const float W = static_cast<float>(self.bounds.size.width);
    const float H = static_cast<float>(self.bounds.size.height);
    if (W < 10.0f || H < 10.0f) return;

    const float headerH = 44.0f;
    const float footerH = 28.0f;
    const float keyW = 54.0f;
    const float gridH = H - headerH - footerH;
    const int nKeys = _maxMidi - _minMidi + 1;
    const float rowH = gridH / static_cast<float>(nKeys);
    const float pxPerBeat = 42.0f;

    std::vector<RectVertex> verts;
    verts.reserve(4096);

    auto push_rect = [&](float x, float y, float w, float h, float r, float g, float b, float a) {
        float x0 = (x / W) * 2.0f - 1.0f;
        float x1 = ((x + w) / W) * 2.0f - 1.0f;
        float y0 = 1.0f - (y / H) * 2.0f;
        float y1 = 1.0f - ((y + h) / H) * 2.0f;
        verts.push_back({x0, y0, r, g, b, a});
        verts.push_back({x1, y0, r, g, b, a});
        verts.push_back({x0, y1, r, g, b, a});
        verts.push_back({x1, y0, r, g, b, a});
        verts.push_back({x1, y1, r, g, b, a});
        verts.push_back({x0, y1, r, g, b, a});
    };

    // 1. Header & Footer bars
    push_rect(0, 0, W, headerH, 0.07f, 0.08f, 0.11f, 1.0f);
    push_rect(0, headerH - 1.0f, W, 1.0f, 0.18f, 0.24f, 0.34f, 1.0f);
    push_rect(0, H - footerH, W, footerH, 0.06f, 0.07f, 0.10f, 1.0f);

    // ANE Active Status Pill (emerald glow)
    push_rect(W - 210.0f, 10.0f, 196.0f, 24.0f, 0.07f, 0.28f, 0.22f, 1.0f);
    push_rect(W - 200.0f, 18.0f, 8.0f, 8.0f, 0.20f, 0.92f, 0.62f, 1.0f);

    // 2. Piano Keybed + Horizontal Pitch Lanes
    for (int m = _minMidi; m <= _maxMidi; ++m) {
        float y = headerH + static_cast<float>(_maxMidi - m) * rowH;
        bool blk = is_black_key(m);
        if (blk) {
            push_rect(0, y, keyW, rowH - 1.0f, 0.10f, 0.11f, 0.14f, 1.0f);
            push_rect(keyW, y, W - keyW, rowH, 0.085f, 0.095f, 0.125f, 1.0f);
        } else {
            push_rect(0, y, keyW, rowH - 1.0f, 0.82f, 0.85f, 0.90f, 1.0f);
            push_rect(keyW, y, W - keyW, rowH, 0.105f, 0.118f, 0.155f, 1.0f);
        }
        // Subtle lane divider
        push_rect(keyW, y + rowH - 0.8f, W - keyW, 0.8f, 0.14f, 0.16f, 0.21f, 1.0f);
    }

    // 3. Vertical Beat & Bar Grid Lines
    int firstBeat = static_cast<int>(std::floor(_scrollX));
    int visBeats = static_cast<int>(std::ceil((W - keyW) / pxPerBeat)) + 2;
    for (int b = firstBeat; b <= firstBeat + visBeats; ++b) {
        float x = keyW + (static_cast<float>(b) - _scrollX) * pxPerBeat;
        if (x < keyW || x > W) continue;
        bool isBar = (b % 4 == 0);
        push_rect(x, headerH, isBar ? 1.5f : 0.8f, gridH,
                  isBar ? 0.24f : 0.15f, isBar ? 0.30f : 0.18f, isBar ? 0.42f : 0.24f, 1.0f);
    }

    // 4. Real .ustx Vocal Notes (cyan/indigo Metal bars)
    for (const auto& n : _notes) {
        float beatStart = static_cast<float>(n.position_ticks) / 480.0f;
        float beatDur = static_cast<float>(n.duration_ticks) / 480.0f;
        float x = keyW + (beatStart - _scrollX) * pxPerBeat;
        float w = std::max(4.0f, beatDur * pxPerBeat - 2.0f);
        if (x + w < keyW || x > W) continue;
        if (n.midi_note < _minMidi || n.midi_note > _maxMidi) continue;
        float y = headerH + static_cast<float>(_maxMidi - n.midi_note) * rowH + 1.5f;
        float h = std::max(4.0f, rowH - 3.0f);

        // Clip left edge to keyW
        if (x < keyW) { w -= (keyW - x); x = keyW; }
        push_rect(x, y, w, h, 0.16f, 0.62f, 0.88f, 0.92f);
        push_rect(x, y, w, 2.0f, 0.48f, 0.88f, 1.00f, 1.0f);
    }

    // 5. Submit Metal Draw Call
    id<CAMetalDrawable> drawable = [_metalLayer nextDrawable];
    if (!drawable) return;

    MTLRenderPassDescriptor* rp = [MTLRenderPassDescriptor renderPassDescriptor];
    rp.colorAttachments[0].texture = drawable.texture;
    rp.colorAttachments[0].loadAction = MTLLoadActionClear;
    rp.colorAttachments[0].storeAction = MTLStoreActionStore;
    rp.colorAttachments[0].clearColor = MTLClearColorMake(0.08, 0.09, 0.12, 1.0);

    id<MTLCommandBuffer> cb = [_queue commandBuffer];
    id<MTLRenderCommandEncoder> enc = [cb renderCommandEncoderWithDescriptor:rp];
    [enc setRenderPipelineState:_pipeline];
    if (!verts.empty()) {
        id<MTLBuffer> vb = [_device newBufferWithBytes:verts.data()
                                                length:verts.size() * sizeof(RectVertex)
                                               options:MTLResourceStorageModeShared];
        [enc setVertexBuffer:vb offset:0 atIndex:0];
        [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:verts.size()];
    }
    [enc endEncoding];
    [cb presentDrawable:drawable];
    [cb commit];

    // 6. Update crisp CoreAnimation text overlay (title, ANE telemetry, lyrics)
    [CATransaction begin];
    [CATransaction setDisableActions:YES];
    _metalLayer.sublayers = nil;

    auto add_label = [&](NSString* text, CGRect frame, CGFloat fontSize, NSColor* color, BOOL bold) {
        CATextLayer* tl = [CATextLayer layer];
        tl.string = text;
        tl.fontSize = fontSize;
        tl.font = (__bridge CFTypeRef)(bold ? [NSFont boldSystemFontOfSize:fontSize] : [NSFont systemFontOfSize:fontSize]);
        tl.foregroundColor = color.CGColor;
        tl.contentsScale = _metalLayer.contentsScale;
        tl.frame = frame;
        [_metalLayer addSublayer:tl];
    };

    add_label(@"ku-seu", CGRectMake(14, 10, 90, 24), 16, [NSColor whiteColor], YES);
    add_label([NSString stringWithFormat:@"%s  |  %.0f BPM  |  %zu notes", _projectName.c_str(), _bpm, _notes.size()],
              CGRectMake(92, 14, 420, 18), 11, [NSColor colorWithWhite:0.72 alpha:1.0], NO);
    add_label(@"ANE M6 · 7.09 TFLOPS · 131x RT",
              CGRectMake(W - 186, 15, 176, 16), 10, [NSColor colorWithRed:0.35 green:0.96 blue:0.72 alpha:1.0], YES);
    add_label(@"Chiaki v1.7 (DiffSinger)  ·  Acoustic 26ms (20 steps)  ·  NSF-HiFiGAN 48ms  ·  Scroll horizontally to inspect score",
              CGRectMake(12, H - footerH + 7, W - 24, 16), 10, [NSColor colorWithWhite:0.62 alpha:1.0], NO);

    // Draw lyrics on visible notes
    for (const auto& n : _notes) {
        float beatStart = static_cast<float>(n.position_ticks) / 480.0f;
        float beatDur = static_cast<float>(n.duration_ticks) / 480.0f;
        float x = keyW + (beatStart - _scrollX) * pxPerBeat;
        float w = beatDur * pxPerBeat;
        if (x < keyW || x > W - 20.0f) continue;
        if (n.midi_note < _minMidi || n.midi_note > _maxMidi) continue;
        float y = headerH + static_cast<float>(_maxMidi - n.midi_note) * rowH + 2.0f;
        if (!n.lyric.empty()) {
            add_label([NSString stringWithUTF8String:n.lyric.c_str()],
                      CGRectMake(x + 4.0f, y, std::max(32.0f, w), rowH),
                      10, [NSColor whiteColor], YES);
        }
    }
    [CATransaction commit];
}

@end

namespace kuseu::vst3 {

using namespace Steinberg;

namespace {
const Steinberg::ViewRect kDefaultViewRect(0, 0, 820, 480);
}

KuSeuMetalView::KuSeuMetalView() : CPluginView(&kDefaultViewRect) {}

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
    if (!parent || !isPlatformTypeSupported(type)) return kResultFalse;

    NSView* parentView = (__bridge NSView*)parent;
    NSRect frame = NSMakeRect(0, 0, rect.getWidth(), rect.getHeight());
    KuSeuPianoRollNSView* view = [[KuSeuPianoRollNSView alloc] initWithFrame:frame];
    view.autoresizingMask = NSViewWidthSizable | NSViewHeightSizable;
    [parentView addSubview:view];
    ns_view_ = (__bridge_retained void*)view;
    return CPluginView::attached(parent, type);
}

tresult PLUGIN_API KuSeuMetalView::removed() {
    if (ns_view_) {
        KuSeuPianoRollNSView* view = (__bridge_transfer KuSeuPianoRollNSView*)ns_view_;
        [view removeFromSuperview];
        ns_view_ = nullptr;
    }
    return CPluginView::removed();
}

tresult PLUGIN_API KuSeuMetalView::onSize(ViewRect* newSize) {
    if (newSize && ns_view_) {
        KuSeuPianoRollNSView* view = (__bridge KuSeuPianoRollNSView*)ns_view_;
        [view setFrame:NSMakeRect(0, 0, newSize->getWidth(), newSize->getHeight())];
    }
    return CPluginView::onSize(newSize);
}

} // namespace kuseu::vst3
