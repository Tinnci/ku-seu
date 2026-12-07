#import <AppKit/AppKit.h>

#include "kuseu_view.hpp"
#include "pluginterfaces/gui/iplugview.h"

int main(int argc, const char** argv) {
    (void)argc; (void)argv;
    @autoreleasepool {
        [NSApplication sharedApplication];
        [NSApp setActivationPolicy:NSApplicationActivationPolicyRegular];

        NSRect frame = NSMakeRect(120, 120, 1020, 620);
        NSWindow* win = [[NSWindow alloc]
            initWithContentRect:frame
                      styleMask:(NSWindowStyleMaskTitled | NSWindowStyleMaskClosable |
                                 NSWindowStyleMaskResizable | NSWindowStyleMaskMiniaturizable)
                        backing:NSBackingStoreBuffered
                          defer:NO];
        [win setTitle:@"ku-seu — Vocal Studio UI Preview (Metal + Apple M6 ANE)"];

        auto* view = new kuseu::vst3::KuSeuMetalView(nullptr);
        view->attached((__bridge void*)win.contentView, Steinberg::kPlatformTypeNSView);

        [win makeKeyAndOrderFront:nil];
        [NSApp activateIgnoringOtherApps:YES];
        [NSApp run];

        view->removed();
        view->release();
    }
    return 0;
}
