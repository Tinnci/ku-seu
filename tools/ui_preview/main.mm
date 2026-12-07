#import <AppKit/AppKit.h>

#include "kuseu/agent/agent_server.hpp"
#include "kuseu_view.hpp"
#include "pluginterfaces/gui/iplugview.h"

#include <cstdlib>
#include <filesystem>
#include <thread>

int main(int argc, const char** argv) {
    (void)argc; (void)argv;
    @autoreleasepool {
        [NSApplication sharedApplication];
        [NSApp setActivationPolicy:NSApplicationActivationPolicyRegular];

        auto session = kuseu::agent::global_session();
        kuseu::agent::AgentHttpServer server(session, 59990);
        server.start();

        // Background init of Chiaki + ANE Vocoder + OurTime.ustx so UI opens instantly
        std::thread([session]() {
            if (const char* home = std::getenv("HOME")) {
                namespace fs = std::filesystem;
                session->init(
                    fs::path(home) / "Library/OpenUtau/Singers/Chiaki",
                    fs::path(home) / "dev/ku-seu/.cache/chiaki_vocoder_t32",
                    fs::path(home) / "Composer/resources/OurTime_OpenUtau.ustx");
            }
        }).detach();

        NSRect frame = NSMakeRect(120, 120, 1040, 640);
        NSWindow* win = [[NSWindow alloc]
            initWithContentRect:frame
                      styleMask:(NSWindowStyleMaskTitled | NSWindowStyleMaskClosable |
                                 NSWindowStyleMaskResizable | NSWindowStyleMaskMiniaturizable)
                        backing:NSBackingStoreBuffered
                          defer:NO];
        [win setTitle:@"ku-seu — Vocal Studio + Agentic Phoneme Config (:59990)"];

        auto* view = new kuseu::vst3::KuSeuMetalView(nullptr);
        view->attached((__bridge void*)win.contentView, Steinberg::kPlatformTypeNSView);

        [win makeKeyAndOrderFront:nil];
        [NSApp activateIgnoringOtherApps:YES];
        [NSApp run];

        server.stop();
        view->removed();
        view->release();
    }
    return 0;
}
