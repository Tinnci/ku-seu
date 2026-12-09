#import <AppKit/AppKit.h>

#include "kuseu/agent/agent_server.hpp"
#include "kuseu_view.hpp"
#include "pluginterfaces/gui/iplugview.h"

#include <cstdlib>
#include <filesystem>
#include <thread>

int main(int argc, const char** argv) {
    const char* screenshot_path = nullptr;
    int view_mode = 0;
    for (int i = 1; i + 1 < argc; ++i) {
        if (std::strcmp(argv[i], "--screenshot") == 0) {
            screenshot_path = argv[i + 1];
        } else if (std::strcmp(argv[i], "--view") == 0) {
            if (std::strcmp(argv[i + 1], "timbre") == 0) view_mode = 1;
            else if (std::strcmp(argv[i + 1], "palette") == 0) view_mode = 2;
            else if (std::strcmp(argv[i + 1], "map") == 0) view_mode = 3;
            else if (std::strcmp(argv[i + 1], "drawer") == 0) view_mode = 4;
        }
    }
    @autoreleasepool {
        [NSApplication sharedApplication];
        [NSApp setActivationPolicy:screenshot_path ? NSApplicationActivationPolicyAccessory
                                                   : NSApplicationActivationPolicyRegular];

        auto session = kuseu::agent::global_session();
        kuseu::agent::AgentHttpServer server(session, 59990);
        if (!screenshot_path) {
            server.start();
            std::thread([session]() {
                if (const char* home = std::getenv("HOME")) {
                    namespace fs = std::filesystem;
                    session->init(
                        fs::path(home) / "Library/OpenUtau/Singers/Chiaki",
                        fs::path(home) / "dev/ku-seu/.cache/chiaki_vocoder_t32",
                        fs::path(home) / "Composer/resources/OurTime_OpenUtau.ustx");
                }
            }).detach();
        }

        NSRect frame = NSMakeRect(120, 120, 1020, 620);
        NSWindow* win = [[NSWindow alloc]
            initWithContentRect:frame
                      styleMask:(NSWindowStyleMaskTitled | NSWindowStyleMaskClosable |
                                 NSWindowStyleMaskResizable | NSWindowStyleMaskMiniaturizable)
                        backing:NSBackingStoreBuffered
                          defer:NO];
        [win setTitle:@"ku-seu — Vocal Studio + Agentic Phoneme Config (:59990)"];

        auto* view = new kuseu::vst3::KuSeuMetalView(nullptr);
        view->attached((__bridge void*)win.contentView, Steinberg::kPlatformTypeNSView);
        if (view_mode != 0) view->set_view_mode(view_mode);

        if (screenshot_path) {
            bool ok = view->save_screenshot(screenshot_path);
            view->removed();
            view->release();
            return ok ? 0 : 1;
        }

        [win makeKeyAndOrderFront:nil];
        [NSApp activateIgnoringOtherApps:YES];
        [NSApp run];

        server.stop();
        view->removed();
        view->release();
    }
    return 0;
}
