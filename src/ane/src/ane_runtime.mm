#import <Foundation/Foundation.h>
#import <IOSurface/IOSurface.h>
#import <dlfcn.h>
#import <mach/mach_time.h>
#import <objc/message.h>
#import <objc/runtime.h>

#include "kuseu/ane/ane_runtime.hpp"
#include "kuseu/log/logger.hpp"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <sstream>
#include <unistd.h>

namespace kuseu::ane {

namespace {

Class g_ANEDesc  = nil;
Class g_ANEInMem = nil;
Class g_ANEReq   = nil;
Class g_ANEIO    = nil;

double ticks_to_ms(uint64_t ticks) {
    static mach_timebase_info_data_t tb = []() {
        mach_timebase_info_data_t info{};
        mach_timebase_info(&info);
        return info;
    }();
    return static_cast<double>(ticks) * tb.numer / tb.denom / 1e6;
}

IOSurfaceRef create_surface(size_t bytes) {
    // Pad IOSurface allocation to 64-byte cacheline / 4KB page alignment for ANE DMA.
    const size_t aligned = ((bytes + 4095) / 4096) * 4096;
    return IOSurfaceCreate((__bridge CFDictionaryRef)@{
        (id)kIOSurfaceWidth: @(aligned),
        (id)kIOSurfaceHeight: @1,
        (id)kIOSurfaceBytesPerElement: @1,
        (id)kIOSurfaceBytesPerRow: @(aligned),
        (id)kIOSurfaceAllocSize: @(aligned),
        (id)kIOSurfacePixelFormat: @0
    });
}

} // namespace

struct AneKernel::Impl {
    id model = nil;
    id request = nil;
    NSString* tmp_dir = nil;
    std::vector<IOSurfaceRef> io_inputs;
    std::vector<IOSurfaceRef> io_outputs;
    std::vector<size_t> input_bytes;
    std::vector<size_t> output_bytes;

    ~Impl() {
        @autoreleasepool {
            NSError* err = nil;
            if (model) {
                ((BOOL (*)(id, SEL, unsigned int, NSError**))objc_msgSend)(
                    model, @selector(unloadWithQoS:error:), 21, &err);
            }
            for (auto s : io_inputs) {
                if (s) CFRelease(s);
            }
            for (auto s : io_outputs) {
                if (s) CFRelease(s);
            }
            if (tmp_dir) {
                [[NSFileManager defaultManager] removeItemAtPath:tmp_dir error:nil];
            }
            model = nil;
            request = nil;
            tmp_dir = nil;
        }
    }
};

AneKernel::AneKernel(std::unique_ptr<Impl> impl, KernelStats stats)
    : impl_(std::move(impl)), stats_(stats) {}

AneKernel::~AneKernel() = default;
AneKernel::AneKernel(AneKernel&& other) noexcept = default;
AneKernel& AneKernel::operator=(AneKernel&& other) noexcept = default;

bool AneKernel::write_input(int idx, const void* data, size_t bytes) {
    if (!impl_ || idx < 0 || static_cast<size_t>(idx) >= impl_->io_inputs.size()) return false;
    if (bytes > impl_->input_bytes[idx]) return false;
    IOSurfaceRef surf = impl_->io_inputs[idx];
    IOSurfaceLock(surf, 0, nullptr);
    std::memcpy(IOSurfaceGetBaseAddress(surf), data, bytes);
    IOSurfaceUnlock(surf, 0, nullptr);
    return true;
}

bool AneKernel::eval() {
    if (!impl_ || !impl_->model || !impl_->request) return false;
    @autoreleasepool {
        NSError* err = nil;
        const uint64_t t0 = mach_absolute_time();
        BOOL ok = ((BOOL (*)(id, SEL, unsigned int, id, id, NSError**))objc_msgSend)(
            impl_->model,
            @selector(evaluateWithQoS:options:request:error:),
            21, @{}, impl_->request, &err);
        stats_.eval_ms = ticks_to_ms(mach_absolute_time() - t0);
        if (!ok && err) {
            KUSEU_LOG(Error, "ane", "eval_error", [[err description] UTF8String]);
        }
        return ok == YES;
    }
}

bool AneKernel::read_output(int idx, void* data, size_t bytes) const {
    if (!impl_ || idx < 0 || static_cast<size_t>(idx) >= impl_->io_outputs.size()) return false;
    if (bytes > impl_->output_bytes[idx]) return false;
    IOSurfaceRef surf = impl_->io_outputs[idx];
    IOSurfaceLock(surf, kIOSurfaceLockReadOnly, nullptr);
    std::memcpy(data, IOSurfaceGetBaseAddress(surf), bytes);
    IOSurfaceUnlock(surf, kIOSurfaceLockReadOnly, nullptr);
    return true;
}

AneRuntime& AneRuntime::instance() {
    static AneRuntime rt;
    return rt;
}

bool AneRuntime::init() {
    if (ready_) return true;

    void* handle = dlopen(
        "/System/Library/PrivateFrameworks/AppleNeuralEngine.framework/AppleNeuralEngine",
        RTLD_NOW);
    if (!handle) {
        KUSEU_LOG(Error, "ane", "dlopen_failed", "Failed to dlopen AppleNeuralEngine.framework");
        return false;
    }

    g_ANEDesc  = NSClassFromString(@"_ANEInMemoryModelDescriptor");
    g_ANEInMem = NSClassFromString(@"_ANEInMemoryModel");
    g_ANEReq   = NSClassFromString(@"_ANERequest");
    g_ANEIO    = NSClassFromString(@"_ANEIOSurfaceObject");

    if (!g_ANEDesc || !g_ANEInMem || !g_ANEReq || !g_ANEIO) {
        KUSEU_LOG(Error, "ane", "class_resolve_failed", "Failed to resolve private ANE Objective-C classes");
        return false;
    }

    ready_ = true;
    return true;
}

std::unique_ptr<AneKernel> AneRuntime::compile(
    const std::string& mil_text,
    const std::vector<WeightEntry>& weights,
    const std::vector<size_t>& input_bytes,
    const std::vector<size_t>& output_bytes) {
    if (!ready_ && !init()) return nullptr;

    @autoreleasepool {
        NSData* mil_data = [NSData dataWithBytes:mil_text.data() length:mil_text.size()];
        NSError* err = nil;

        NSMutableDictionary* wdict = [NSMutableDictionary dictionary];
        for (const auto& w : weights) {
            NSString* name = [NSString stringWithUTF8String:w.mil_path.c_str()];
            NSData* data = [NSData dataWithBytes:w.data.data() length:w.data.size()];
            wdict[name] = @{@"offset": @0, @"data": data};
        }

        id desc = ((id (*)(Class, SEL, id, id, id))objc_msgSend)(
            g_ANEDesc, @selector(modelWithMILText:weights:optionsPlist:),
            mil_data, wdict.count > 0 ? wdict : @{}, nil);
        if (!desc) {
            KUSEU_LOG(Error, "ane", "descriptor_nil", "modelWithMILText:weights:optionsPlist: returned nil");
            return nullptr;
        }

        id mdl = ((id (*)(Class, SEL, id))objc_msgSend)(
            g_ANEInMem, @selector(inMemoryModelWithDescriptor:), desc);
        if (!mdl) {
            KUSEU_LOG(Error, "ane", "model_nil", "inMemoryModelWithDescriptor: returned nil");
            return nullptr;
        }

        id hex_id = ((id (*)(id, SEL))objc_msgSend)(mdl, @selector(hexStringIdentifier));
        NSString* tmp_dir = [NSTemporaryDirectory() stringByAppendingPathComponent:hex_id];
        NSFileManager* fm = [NSFileManager defaultManager];
        [fm createDirectoryAtPath:[tmp_dir stringByAppendingPathComponent:@"weights"]
            withIntermediateDirectories:YES
                             attributes:nil
                                  error:nil];
        [mil_data writeToFile:[tmp_dir stringByAppendingPathComponent:@"model.mil"] atomically:YES];

        for (const auto& w : weights) {
            NSString* name = [NSString stringWithUTF8String:w.mil_path.c_str()];
            NSString* rel = [name hasPrefix:@"@model_path/"] ? [name substringFromIndex:12] : name;
            NSString* full = [tmp_dir stringByAppendingPathComponent:rel];
            [fm createDirectoryAtPath:[full stringByDeletingLastPathComponent]
                withIntermediateDirectories:YES
                                 attributes:nil
                                      error:nil];
            NSData* data = [NSData dataWithBytes:w.data.data() length:w.data.size()];
            [data writeToFile:full atomically:YES];
        }

        KernelStats stats{};
        const uint64_t tc0 = mach_absolute_time();
        BOOL compiled = ((BOOL (*)(id, SEL, unsigned int, id, NSError**))objc_msgSend)(
            mdl, @selector(compileWithQoS:options:error:), 21, @{}, &err);
        stats.compile_ms = ticks_to_ms(mach_absolute_time() - tc0);
        if (!compiled) {
            KUSEU_LOG(Error, "ane", "compile_failed", err ? [[err description] UTF8String] : "unknown");
            [fm removeItemAtPath:tmp_dir error:nil];
            return nullptr;
        }

        const uint64_t tl0 = mach_absolute_time();
        BOOL loaded = ((BOOL (*)(id, SEL, unsigned int, id, NSError**))objc_msgSend)(
            mdl, @selector(loadWithQoS:options:error:), 21, @{}, &err);
        if (!loaded) {
            usleep(100000);
            err = nil;
            loaded = ((BOOL (*)(id, SEL, unsigned int, id, NSError**))objc_msgSend)(
                mdl, @selector(loadWithQoS:options:error:), 21, @{}, &err);
        }
        stats.load_ms = ticks_to_ms(mach_absolute_time() - tl0);
        if (!loaded) {
            KUSEU_LOG(Error, "ane", "load_failed", err ? [[err description] UTF8String] : "unknown");
            [fm removeItemAtPath:tmp_dir error:nil];
            return nullptr;
        }

        compile_count_++;
        {
            char kv[128];
            std::snprintf(kv, sizeof(kv), "\"compile_ms\":%.2f,\"load_ms\":%.2f,\"compile_idx\":%d",
                          stats.compile_ms, stats.load_ms, compile_count_);
            KUSEU_LOG_KV(Info, "ane", "kernel_ready", "", 0, kv);
        }

        auto impl = std::make_unique<AneKernel::Impl>();
        impl->model = mdl;
        impl->tmp_dir = tmp_dir;
        impl->input_bytes = input_bytes;
        impl->output_bytes = output_bytes;

        NSMutableArray* w_ins = [NSMutableArray arrayWithCapacity:input_bytes.size()];
        NSMutableArray* i_idx = [NSMutableArray arrayWithCapacity:input_bytes.size()];
        for (size_t i = 0; i < input_bytes.size(); ++i) {
            IOSurfaceRef s = create_surface(input_bytes[i]);
            impl->io_inputs.push_back(s);
            [w_ins addObject:((id (*)(Class, SEL, IOSurfaceRef))objc_msgSend)(
                                 g_ANEIO, @selector(objectWithIOSurface:), s)];
            [i_idx addObject:@(i)];
        }

        NSMutableArray* w_outs = [NSMutableArray arrayWithCapacity:output_bytes.size()];
        NSMutableArray* o_idx = [NSMutableArray arrayWithCapacity:output_bytes.size()];
        for (size_t i = 0; i < output_bytes.size(); ++i) {
            IOSurfaceRef s = create_surface(output_bytes[i]);
            impl->io_outputs.push_back(s);
            [w_outs addObject:((id (*)(Class, SEL, IOSurfaceRef))objc_msgSend)(
                                  g_ANEIO, @selector(objectWithIOSurface:), s)];
            [o_idx addObject:@(i)];
        }

        impl->request = ((id (*)(Class, SEL, id, id, id, id, id, id, id))objc_msgSend)(
            g_ANEReq,
            @selector(requestWithInputs:inputIndices:outputs:outputIndices:weightsBuffer:perfStats:procedureIndex:),
            w_ins, i_idx, w_outs, o_idx, nil, nil, @0);

        return std::unique_ptr<AneKernel>(new AneKernel(std::move(impl), stats));
    }
}

std::vector<uint8_t> AneRuntime::build_fp16_weight_blob(const float* src, int rows, int cols) {
    const size_t n = static_cast<size_t>(rows) * static_cast<size_t>(cols);
    const size_t wsize = n * sizeof(_Float16);
    std::vector<uint8_t> buf(128 + wsize, 0);

    // 64-byte outer header + 64-byte chunk header (0xDEADBEEF magic)
    buf[0] = 0x01;
    buf[4] = 0x02;
    buf[64] = 0xEF;
    buf[65] = 0xBE;
    buf[66] = 0xAD;
    buf[67] = 0xDE;
    buf[68] = 0x01;
    buf[74] = 0x08;
    const uint32_t wsize32 = static_cast<uint32_t>(wsize);
    const uint32_t offset32 = 128;
    std::memcpy(buf.data() + 72, &wsize32, sizeof(wsize32));
    std::memcpy(buf.data() + 80, &offset32, sizeof(offset32));

    auto* fp16 = reinterpret_cast<_Float16*>(buf.data() + 128);
    for (size_t i = 0; i < n; ++i) {
        fp16[i] = static_cast<_Float16>(src[i]);
    }
    return buf;
}

std::vector<uint8_t> AneRuntime::build_int8_weight_blob(const float* src, int rows, int cols, float& out_scale) {
    const size_t n = static_cast<size_t>(rows) * static_cast<size_t>(cols);
    float max_abs = 0.0f;
    for (size_t i = 0; i < n; ++i) {
        const float a = std::fabs(src[i]);
        if (a > max_abs) max_abs = a;
    }
    out_scale = (max_abs > 0.0f) ? (max_abs / 127.0f) : 1.0f;

    std::vector<uint8_t> buf(64 + n, 0);
    buf[0] = 0xEF;
    buf[1] = 0xBE;
    buf[2] = 0xAD;
    buf[3] = 0xDE;
    buf[4] = 0x01;
    buf[10] = 0x08;

    auto* dst = reinterpret_cast<int8_t*>(buf.data() + 64);
    for (size_t i = 0; i < n; ++i) {
        const float v = std::clamp(src[i] / out_scale, -128.0f, 127.0f);
        dst[i] = static_cast<int8_t>(std::lrintf(v));
    }
    return buf;
}

std::string AneRuntime::generate_conv1x1_mil(int ch_in, int ch_out, int frames,
                                             const std::string& weight_path) {
    std::ostringstream m;
    m << "program(1.3)\n"
      << "[buildInfo = dict<string, string>({{\"coremlc-component-MIL\", \"3510.2.1\"}, "
      << "{\"coremlc-version\", \"3505.4.1\"}, "
      << "{\"coremltools-component-milinternal\", \"\"}, "
      << "{\"coremltools-version\", \"9.0\"}})]\n"
      << "{\n"
      << "    func main<ios18>(tensor<fp32, [1, " << ch_in << ", 1, " << frames << "]> x) {\n"
      << "        string c_pad_type = const()[name = string(\"c_pad_type\"), val = string(\"valid\")];\n"
      << "        tensor<int32, [2]> c_strides = const()[name = string(\"c_strides\"), val = tensor<int32, [2]>([1, 1])];\n"
      << "        tensor<int32, [4]> c_pad = const()[name = string(\"c_pad\"), val = tensor<int32, [4]>([0, 0, 0, 0])];\n"
      << "        tensor<int32, [2]> c_dilations = const()[name = string(\"c_dilations\"), val = tensor<int32, [2]>([1, 1])];\n"
      << "        int32 c_groups = const()[name = string(\"c_groups\"), val = int32(1)];\n"
      << "        string to_fp16 = const()[name = string(\"to_fp16\"), val = string(\"fp16\")];\n"
      << "        tensor<fp16, [1, " << ch_in << ", 1, " << frames << "]> x16 = cast(dtype = to_fp16, x = x)[name = string(\"cast_in\")];\n"
      << "        tensor<fp16, [" << ch_out << ", " << ch_in << ", 1, 1]> W = const()[name = string(\"W\"), "
      << "val = tensor<fp16, [" << ch_out << ", " << ch_in << ", 1, 1]>(BLOBFILE(path = string(\"" << weight_path << "\"), offset = uint64(64)))];\n"
      << "        tensor<fp16, [1, " << ch_out << ", 1, " << frames << "]> y16 = conv(dilations = c_dilations, groups = c_groups, pad = c_pad, pad_type = c_pad_type, strides = c_strides, weight = W, x = x16)[name = string(\"conv\")];\n"
      << "        string to_fp32 = const()[name = string(\"to_fp32\"), val = string(\"fp32\")];\n"
      << "        tensor<fp32, [1, " << ch_out << ", 1, " << frames << "]> y = cast(dtype = to_fp32, x = y16)[name = string(\"cast_out\")];\n"
      << "    } -> (y);\n"
      << "}\n";
    return m.str();
}

} // namespace kuseu::ane
