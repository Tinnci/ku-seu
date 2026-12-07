#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace kuseu::ane {

struct WeightEntry {
    std::string mil_path; // e.g. "@model_path/weights/weight.bin"
    std::vector<uint8_t> data;
};

struct KernelStats {
    double compile_ms = 0.0;
    double load_ms = 0.0;
    double eval_ms = 0.0;
};

class AneKernel {
public:
    ~AneKernel();
    AneKernel(AneKernel&& other) noexcept;
    AneKernel& operator=(AneKernel&& other) noexcept;
    AneKernel(const AneKernel&) = delete;
    AneKernel& operator=(const AneKernel&) = delete;

    // Write raw bytes directly into IOSurface input tensor `idx`.
    bool write_input(int idx, const void* data, size_t bytes);

    // Execute compiled MIL program on Apple Neural Engine (QoS 21).
    bool eval();

    // Read raw bytes directly from IOSurface output tensor `idx`.
    bool read_output(int idx, void* data, size_t bytes) const;

    const KernelStats& stats() const noexcept { return stats_; }

private:
    friend class AneRuntime;
    struct Impl;
    std::unique_ptr<Impl> impl_;
    KernelStats stats_{};

    explicit AneKernel(std::unique_ptr<Impl> impl, KernelStats stats);
};

class AneRuntime {
public:
    static AneRuntime& instance();

    // Dynamically loads AppleNeuralEngine.framework and resolves private ObjC classes.
    bool init();
    bool is_ready() const noexcept { return ready_; }

    // Compiles a MIL 1.3 text program + named weight blobs directly into ANE SRAM/execution slot.
    std::unique_ptr<AneKernel> compile(
        const std::string& mil_text,
        const std::vector<WeightEntry>& weights,
        const std::vector<size_t>& input_bytes,
        const std::vector<size_t>& output_bytes);

    int compile_count() const noexcept { return compile_count_; }

    // Builds a 128-byte-header + FP16 ANE weight blob from row-major float32 [rows x cols].
    static std::vector<uint8_t> build_fp16_weight_blob(const float* src, int rows, int cols);

    // Builds a 64-byte-header + symmetric INT8 ANE weight blob from row-major float32 [rows x cols].
    static std::vector<uint8_t> build_int8_weight_blob(const float* src, int rows, int cols, float& out_scale);

    // Generates a DiffSinger-shaped 1x1 Conv (channel projection) MIL 1.3 program:
    // Input: tensor<fp32, [1, ch_in, 1, frames]> -> cast fp16 -> conv1x1 -> cast fp32 -> Output: [1, ch_out, 1, frames]
    static std::string generate_conv1x1_mil(int ch_in, int ch_out, int frames,
                                            const std::string& weight_path = "@model_path/weights/weight.bin");

private:
    AneRuntime() = default;
    bool ready_ = false;
    int compile_count_ = 0;
};

} // namespace kuseu::ane
