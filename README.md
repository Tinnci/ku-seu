# ku-seu

> **ku-seu** — A modern, neural-acceleration-first, VST3-native reimplementation of OpenUtau for Apple Silicon.

## Core Goals
1. **Direct Apple Neural Engine (ANE) Execution**: Bypasses CoreML/ONNX Runtime overhead by compiling DiffSinger acoustic, variance, pitch, duration, and NSF-HiFiGAN vocoder subgraphs directly into **MIL 1.3** programs executed via `_ANEInMemoryModel` and zero-copy `IOSurface` FP16/INT8 tensors, paired with Metal/Accelerate (SME2/AMX) for non-ANE ops.
2. **In-Process Native VST3 First**: No external desktop app, no HTTP audio bridge, no sync lag. `ku-seu` runs directly inside your DAW (Ableton Live, Logic/Reaper, etc.) with lock-free phrase audio swapping synchronized to `ProcessContext::projectTimeMusic`.
3. **Full OpenUtau Voicebank Compatibility**: Directly loads existing OpenUtau DiffSinger voicebanks (`character.yaml`, `dsconfig.yaml`, `dsvocoder/vocoder.yaml`, `phonemes.json`, `dictionary-*.txt`) and `.ustx` projects.

## Repository Layout
```
ku-seu/
├── CMakeLists.txt
├── docs/
│   └── ARCHITECTURE.md          # Full ANE + DiffSinger + VST3 design spec
├── ref/                         # Shallow-cloned upstream references (gitignored)
│   ├── OpenUtau/                # stakira/OpenUtau (DiffSinger & USTX reference)
│   ├── ANE/                     # maderix/ANE (private _ANEInMemoryModel & MIL)
│   └── ane-guide/               # sbryngelson/ane-guide (ANE hardware specs)
├── src/
│   ├── ane/                     # kuseu_ane: Direct ANE runtime, MIL builder, weight blobs
│   ├── diffsinger/              # kuseu_ds: OpenUtau voicebank loader & 5-stage pipeline
│   ├── dsp/                     # kuseu_dsp: Lock-free phrase audio buffer & DSP utils
│   └── vst3/                    # kuseu_vst3: In-process VST3 processor/controller
└── tools/
    └── ane_probe/               # Live M-series ANE MIL benchmark & voicebank probe
```

## Quick Build & Run (macOS Apple Silicon)
```bash
cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build
./build/tools/ane_probe/kuseu_ane_probe ~/Library/OpenUtau/Singers/Chiaki
```
