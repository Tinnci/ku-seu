# ku-seu

**Apple Neural Engine (ANE) accelerated native VST3 DiffSinger vocal synthesizer with a Metal Vocal Studio UI, OpenUtau parity, and agentic CLI/HTTP control.**

![CI](https://github.com/Tinnci/ku-seu/actions/workflows/ci.yml/badge.svg)
![Platform](https://img.shields.io/badge/platform-macOS%20Apple%20Silicon-000000?logo=apple)
![ANE](https://img.shields.io/badge/ANE%20M6-7.09%20TFLOPS%20%7C%20131%C3%97%20RT-10B981)
![Standard](https://img.shields.io/badge/C%2B%2B20-Objective--C%2B%2B%20%7C%20Metal-3B82F6)
![Format](https://img.shields.io/badge/format-VST3%20Instrument-8B5CF6)
[![License: MITNC-1.1](https://img.shields.io/badge/License-MITNC--1.1-red.svg)](LICENSE)

![ku-seu Metal Vocal Studio UI](docs/screenshot.png)

![ku-seu 2D Metal Timbre Space (Vocoflex-style RBF Voice Color Morphing)](docs/screenshot_timbre.png)

---

## Highlights

- **Direct Apple Neural Engine (ANE) Execution (No CoreML Overhead)** — Compiles DiffSinger acoustic diffusion (6-layer 768ch LynxNet2) and NSF-HiFiGAN vocoder subgraphs directly into **MIL 1.3** programs executed via `_ANEInMemoryModel` with 64-byte-aligned `IOSurface` FP16 DMA transfers, paired with Apple Accelerate (`vDSP`) for harmonic NSF source generation.
- **In-Process Native VST3 Instrument (`ku-seu.vst3`)** — Runs directly inside DAWs (verified in **Ableton Live 13**) with lock-free phrase audio swapping synchronized to `ProcessContext::projectTimeMusic`, 10 automatable VST3 parameters, and `getState()`/`setState()` persistence.
- **Native Metal Vocal Studio & 2D Timbre Space UI** — 60 fps Cocoa + Metal interface with a `Studio | Timbre` header switcher: switch seamlessly between the **Studio Piano Roll** (proportional consonant/vowel phoneme strips, gold F0 + vibrato curves, 7 expression lanes) and the **2D Timbre Space** (volumetric stage-spotlight shader, SDF anti-aliased timbre constellation curves, Gaussian RBF gravity spokes, directional multi-color morph cursor, and vertical Pitch/Formant fader).
- **OpenUtau Voicebank & `.ustx` Parity** — Directly loads existing OpenUtau DiffSinger voicebanks (`character.yaml`, `dsconfig.yaml`, `dsvocoder/vocoder.yaml`, `phonemes.json`, `dictionary-*.txt`) and `.ustx` projects, with 14-language G2P lookup, `+` multi-syllable continuation splitting, explicit `[en/s en/ah m]` overrides, per-phoneme `duration_ratio`, and vocal articulation presets (`belting`, `legato`, `staccato`, `breathy`, `whisper`, `operatic`).
- **Agentic-First Vocal Control (`kuseu-cli` + HTTP/JSON `:59990`)** — Zero-dependency localhost HTTP/JSON API embedded in both `ku-seu.vst3` and `kuseu_ui_preview`, enabling AI agents or scripts to inspect singers, edit lyrics/phonemes, tune phoneme timing ratios, apply vocal presets, and trigger ANE renders deterministically.

---

## Benchmarks (Apple M6, 16 GB Unified Memory, macOS)

Measured on the **Chiaki v1.7** DiffSinger voicebank (`chiaki_vocoder_2026.11.1.onnx` & `acoustic.onnx`, 44.1 kHz PCM):

| Stage | Backend | Latency | Speedup vs ORT CPU | Real-Time Factor | Fidelity vs FP32 |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **NSF-HiFiGAN Vocoder** (`T=32`, 16,384 samples) | **ANE MIL 1.3 (FP16)** | **2.844 ms** | **16.5×** (47.01 ms CPU) | **130.6× RT** | `cos = 0.986930` |
| **6L LynxNet2 Acoustic Diffusion** (20 steps, `T=256`) | **ANE MIL 1.3 (FP16)** | **25.09 ms** (1.303 ms/step · **7.09 TFLOPS**) | **16.4×** | **114.1× RT** | `cos = 0.999992` |
| **Full E2E Vocal Phrase** (5.96 s, 513 frames, 41 phonemes) | **Frontend + ANE Acoustic + vDSP NSF + ANE Vocoder** | **219.41 ms** | **5.9×** (1,294.7 ms CPU) | **27.1× RT** | End-to-End 44.1 kHz |

---

## Repository Layout

```text
ku-seu/
├── CMakeLists.txt
├── LICENSE
├── .github/
│   └── REPO_ABOUT.json             # GitHub About description & topics
├── docs/
│   ├── ARCHITECTURE.md             # ANE MIL 1.3 + DiffSinger + VST3 design spec
│   └── screenshot.png              # Retina Metal Vocal Studio UI capture
├── src/
│   ├── ane/                        # kuseu_ane: _ANEInMemoryModel runtime, MIL & FP16 weight blobs
│   ├── dsp/                        # kuseu_dsp: vDSP SourceModuleHnNSF, WAV writer, lock-free buffers
│   ├── diffsinger/                 # kuseu_ds: voicebank loader, .ustx I/O, 14-lang phonemizer, full engine
│   ├── agent/                      # kuseu_agent: embedded 127.0.0.1:59990 HTTP/JSON control server
│   └── vst3/                       # ku-seu.vst3: VST3 processor, controller, Metal Vocal Studio UI
└── tools/
    ├── onnx2mil/                   # ONNX → ANE MIL 1.3 compilers (vocoder & acoustic LynxNet2)
    ├── ane_probe/                  # Live M-series ANE MIL benchmark & voicebank probe
    ├── kuseu_cli/                  # Agentic CLI client (kuseu-cli)
    ├── ui_preview/                 # Standalone Metal UI preview + screenshot exporter
    └── kuseu_tests/                # End-to-end automated test suite
```

---

## Build, Test & Install (macOS Apple Silicon)

### Prerequisites
- macOS on Apple Silicon (M-series) with Xcode Command Line Tools (`AppleClang`)
- `cmake` (≥ 3.25), `ninja`, `onnxruntime` (`brew install cmake ninja onnxruntime`)
- Python 3 + `onnx` / `numpy` (for compiling ONNX voicebank graphs into `.cache/` ANE MIL bundles)
- Steinberg VST3 SDK in `ref/vst3sdk` (see [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md))

### Build & Run Tests
```bash
cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build

# Run automated E2E test suite
./build/kuseu_tests
```

### Install & Sign VST3 Plugin
```bash
cp -R build/VST3/Release/ku-seu.vst3 ~/Library/Audio/Plug-Ins/VST3/
codesign --force --deep --sign - ~/Library/Audio/Plug-Ins/VST3/ku-seu.vst3
codesign --verify --deep --strict ~/Library/Audio/Plug-Ins/VST3/ku-seu.vst3
```

### Launch Standalone Metal UI Preview
```bash
./build/bin/Release/kuseu_ui_preview
# Or export a Retina PNG screenshot headlessly:
./build/bin/Release/kuseu_ui_preview --screenshot docs/screenshot.png
```

---

## Agentic CLI (`kuseu-cli`) Quickstart

When `ku-seu.vst3` (inside Ableton Live) or `kuseu_ui_preview` is running, the embedded HTTP/JSON server listens on `127.0.0.1:59990`:

```bash
# Check status & available OpenUtau voicebanks
kuseu-cli status
kuseu-cli singers

# Load a .ustx vocal score & inspect notes/phonemes
kuseu-cli load-ustx /path/to/song.ustx
kuseu-cli notes

# Edit lyrics, override phonemes, tune consonant/vowel timing, or apply articulation presets
kuseu-cli set-lyric 0 "Some"
kuseu-cli set-phonemes 0 "en/s en/ah en/m"
kuseu-cli set-timing 0 "0.20,0.55,0.25"
kuseu-cli preset 0 belting

# Render vocal audio on Apple Neural Engine
kuseu-cli render /tmp/vocal_out.wav
```

---

## GitHub Repository Metadata

Ready-to-paste values for GitHub **About** (also stored in [`.github/REPO_ABOUT.json`](.github/REPO_ABOUT.json)):

- **Description**: `Apple Neural Engine (ANE) accelerated native VST3 DiffSinger vocal synthesizer with Metal Vocal Studio UI, OpenUtau parity, and agentic CLI/HTTP control.`
- **Topics**: `apple-neural-engine`, `ane`, `apple-silicon`, `diffsinger`, `openutau`, `vocal-synthesis`, `vst3`, `metal`, `cpp20`, `audio-plugin`, `ableton-live`, `agentic-audio`

---

## License & Acknowledgments

Released under the **MIT + No Capture License (MITNC-1.1)** — see [LICENSE](LICENSE).

Built with inspiration and technical references from:
- [stakira/OpenUtau](https://github.com/stakira/OpenUtau) — DiffSinger voicebank format, `.ustx` projects, and phonemizer conventions
- [steinbergmedia/vst3sdk](https://github.com/steinbergmedia/vst3sdk) — VST3 plugin SDK & validator
- [maderix/ANE](https://github.com/maderix/ANE) & [sbryngelson/ane-guide](https://github.com/sbryngelson/ane-guide) — Apple Neural Engine MIL 1.3 & `_ANEInMemoryModel` internals
