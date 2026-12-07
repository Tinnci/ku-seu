# ku-seu Architecture Specification

## 1. Why Rewrite OpenUtau?
OpenUtau (`ref/OpenUtau`) is built on C# (.NET) + Avalonia UI + ONNX Runtime (CPU/CoreML EP) + an out-of-process HTTP VST3 Bridge (`OpenUtau Bridge.vst3`). For modern neural vocal synthesis (DiffSinger + NSF-HiFiGAN), this introduces four bottlenecks:
1. **CoreML EP Graph Fragmentation**: ONNX Runtime's CoreML Execution Provider frequently falls back to CPU on dynamic-length DiffSinger graphs, causing 30–60s render times for a 90-bar vocal track.
2. **Bridge Serialization Latency**: Out-of-process audio transfer via localhost HTTP (`missing 1 of 1 part audios`) causes synchronization lag and workflow friction.
3. **GC & Memory Copies**: Managed C# tensors copy mel-spectrograms and waveforms multiple times between ONNX Runtime, disk cache, and DAW playback.
4. **Underutilized Apple Silicon NPU**: Apple's Neural Engine (ANE) achieves double-digit FP16/INT8 TFLOPS at a fraction of GPU/CPU power when fed fixed-bucket static MIL 1.3 graphs via `_ANEInMemoryModel` + zero-copy `IOSurface` buffers.

## 2. Core Design Pillars of `ku-seu`

### Pillar A: Direct Apple Neural Engine (ANE) + Hybrid Metal/SME2 Backend (`kuseu_ane`)
Inspired by `maderix/ANE`, `sbryngelson/ane-guide`, and `thebasedcapital/ane-infer`:
- **Private ANE Runtime**: Dynamically resolves `_ANEInMemoryModelDescriptor`, `_ANEInMemoryModel`, `_ANEIOSurfaceObject`, and `_ANERequest` from `AppleNeuralEngine.framework`.
- **Bucketed Static Shapes**: DiffSinger phrases have variable frame counts `T`. Rather than recompiling per phrase, `ku-seu` compiles a small power-of-two / musical-bar shape bank (`T ∈ {64, 128, 256, 512, 1024}` frames, covering 0.7s to 11.9s at 44.1kHz / hop 512) and zero-pads/slices in `IOSurface` memory.
- **Operator Partitioning**:
  - **ANE (MIL 1.3 FP16 / INT8)**: WaveNet dilated Conv1D residual blocks (`acoustic.onnx`), Transformer/Conformer FFN & Attention projections (`linguistic-*.onnx`, `dur.onnx`, `pitch.onnx`, `variance.onnx`), and NSF-HiFiGAN upsampling ResBlocks (`vocoder.onnx`).
  - **Metal / ARM64 SME2 (`Accelerate`)**: Harmonic sine-source excitation (`SourceModuleHnNSF`), F0 curve interpolation, dynamic diffusion step scheduling, and overlap-add crossfading.

### Pillar B: OpenUtau DiffSinger Compatibility (`kuseu_ds`)
Maps directly to `ref/OpenUtau/OpenUtau.Core/DiffSinger/`:
- `DiffSingerSinger.cs` / `DiffSingerConfig.cs` → `kuseu::diffsinger::VoicebankConfig`
- `DiffSingerRenderer.cs` → 5-stage async pipeline:
  1. **Linguistic Encoder** (`linguistic-*.onnx`)
  2. **Duration Predictor** (`dur.onnx`)
  3. **Pitch Predictor** (`pitch.onnx`)
  4. **Variance Predictor** (`variance.onnx` — breathiness, tension, energy, voicing)
  5. **Acoustic Diffusion** (`acoustic.onnx`, shallow diffusion / continuous acceleration)
  6. **Neural Vocoder** (`chiaki_vocoder` / `nsf_hifigan`, 128-bin mel + F0 → 44.1 kHz PCM)

### Pillar C: In-Process Native VST3 (`kuseu_vst3`)
- **Zero Bridge**: Compiles directly as a `.vst3` bundle loaded in-process by Ableton Live / Reaper / Cubase.
- **Lock-Free Audio Thread**: `IAudioProcessor::process()` reads `ProcessContext::projectTimeSamples` and mixes from `kuseu::dsp::LockFreePhraseTimeline` via `std::atomic_load` (zero locks, zero heap allocations on audio thread).
- **Incremental Phrase Re-rendering**: Editing a note or lyric in the embedded Metal piano-roll invalidates only the affected phrase (~2–4 seconds), dispatches it to the ANE worker thread, and atomically swaps the rendered `RenderedPhrase` into the timeline in < 100 ms.

## 3. Milestone Roadmap
- **M0 (Current)**: Repo scaffold, shallow-cloned references (`OpenUtau`, `ANE`, `ane-guide`), working `kuseu_ane` MIL 1.3 runtime, `kuseu_ds` voicebank loader, and live Apple M6 ANE hardware benchmark (`kuseu_ane_probe`).
- **M1**: ONNX-to-MIL 1.3 compiler (`tools/onnx2mil`) targeting `NSF-HiFiGAN` vocoder (`chiaki_vocoder_2026.11.1.onnx`) first — immediate end-to-end mel → WAV on ANE.
- **M2**: Full DiffSinger Acoustic WaveNet + Diffusion loop on ANE + Metal.
- **M3**: Steinberg `vst3sdk` integration (`KUSEU_BUILD_VST3=ON`) + Cocoa/Metal piano-roll `IPlugView` + `.ustx` import/export.
