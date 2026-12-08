# Changelog

All notable changes to **ku-seu** are documented in this file.  
Format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and [Semantic Versioning](https://semver.org/).

## [Unreleased]

## [0.1.0] - 2026-12-08
### Added
- **Direct Apple Neural Engine (ANE) Execution**: MIL 1.3 + `_ANEInMemoryModel` + 64B-aligned `IOSurface` runtime for 6L LynxNet2 acoustic diffusion (**7.09 TFLOPS / 114.1× RT**) and NSF-HiFiGAN vocoder (**130.6× RT**).
- **In-Process Native VST3 Instrument (`ku-seu.vst3`)**: Verified in Ableton Live 13 with human-readable `RangeParameter`/`StringListParameter` controls, `getState()`/`setState()` persistence, explicit 0-sample PDC, and live DAW transport/meter telemetry.
- **Native Metal Vocal Studio UI**: Piano roll with Bar/Beat ruler, Follow Playhead, `-`/`+` zoom, 64-step `Cmd+Z` undo/redo, 300ms debounced Auto-Render, zero-friction visual phoneme picker popover, one-click vocal articulation presets (`Belt`/`Legato`/`Breathy`/`Whisper`), and stereo peak VU meter.
- **OpenUtau Parity & DAW Sync**: 14-language phonemizer, `.ustx` roundtrip, Standard MIDI (`.mid` + Lyric Meta) export, bidirectional Ableton phrase-split MIDI clip sync (`tools/sync_ableton_notes.py`), piecewise `TempoMap` multi-movement alignment, and 44.1/48/96 kHz host resampling.
- **Agentic Control (`kuseu-cli` + `:59990` HTTP/JSON)** & GitHub Actions CI/CD.
