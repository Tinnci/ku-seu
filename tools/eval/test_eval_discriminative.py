#!/usr/bin/env python3
"""Discriminative sanity tests for ku-seu's Vocal Evaluation Suite.

Verifies Section 5 of docs/vocal_eval_framework.md:
  (a) Clean Natural Vocal (reference natural singing synthesis)
  (b) Buzzy / Zero-Phase Metallic Vocal (phase-locked harmonics + HF checkerboard/aliasing)
  (c) Comb-Filtered OLA Vocal (periodic OLA chunk phase jumps + short-delay comb filter)
  (d) Over-Smoothed Robotic Vocal (zero micro-prosody + smeared envelope + collapsed Mel GV)
  (e) Real ku-seu cached WAVs + Tier-3 reference-paired consistency + zero NaN/Inf invariants.

Usage:
  uv run --frozen python tools/eval/test_eval_discriminative.py
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np
from scipy import signal as sp_signal

# Allow direct execution via `uv run --frozen python tools/eval/test_eval_discriminative.py`
SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent.parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from eval_vocal import evaluate_audio_array, evaluate_wav  # noqa: E402

SR = 44100


def _biquad_formant(fc: float, bw: float, sr: int = SR) -> tuple[np.ndarray, np.ndarray]:
    """Minimum-phase 2-pole formant resonator."""
    r = math.exp(-math.pi * bw / sr)
    w = 2.0 * math.pi * fc / sr
    a = np.array([1.0, -2.0 * r * math.cos(w), r * r], dtype=np.float64)
    # Normalize peak gain near 1
    b = np.array([1.0 - r], dtype=np.float64)
    return b, a


def _apply_vowel_formants(x: np.ndarray, formants: list[tuple[float, float]], sr: int = SR) -> np.ndarray:
    """Cascade 3 vowel formants (minimum phase)."""
    y = x.copy()
    for fc, bw in formants:
        b, a = _biquad_formant(fc, bw, sr)
        y = sp_signal.lfilter(b, a, y)
    return y


def _assert_all_finite(obj: Any, prefix: str = "") -> None:
    if isinstance(obj, dict):
        for k, v in obj.items():
            _assert_all_finite(v, f"{prefix}.{k}")
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            _assert_all_finite(v, f"{prefix}[{i}]")
    elif isinstance(obj, float):
        assert math.isfinite(obj), f"Non-finite float at {prefix}: {obj}"


def synth_clean_natural_vocal(seed: int = 42) -> np.ndarray:
    """Synthesize a 3.6s multi-syllable natural singing phrase with formants, micro-prosody & C/V."""
    rng = np.random.default_rng(seed)
    # 8 syllables with realistic non-uniform musical durations (total 3.6s)
    notes_hz = [261.63, 293.66, 329.63, 392.00, 440.00, 392.00, 329.63, 293.66]
    syl_durs = [0.38, 0.52, 0.34, 0.58, 0.42, 0.54, 0.37, 0.45]
    vowels = [
        [(730, 90), (1090, 110), (2440, 140)],   # /a/
        [(530, 85), (1840, 110), (2480, 140)],   # /e/
        [(300, 75), (2250, 120), (3000, 160)],   # /i/
        [(570, 85), (840, 100), (2410, 140)],    # /o/
        [(440, 85), (1020, 105), (2240, 140)],   # /u/
        [(660, 90), (1720, 115), (2410, 140)],   # /ae/
        [(730, 90), (1090, 110), (2440, 140)],   # /a/
        [(530, 85), (1840, 110), (2480, 140)],   # /e/
    ]
    syl_lens = [int(round(d * SR)) for d in syl_durs]
    n = sum(syl_lens)
    t = np.arange(n, dtype=np.float64) / SR

    # Smooth F0 contour with natural 5.6 Hz vibrato (~30 cents) + >8 Hz micro-jitter (~0.3%)
    f0 = np.zeros(n, dtype=np.float64)
    pos = 0
    for f_note, L in zip(notes_hz, syl_lens):
        f0[pos : pos + L] = f_note
        pos += L
    sos_lp = sp_signal.butter(2, 16.0 / (0.5 * SR), btype="lowpass", output="sos")
    f0 = sp_signal.sosfiltfilt(sos_lp, f0)

    vibrato = 2.0 ** ((30.0 * np.sin(2.0 * np.pi * 5.6 * t)) / 1200.0)
    sos_jit = sp_signal.butter(2, [10.0 / (0.5 * SR), 30.0 / (0.5 * SR)], btype="bandpass", output="sos")
    jit_sig = sp_signal.sosfiltfilt(sos_jit, rng.standard_normal(n))
    jit_sig = jit_sig / max(float(np.std(jit_sig)), 1e-9) * 0.0032
    f0_inst = f0 * vibrato * (1.0 + jit_sig)

    # Natural glottal-like harmonic series with smooth (non-zero, non-random) glottal phase dispersion
    phase = 2.0 * np.pi * np.cumsum(f0_inst) / SR
    y_harm = np.zeros(n, dtype=np.float64)
    max_h = 30
    for k in range(1, max_h + 1):
        # Glottal source spectral slope ~ -12 dB/oct + smooth dispersive phase (natural vocal folds)
        amp = 1.0 / (k ** 1.75)
        phi_k = 0.25 * math.sin(0.28 * k)
        y_harm += amp * np.sin(k * phase + phi_k)

    # Apply per-syllable vowel formants with natural syllable dips + micro-shimmer + consonant bursts
    y_out = np.zeros(n, dtype=np.float64)
    shim_sig = sp_signal.sosfiltfilt(sos_jit, rng.standard_normal(n))
    shim_sig = shim_sig / max(float(np.std(shim_sig)), 1e-9) * 0.022

    sos_cons = sp_signal.butter(3, [3200.0 / (0.5 * SR), 8000.0 / (0.5 * SR)], btype="bandpass", output="sos")
    sos_asp = sp_signal.butter(2, [3000.0 / (0.5 * SR), 11000.0 / (0.5 * SR)], btype="bandpass", output="sos")
    asp_noise = sp_signal.sosfiltfilt(sos_asp, rng.standard_normal(n))
    asp_noise = asp_noise / max(float(np.std(asp_noise)), 1e-9) * 0.012

    pos = 0
    for formants, L in zip(vowels, syl_lens):
        s, e = pos, pos + L
        pos = e
        seg = _apply_vowel_formants(y_harm[s:e], formants, SR)
        seg = seg / max(float(np.std(seg)), 1e-9)

        env = np.ones(L, dtype=np.float64)
        dip_n = int(0.050 * SR)
        atk_n = int(0.045 * SR)
        rel_n = int(0.060 * SR)
        env[:dip_n] = 0.16
        env[dip_n : dip_n + atk_n] = np.linspace(0.16, 1.0, atk_n)
        env[L - rel_n :] = np.linspace(1.0, 0.18, rel_n)

        # Natural consonant fricative burst at syllable onset
        c_burst = np.zeros(L, dtype=np.float64)
        c_raw = sp_signal.sosfiltfilt(sos_cons, rng.standard_normal(dip_n))
        c_raw = c_raw / max(float(np.std(c_raw)), 1e-9)
        c_burst[:dip_n] = 0.18 * c_raw * np.hanning(dip_n)

        y_out[s:e] = seg * env * (1.0 + shim_sig[s:e]) + c_burst + asp_noise[s:e] * env

    y_out = y_out / max(float(np.max(np.abs(y_out))), 1e-9) * 0.7
    return y_out


def synth_buzzy_zero_phase_metallic(clean: np.ndarray, seed: int = 101) -> np.ndarray:
    """Synthesize a buzzy zero-phase metallic vocal with HF checkerboard/aliasing artifacts."""
    rng = np.random.default_rng(seed)
    n = len(clean)
    t = np.arange(n, dtype=np.float64) / SR

    notes_hz = [261.63, 293.66, 329.63, 392.00, 440.00, 392.00, 329.63, 293.66]
    syl_len = n // len(notes_hz)
    f0 = np.zeros(n, dtype=np.float64)
    for idx, fn in enumerate(notes_hz):
        f0[idx * syl_len : (idx + 1) * syl_len] = fn
    phase = 2.0 * np.pi * np.cumsum(f0) / SR

    # Pure zero-phase harmonic buzz: all harmonics phase-locked at 0 rad (cos(k * phase))
    # => constant inter-harmonic phase slope => group_delay_dispersion -> 0.0 rad/bin!
    buzz = np.zeros(n, dtype=np.float64)
    for k in range(1, 55):
        buzz += (1.0 / (k ** 0.85)) * np.cos(k * phase)
    buzz = buzz / max(float(np.std(buzz)), 1e-9)

    # Transposed-conv checkerboard aliasing: dense alternating non-harmonic HF spikes in 8-19 kHz
    aliasing = np.zeros(n, dtype=np.float64)
    for f_alias in np.linspace(8300.0, 19400.0, 28):
        aliasing += 0.10 * np.sin(2.0 * np.pi * f_alias * t + rng.uniform(0, 2 * np.pi))

    y_buzzy = buzz + aliasing
    y_buzzy = y_buzzy / max(float(np.max(np.abs(y_buzzy))), 1e-9) * 0.7
    return y_buzzy


def synth_comb_filtered_ola_vocal(clean: np.ndarray, seed: int = 202) -> np.ndarray:
    """Synthesize a comb-filtered OLA vocal with periodic chunk phase jumps & 3ms comb delay."""
    rng = np.random.default_rng(seed)
    n = len(clean)
    t = np.arange(n, dtype=np.float64) / SR

    # 1. Static short-delay comb filter (3.2 ms -> metallic hollow pipe notches)
    delay_samp = int(0.0032 * SR)
    y = clean.copy()
    y[delay_samp:] = 0.65 * y[delay_samp:] + 0.65 * clean[:-delay_samp]

    # 2. Periodic OLA chunk boundary phase tearing (~0.18s stride -> ~5.56 Hz shimmer)
    chunk_stride = int(0.18 * SR)
    ov = int(0.045 * SR)
    y_ola = y.copy()
    pos = chunk_stride
    while pos + ov < n:
        shift = int(rng.integers(25, 65))
        if pos + ov + shift < n:
            w = 0.5 * (1.0 - np.cos(np.pi * np.arange(ov) / ov))
            seg_a = y_ola[pos : pos + ov]
            seg_b = -y[pos + shift : pos + ov + shift]  # phase tear!
            y_ola[pos : pos + ov] = seg_a * (1.0 - w) + seg_b * w
        pos += chunk_stride

    # 3. Periodic 7.0 Hz OLA comb-shimmer modulation in 1-6 kHz + inter-frame phase jitter
    sos_mid = sp_signal.butter(3, [1000.0 / (0.5 * SR), 6000.0 / (0.5 * SR)], btype="bandpass", output="sos")
    y_mid = sp_signal.sosfiltfilt(sos_mid, y_ola)
    y_rest = y_ola - y_mid
    mod = 1.0 + 0.85 * np.sin(2.0 * np.pi * 7.0 * t)
    y_out = y_rest + y_mid * mod
    # Add periodic phase-tearing delay wobble (simulating unaligned OLA chunk phase drift)
    idx = np.arange(n, dtype=np.float64)
    wobble = 6.0 * np.sin(2.0 * np.pi * 11.0 * t)
    y_out = np.interp(np.clip(idx + wobble, 0, n - 1), idx, y_out)
    y_out = y_out / max(float(np.max(np.abs(y_out))), 1e-9) * 0.7
    return y_out


def synth_oversmoothed_robotic_vocal() -> np.ndarray:
    """Synthesize an over-smoothed robotic vocal: flat pitch, zero micro-prosody, smeared envelope."""
    dur = 3.6
    n = int(dur * SR)
    t = np.arange(n, dtype=np.float64) / SR

    # Dead-flat robotic pitch (single monotone / quantized step, zero jitter, zero vibrato)
    f0 = np.full(n, 310.0, dtype=np.float64)
    phase = 2.0 * np.pi * np.cumsum(f0) / SR

    # Static single vowel (no consonant bursts, no syllable dips, over-smoothed low-pass timbre)
    y = np.zeros(n, dtype=np.float64)
    for k in range(1, 18):
        y += (1.0 / (k ** 2.6)) * np.sin(k * phase + 0.37 * k * k)

    # Very broad, smeared formants (wide bandwidth > 320 Hz -> blurry over-smoothed vowel)
    y = _apply_vowel_formants(y, [(650, 350), (1350, 380), (2500, 420)], SR)

    # Heavy low-pass filter (muffled diffusion over-smoothing, steep negative spectral tilt)
    sos_lp = sp_signal.butter(4, 2400.0 / (0.5 * SR), btype="lowpass", output="sos")
    y = sp_signal.sosfiltfilt(sos_lp, y)

    # Almost completely flat temporal envelope (tiny 1 dB slow drift, no syllable separation)
    env = 0.95 + 0.05 * np.sin(2.0 * np.pi * 0.6 * t)
    y = y * env
    y = y / max(float(np.max(np.abs(y))), 1e-9) * 0.7
    return y


def run_tests() -> int:
    print("=== Running ku-seu Vocal Evaluation Discriminative Sanity Tests ===\n")

    clean_wav = synth_clean_natural_vocal()
    buzzy_wav = synth_buzzy_zero_phase_metallic(clean_wav)
    comb_wav = synth_comb_filtered_ola_vocal(clean_wav)
    robot_wav = synth_oversmoothed_robotic_vocal()

    r_clean = evaluate_audio_array(clean_wav, SR)
    r_buzzy = evaluate_audio_array(buzzy_wav, SR)
    r_comb = evaluate_audio_array(comb_wav, SR)
    r_robot = evaluate_audio_array(robot_wav, SR)

    for label, res in [
        ("Clean Natural", r_clean),
        ("Buzzy Zero-Phase", r_buzzy),
        ("Comb OLA", r_comb),
        ("Over-Smoothed Robotic", r_robot),
    ]:
        _assert_all_finite(res, label)
        s = res["scores"]
        g = res["gates"]
        m = res["tier1_dsp"]["metallic"]
        p = res["tier1_dsp"]["prosody"]
        a = res["tier1_dsp"]["articulation"]
        print(
            f"[{label:21s}] overall={g['overall']:4s} | "
            f"MetalRisk={s['metallic_risk_score']:5.1f} | "
            f"Artic={s['articulation_score']:5.1f} | "
            f"NatIdx={s['naturalness_index']:5.1f} | "
            f"GDD={m['group_delay_dispersion']:.2f} IFPC={m['phase_coherence_ifpc']:.2f} "
            f"Comb={m['comb_mod_peak_db']:.1f}dB CB={m['checkerboard_index']:.2f} "
            f"MelGV={m['mel_global_variance']:.2f} Dip={a['boundary_dip_db']:.1f}dB "
            f"Jit={p['micro_jitter_pct']:.2f}%"
        )

    print()

    # 1. Clean Natural Vocal assertions (Section 5.1)
    assert r_clean["scores"]["metallic_risk_score"] < 30.0, (
        f"Clean metallic_risk_score too high: {r_clean['scores']['metallic_risk_score']}"
    )
    assert r_clean["scores"]["naturalness_index"] > 70.0, (
        f"Clean naturalness_index too low: {r_clean['scores']['naturalness_index']}"
    )
    assert r_clean["scores"]["articulation_score"] > 65.0, (
        f"Clean articulation_score too low: {r_clean['scores']['articulation_score']}"
    )
    print("PASS [1/6]: Clean Natural Vocal satisfies baseline thresholds.")

    # 2. Buzzy / Zero-Phase Metallic Vocal assertions (Section 5.2)
    buzzy_delta = r_buzzy["scores"]["metallic_risk_score"] - r_clean["scores"]["metallic_risk_score"]
    assert buzzy_delta >= 25.0, f"Buzzy metallic risk delta too small: +{buzzy_delta:.2f} (need >= +25)"
    buzzy_flags = set(r_buzzy["gates"]["failed_metrics"] + r_buzzy["gates"]["warned_metrics"])
    assert buzzy_flags & {"group_delay_dispersion", "checkerboard_index", "hf_aliasing_ratio"}, (
        f"Buzzy failed to flag GDD/checkerboard/aliasing: {buzzy_flags}"
    )
    print(f"PASS [2/6]: Buzzy Zero-Phase Metallic clearly separated (+{buzzy_delta:.1f} MetallicRisk).")

    # 3. Comb-Filtered OLA Vocal assertions (Section 5.3)
    comb_delta = r_comb["scores"]["metallic_risk_score"] - r_clean["scores"]["metallic_risk_score"]
    assert comb_delta >= 20.0, f"Comb OLA metallic risk delta too small: +{comb_delta:.2f} (need >= +20)"
    assert (
        r_comb["tier1_dsp"]["metallic"]["comb_mod_peak_db"] > r_clean["tier1_dsp"]["metallic"]["comb_mod_peak_db"] + 3.0
        or r_comb["tier1_dsp"]["metallic"]["phase_coherence_ifpc"]
        < r_clean["tier1_dsp"]["metallic"]["phase_coherence_ifpc"] - 0.1
    ), "Comb OLA did not degrade comb_mod_peak_db or phase_coherence_ifpc!"
    print(f"PASS [3/6]: Comb-Filtered OLA Vocal clearly separated (+{comb_delta:.1f} MetallicRisk).")

    # 4. Over-Smoothed Robotic Vocal assertions (Section 5.4)
    art_drop = r_clean["scores"]["articulation_score"] - r_robot["scores"]["articulation_score"]
    nat_drop = r_clean["scores"]["naturalness_index"] - r_robot["scores"]["naturalness_index"]
    assert (
        r_robot["tier1_dsp"]["metallic"]["mel_global_variance"]
        < r_clean["tier1_dsp"]["metallic"]["mel_global_variance"] * 0.6
    ), "Robotic Mel GV not significantly lower than Clean!"
    assert art_drop >= 20.0, f"Robotic articulation drop too small: -{art_drop:.2f} (need >= 20)"
    assert nat_drop >= 15.0, f"Robotic naturalness drop too small: -{nat_drop:.2f} (need >= 15)"
    print(
        f"PASS [4/6]: Over-Smoothed Robotic Vocal clearly separated "
        f"(-{art_drop:.1f} Articulation, -{nat_drop:.1f} Naturalness)."
    )

    # 5. Tier-3 Reference-Paired consistency (self-pair vs degraded-pair)
    r_self = evaluate_audio_array(clean_wav, SR, x_ref=clean_wav, sr_ref=SR, ref_path="self")
    r_deg = evaluate_audio_array(buzzy_wav, SR, x_ref=clean_wav, sr_ref=SR, ref_path="clean")
    _assert_all_finite(r_self, "self_ref")
    _assert_all_finite(r_deg, "deg_ref")
    assert r_self["tier3_paired"]["mcd_db"] < 0.05, f"Self MCD non-zero: {r_self['tier3_paired']}"
    assert r_self["tier3_paired"]["mr_stft_loss"] < 0.05, f"Self MR-STFT non-zero: {r_self['tier3_paired']}"
    assert r_self["tier3_paired"]["vuv_f1"] > 0.99, f"Self VUV F1 < 0.99: {r_self['tier3_paired']}"
    assert r_deg["tier3_paired"]["mcd_db"] > 2.0, f"Degraded MCD too low: {r_deg['tier3_paired']}"
    assert r_deg["tier3_paired"]["mr_stft_loss"] > 0.3, f"Degraded MR-STFT too low: {r_deg['tier3_paired']}"
    print(
        f"PASS [5/6]: Tier-3 Paired metrics verified "
        f"(self MCD={r_self['tier3_paired']['mcd_db']:.3f} dB vs buzzy MCD={r_deg['tier3_paired']['mcd_db']:.2f} dB)."
    )

    # 6. Real ku-seu cached WAV sanity checks
    real_wavs = [
        REPO_ROOT / ".cache/test_full_e2e_singing.wav",
        REPO_ROOT / ".cache/our_time_ane_singing.wav",
    ]
    checked = 0
    for wp in real_wavs:
        if wp.exists():
            res = evaluate_wav(wp)
            _assert_all_finite(res, wp.name)
            assert res["schema_version"] == "1.0.0"
            assert res["elapsed_sec"] < 2.0, f"{wp.name} took too long: {res['elapsed_sec']}s"
            # Verify JSON serializability with allow_nan=False
            json.dumps(res, allow_nan=False)
            checked += 1
    assert checked > 0, "No cached ku-seu WAVs found to test!"
    print(f"PASS [6/6]: {checked} real ku-seu WAV(s) evaluated cleanly (<2s, finite JSON, schema 1.0.0).")

    print("\nALL 6 DISCRIMINATIVE TEST SUITES PASSED!")
    return 0


if __name__ == "__main__":
    sys.exit(run_tests())
