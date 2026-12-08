#!/usr/bin/env python3
"""ku-seu Tier-1 DSP & Tier-3 Reference-Paired Vocal Evaluation Suite.

Implements the full 3-tier specification in docs/vocal_eval_framework.md:
  - Tier 1 (local CPU, numpy+scipy, < 2s):
      * Metallic / Phase / Buzz / Comb / Aliasing / Over-Smoothing:
        hnr_low_db, hnr_mid_db, hnr_high_db, phase_coherence_ifpc,
        group_delay_dispersion, comb_mod_peak_db, hf_aliasing_ratio,
        checkerboard_index, mel_global_variance, ms_high_ratio_db,
        spectral_tilt_db_oct
      * Pitch & Prosody Naturalness:
        f0_median_hz, voiced_ratio, micro_jitter_pct (>8 Hz detrended),
        micro_shimmer_db (>8 Hz detrended), vibrato_rate_hz,
        vibrato_extent_cents, formant_bw_hz
      * Articulation Clarity:
        syllabic_mod_depth, boundary_dip_db, cv_burst_ratio_db
  - Tier 3 (when --ref is provided):
      * mcd_db (Kubichek 24-MFCC), mr_stft_loss (512/1024/2048),
        log_f0_rmse_cents, periodicity_rmse, vuv_f1
  - Composite 0-100 scores & PASS/WARN/FAIL gates matching schema_version 1.0.0.

Usage:
  uv run --frozen python tools/eval/eval_vocal.py <wav> [--ref <ref_wav>] [--json out.json] [--md out.md]
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
from scipy import fft as sp_fft
from scipy import signal as sp_signal
from scipy.io import wavfile

EPS = 1e-12
TARGET_SR = 44100


# ---------------------------------------------------------------------------
# Audio I/O & Pre-processing
# ---------------------------------------------------------------------------


def _safe_float(v: float, default: float = 0.0) -> float:
    f = float(v)
    return f if math.isfinite(f) else default


def load_audio(path: str | Path) -> tuple[np.ndarray, int, dict[str, Any]]:
    """Load WAV as float64 mono at 44100 Hz, DC-removed, with loudness metadata."""
    p = Path(path)
    sr, data = wavfile.read(str(p))

    if data.dtype == np.int16:
        x = data.astype(np.float64) / 32768.0
    elif data.dtype == np.int32:
        x = data.astype(np.float64) / 2147483648.0
    elif data.dtype == np.uint8:
        x = (data.astype(np.float64) - 128.0) / 128.0
    else:
        x = data.astype(np.float64)

    if x.ndim > 1:
        x = np.mean(x, axis=1)

    if sr != TARGET_SR and len(x) > 16:
        g = math.gcd(int(sr), TARGET_SR)
        x = sp_signal.resample_poly(x, TARGET_SR // g, int(sr) // g).astype(np.float64)
        sr = TARGET_SR

    if len(x) > 0:
        x = x - float(np.mean(x))

    peak = float(np.max(np.abs(x))) if len(x) > 0 else 0.0
    rms = float(np.sqrt(np.mean(x * x))) if len(x) > 0 else 0.0
    peak_dbfs = _safe_float(20.0 * np.log10(max(peak, 1e-9)), -180.0)
    rms_dbfs = _safe_float(20.0 * np.log10(max(rms, 1e-9)), -180.0)

    meta = {
        "path": str(p),
        "ref_path": None,
        "sample_rate": int(sr),
        "duration_sec": round(_safe_float(len(x) / max(sr, 1)), 4),
        "active_duration_sec": 0.0,
        "peak_dbfs": round(peak_dbfs, 3),
        "rms_dbfs": round(rms_dbfs, 3),
    }
    return x, int(sr), meta


def frame_signal(x: np.ndarray, frame_len: int, hop_len: int) -> np.ndarray:
    """Slice 1D signal into overlapping frames of shape (num_frames, frame_len)."""
    if len(x) < frame_len:
        x = np.pad(x, (0, frame_len - len(x)))
    n_frames = 1 + (len(x) - frame_len) // hop_len
    stride = x.strides[0]
    return np.lib.stride_tricks.as_strided(
        x, shape=(n_frames, frame_len), strides=(hop_len * stride, stride)
    ).copy()


def compute_stft(
    x: np.ndarray, sr: int, n_fft: int = 2048, hop_len: int = 512
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute zero-phase-windowed complex STFT returning (freqs, times, Z[freq, frame]).

    Multiplying bin k by (-1)^k centers the Hann window at t=0 of each frame, eliminating
    the +/-pi/2 fractional-bin phase error so harmonic phase & group-delay dispersion are exact.
    """
    if len(x) < n_fft:
        x = np.pad(x, (0, n_fft - len(x)))
    freqs, times, Z = sp_signal.stft(
        x,
        fs=sr,
        window="hann",
        nperseg=n_fft,
        noverlap=n_fft - hop_len,
        nfft=n_fft,
        boundary="zeros",
        padded=True,
    )
    # Center Hann window at frame midpoint (zero-phase windowing): (-1)^k = exp(-j*pi*k)
    sign = np.where((np.arange(Z.shape[0]) & 1) == 0, 1.0, -1.0)
    Z = Z * sign[:, None]
    return freqs, times, Z


def active_frame_mask(frame_rms: np.ndarray, rel_db: float = 35.0, abs_dbfs: float = -50.0) -> np.ndarray:
    """Return boolean mask of active vocal frames."""
    if len(frame_rms) == 0:
        return np.zeros(0, dtype=bool)
    rms_db = 20.0 * np.log10(np.maximum(frame_rms, 1e-9))
    peak_db = float(np.percentile(rms_db, 98))
    thresh = max(abs_dbfs, peak_db - rel_db)
    mask = rms_db >= thresh
    if not np.any(mask):
        mask = rms_db >= (float(np.max(rms_db)) - 10.0)
    return mask


# ---------------------------------------------------------------------------
# Mel Filterbank (128-bin, 40 Hz - 16 kHz, matching ku-seu DiffSinger)
# ---------------------------------------------------------------------------


def _hz_to_mel(hz: np.ndarray) -> np.ndarray:
    return 2595.0 * np.log10(1.0 + hz / 700.0)


def _mel_to_hz(mel: np.ndarray) -> np.ndarray:
    return 700.0 * (10.0 ** (mel / 2595.0) - 1.0)


def build_mel_filterbank(
    sr: int, n_fft: int = 2048, n_mels: int = 128, fmin: float = 40.0, fmax: float = 16000.0
) -> np.ndarray:
    """Build Slaney-normalized 128-bin mel filterbank."""
    fmax = min(fmax, 0.5 * sr)
    n_bins = n_fft // 2 + 1
    freqs = np.linspace(0.0, 0.5 * sr, n_bins)
    mels = np.linspace(_hz_to_mel(np.array(fmin)), _hz_to_mel(np.array(fmax)), n_mels + 2)
    hz_pts = _mel_to_hz(mels)

    fb = np.zeros((n_mels, n_bins), dtype=np.float64)
    for m in range(n_mels):
        left, center, right = hz_pts[m], hz_pts[m + 1], hz_pts[m + 2]
        up = (freqs - left) / max(center - left, EPS)
        down = (right - freqs) / max(right - center, EPS)
        tri = np.maximum(0.0, np.minimum(up, down))
        fb[m] = tri * (2.0 / max(right - left, EPS))
    return fb


# ---------------------------------------------------------------------------
# F0 Extraction (YIN CMND + Parabolic Refinement)
# ---------------------------------------------------------------------------


def extract_f0_and_periodicity(
    x: np.ndarray,
    sr: int,
    frame_len: int = 2048,
    hop_len: int = 512,
    fmin: float = 80.0,
    fmax: float = 1100.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Extract F0 (Hz, 0=unvoiced), periodicity p(t) in [0,1], and frame RMS."""
    frames = frame_signal(x, frame_len, hop_len)
    n_frames = frames.shape[0]
    frame_rms = np.sqrt(np.mean(frames * frames, axis=1))
    active = active_frame_mask(frame_rms, rel_db=35.0, abs_dbfs=-50.0)

    tau_min = max(2, int(sr / fmax))
    tau_max = min(frame_len // 2 - 2, int(sr / fmin))

    f0 = np.zeros(n_frames, dtype=np.float64)
    periodicity = np.zeros(n_frames, dtype=np.float64)
    if tau_max <= tau_min + 2:
        return f0, periodicity, frame_rms

    sos = sp_signal.butter(
        3, [65.0 / (0.5 * sr), min(2600.0, 0.45 * sr) / (0.5 * sr)], btype="bandpass", output="sos"
    )
    x_bp = sp_signal.sosfiltfilt(sos, x) if len(x) > 32 else x
    bp_frames = frame_signal(x_bp, frame_len, hop_len)

    n_fft = 1 << int(math.ceil(math.log2(2 * frame_len)))
    W = frame_len // 2

    for i in range(n_frames):
        if not active[i]:
            continue
        fr = bp_frames[i] - np.mean(bp_frames[i])
        e0 = float(np.dot(fr[:W], fr[:W]))
        if e0 < 1e-10:
            continue

        a = np.zeros(n_fft, dtype=np.float64)
        b = np.zeros(n_fft, dtype=np.float64)
        a[:W] = fr[:W]
        b[:frame_len] = fr
        r = sp_fft.irfft(np.conj(sp_fft.rfft(a)) * sp_fft.rfft(b), n=n_fft)[: tau_max + 2]

        sq = fr * fr
        csum = np.concatenate([[0.0], np.cumsum(sq)])
        e_shift = csum[W : W + tau_max + 2] - csum[: tau_max + 2]

        d = np.maximum(0.0, e0 + e_shift - 2.0 * r)
        cmnd = np.ones_like(d)
        running_sum = np.cumsum(d[1:])
        lags = np.arange(1, len(d), dtype=np.float64)
        cmnd[1:] = d[1:] * lags / np.maximum(running_sum, EPS)

        seg = cmnd[tau_min : tau_max + 1]
        if len(seg) < 3:
            continue

        below = np.where(seg < 0.25)[0]
        if len(below) > 0:
            idx = int(below[0])
            while idx + 1 < len(seg) and seg[idx + 1] < seg[idx]:
                idx += 1
        else:
            idx = int(np.argmin(seg))

        tau = tau_min + idx
        per = float(np.clip(1.0 - float(cmnd[tau]), 0.0, 1.0))
        periodicity[i] = per

        if per >= 0.45:
            if 1 <= tau < len(cmnd) - 1:
                y0, y1, y2 = cmnd[tau - 1], cmnd[tau], cmnd[tau + 1]
                denom = y0 - 2.0 * y1 + y2
                delta = 0.5 * (y0 - y2) / denom if abs(denom) > 1e-12 else 0.0
                tau_ref = tau + float(np.clip(delta, -0.5, 0.5))
            else:
                tau_ref = float(tau)
            f0[i] = sr / max(tau_ref, 1.0)

    voiced = f0 > 0
    if np.sum(voiced) >= 5:
        f0_med = sp_signal.medfilt(f0, kernel_size=3)
        ratio = np.where(f0_med > 0, f0 / np.maximum(f0_med, EPS), 1.0)
        glitch = voiced & (f0_med > 0) & ((ratio > 1.7) | (ratio < 0.58))
        f0[glitch] = f0_med[glitch]

    return f0, periodicity, frame_rms


# ---------------------------------------------------------------------------
# Tier 1.1: Metallic / Phase / Comb / Aliasing / Over-Smoothing
# ---------------------------------------------------------------------------


def _wrap_angle(theta: np.ndarray) -> np.ndarray:
    """Principal-value angle wrapping to [-pi, pi)."""
    return (theta + np.pi) % (2.0 * np.pi) - np.pi


def compute_metallic_metrics(
    x: np.ndarray,
    freqs: np.ndarray,
    Z: np.ndarray,
    f0: np.ndarray,
    active: np.ndarray,
    sr: int,
    n_fft: int = 2048,
    hop_len: int = 512,
) -> dict[str, float]:
    """Compute all 11 Tier-1 metallic, phase, comb, aliasing & over-smoothing metrics."""
    n_frames = min(Z.shape[1], len(f0))
    mag = np.abs(Z[:, :n_frames])
    power = mag * mag
    phase = np.angle(Z[:, :n_frames])
    voiced = (f0[:n_frames] > 0) & active[:n_frames]
    voiced_idx = np.where(voiced)[0]
    act_idx = np.where(active[:n_frames])[0]
    nyq = 0.5 * sr

    # 1. Banded HNR (Low 0.08-2k, Mid 2-6k, High 6-16k)
    bands = {
        "hnr_low_db": (80.0, min(2000.0, 0.92 * nyq)),
        "hnr_mid_db": (2000.0, min(6000.0, 0.92 * nyq)),
        "hnr_high_db": (6000.0, min(16000.0, 0.95 * nyq)),
    }
    hnr_res: dict[str, float] = {}
    for name, (lo, hi) in bands.items():
        if len(voiced_idx) == 0 or hi <= lo + 50.0 or len(x) < 64:
            hnr_res[name] = 0.0
            continue
        sos = sp_signal.butter(4, [lo / nyq, hi / nyq], btype="bandpass", output="sos")
        xb = sp_signal.sosfiltfilt(sos, x)
        frames = frame_signal(xb, n_fft, hop_len)
        vals = []
        for idx in voiced_idx:
            if idx >= len(frames):
                continue
            tau0 = int(round(sr / max(f0[idx], 50.0)))
            if tau0 < 4 or tau0 >= n_fft // 2 - 2:
                continue
            fr = frames[idx]
            r_best = 0.0
            for tau in range(tau0 - 2, tau0 + 3):
                a, b = fr[:-tau], fr[tau:]
                denom = float(np.sqrt(np.dot(a, a) * np.dot(b, b)))
                if denom > 1e-12:
                    r_best = max(r_best, float(np.dot(a, b) / denom))
            r_c = float(np.clip(r_best, 1e-4, 0.9997))
            vals.append(float(np.clip(10.0 * math.log10(r_c / (1.0 - r_c)), -15.0, 35.0)))
        hnr_res[name] = float(np.median(vals)) if vals else 0.0

    # 2. Inter-Frame Phase Coherence (IFPC) on first 6 harmonics (trapezoidal F0 phase advance)
    bin_hz = sr / float(n_fft)
    ifpc_vals = []
    for t in voiced_idx:
        if t == 0 or not voiced[t - 1]:
            continue
        f_cur = f0[t]
        f_prev = f0[t - 1]
        # Skip melodic note jumps > 1.5 semitones
        if abs(12.0 * math.log2(max(f_cur, EPS) / max(f_prev, EPS))) > 1.5:
            continue
        f_mid = 0.5 * (f_cur + f_prev)
        max_m = min(6, int((0.42 * sr) / max(f_mid, 50.0)))
        if max_m < 2:
            continue
        cos_sum = 0.0
        cnt = 0
        for m in range(1, max_m + 1):
            k_m = int(round(m * f_mid / bin_hz))
            if 1 <= k_m < phase.shape[0] - 1:
                k_pk = k_m - 1 + int(np.argmax(mag[k_m - 1 : k_m + 2, t]))
                expected_inc = 2.0 * np.pi * m * f_mid * hop_len / float(sr)
                dphi = _wrap_angle(phase[k_pk, t] - phase[k_pk, t - 1] - expected_inc)
                cos_sum += math.cos(float(dphi))
                cnt += 1
        if cnt > 0:
            ifpc_vals.append(cos_sum / cnt)
    phase_coherence_ifpc = float(np.mean(ifpc_vals)) if ifpc_vals else 0.0

    # 3. Group-Delay Dispersion (GDD, rad/bin) via circular std of inter-harmonic phase slope
    # Restrict to significant harmonics (within -35 dB of frame peak) in 0.6-8 kHz so noise floor
    # doesn't pollute harmonic group delay.
    gdd_frames = []
    for t in voiced_idx:
        f_cur = f0[t]
        max_m = min(20, int(min(8000.0, 0.45 * sr) / max(f_cur, 50.0)))
        min_m = max(1, int(math.ceil(500.0 / max(f_cur, 50.0))))
        if max_m - min_m < 3:
            continue
        pk_frame = float(np.max(mag[:, t]))
        if pk_frame < 1e-8:
            continue
        mag_thresh = pk_frame * (10.0 ** (-35.0 / 20.0))
        h_phases = []
        for m in range(min_m, max_m + 1):
            k_m = int(round(m * f_cur / bin_hz))
            if 1 <= k_m < phase.shape[0] - 1:
                k_pk = k_m - 1 + int(np.argmax(mag[k_m - 1 : k_m + 2, t]))
                if mag[k_pk, t] >= mag_thresh:
                    h_phases.append(float(phase[k_pk, t]))
        if len(h_phases) >= 4:
            hp = np.array(h_phases, dtype=np.float64)
            tau_g_h = -_wrap_angle(hp[1:] - hp[:-1])
            R = float(np.clip(np.abs(np.mean(np.exp(1j * tau_g_h))), 1e-6, 1.0))
            gdd_frames.append(math.sqrt(max(0.0, -2.0 * math.log(R))))
    group_delay_dispersion = float(np.median(gdd_frames)) if gdd_frames else 0.0

    # 4. Comb-Filter / OLA Modulation Peak (2-15 Hz) on broadband-normalized 1-6 kHz envelope
    # Normalizing by low-band (0.15-1 kHz) energy isolates narrowband comb/OLA shimmer from natural
    # syllabic loudness contours, and local median detrending ignores 1/f roll-off.
    fs_env = sr / float(hop_len)
    comb_band = (freqs >= 1000.0) & (freqs <= min(6000.0, 0.45 * sr))
    low_ref_band = (freqs >= 150.0) & (freqs <= 1000.0)
    comb_mod_peak_db = 0.0
    if len(act_idx) >= 24 and np.any(comb_band) and np.any(low_ref_band):
        t0, t1 = int(act_idx[0]), int(act_idx[-1]) + 1
        e_mh = np.log10(np.sum(power[comb_band, t0:t1], axis=0) + 1e-10)
        e_lo = np.log10(np.sum(power[low_ref_band, t0:t1], axis=0) + 1e-10)
        env = sp_signal.detrend(e_mh - e_lo, type="linear")
        # High-pass > 2.5 Hz to reject slow macro-syllabic/phrase drift
        if len(env) >= 24:
            sos_hp = sp_signal.butter(2, 2.5 / (0.5 * fs_env), btype="highpass", output="sos")
            env = sp_signal.sosfiltfilt(sos_hp, env)
        span = len(env)
        n_mfft = max(256, 1 << int(math.ceil(math.log2(span * 4))))
        m_freqs = sp_fft.rfftfreq(n_mfft, d=1.0 / fs_env)
        m_pow = np.abs(sp_fft.rfft(env * np.hanning(span), n=n_mfft)) ** 2
        b_2_15 = (m_freqs >= 3.0) & (m_freqs <= 15.0)
        if np.sum(b_2_15) >= 8:
            p_sub = m_pow[b_2_15]
            p_db = 10.0 * np.log10(np.maximum(p_sub, EPS))
            # Local prominence above median-smoothed spectral floor (catches sharp tonal OLA spikes)
            k_med = min(len(p_db) | 1, max(11, int(round(3.0 / max(m_freqs[1] - m_freqs[0], EPS))) | 1))
            if k_med > len(p_db):
                k_med = len(p_db) if len(p_db) % 2 == 1 else len(p_db) - 1
            floor_db = sp_signal.medfilt(p_db, kernel_size=max(3, k_med))
            comb_mod_peak_db = float(np.max(p_db - floor_db))

    # 5. HF Aliasing Ratio (inter-harmonic valley energy in 8-20 kHz / total energy in 2-20 kHz)
    #    & Checkerboard Index (2nd-order freq diff ratio 8-20 kHz vs 1-4 kHz)
    b_8_20 = np.where((freqs >= 8000.0) & (freqs <= min(20000.0, 0.98 * nyq)))[0]
    b_2_20 = np.where((freqs >= 2000.0) & (freqs <= min(20000.0, 0.98 * nyq)))[0]
    b_1_4 = np.where((freqs >= 1000.0) & (freqs <= min(4000.0, 0.45 * sr)))[0]

    inter_num = 0.0
    total_den = 0.0
    cb_vals = []
    log_mag = np.log(np.maximum(mag, 1e-8))
    d2_freq = np.abs(log_mag[2:, :] - 2.0 * log_mag[1:-1, :] + log_mag[:-2, :])

    # Valid indices for d2_freq (shifted by -1)
    cb_hi_idx = b_8_20[(b_8_20 >= 1) & (b_8_20 < mag.shape[0] - 1)] - 1
    cb_lo_idx = b_1_4[(b_1_4 >= 1) & (b_1_4 < mag.shape[0] - 1)] - 1

    for t in voiced_idx:
        f_cur = f0[t]
        if len(b_8_20) > 0 and len(b_2_20) > 0:
            f_hi = freqs[b_8_20]
            # Distance to nearest harmonic
            rem = np.abs(f_hi - np.round(f_hi / max(f_cur, 50.0)) * f_cur)
            is_valley = rem > (0.15 * f_cur)
            inter_num += float(np.sum(power[b_8_20[is_valley], t]))
            total_den += float(np.sum(power[b_2_20, t]))
        if len(cb_hi_idx) > 2 and len(cb_lo_idx) > 2:
            num_cb = float(np.mean(d2_freq[cb_hi_idx, t]))
            den_cb = float(np.mean(d2_freq[cb_lo_idx, t]))
            if den_cb > 1e-8:
                cb_vals.append(num_cb / den_cb)

    hf_aliasing_ratio = float(inter_num / max(total_den, EPS)) if total_den > 0 else 0.0
    checkerboard_index = float(np.median(cb_vals)) if cb_vals else 0.0

    # 6. Mel Global Variance (128-bin natural log Mel, active frames) & MS High Ratio (10-30 vs 1-8 Hz)
    mel_fb = build_mel_filterbank(sr, n_fft=n_fft, n_mels=128, fmin=40.0, fmax=16000.0)
    mel_pow = np.dot(mel_fb, power[:, :n_frames])
    log_mel = np.log(np.maximum(mel_pow, 1e-10))

    if len(act_idx) >= 4:
        lm_act = log_mel[:, act_idx]
        mel_global_variance = float(np.mean(np.var(lm_act, axis=1)))
    else:
        mel_global_variance = 0.0

    ms_high_ratio_db = -20.0
    if len(act_idx) >= 16:
        t0, t1 = int(act_idx[0]), int(act_idx[-1]) + 1
        lm_span = log_mel[:, t0:t1]
        lm_span = lm_span - np.mean(lm_span, axis=1, keepdims=True)
        span = lm_span.shape[1]
        n_mfft = max(256, 1 << int(math.ceil(math.log2(span * 4))))
        m_freqs = sp_fft.rfftfreq(n_mfft, d=1.0 / fs_env)
        m_pow = np.abs(sp_fft.rfft(lm_span * np.hanning(span)[None, :], n=n_mfft, axis=1)) ** 2
        b_hi = (m_freqs >= 10.0) & (m_freqs <= min(30.0, 0.48 * fs_env))
        b_lo = (m_freqs >= 1.0) & (m_freqs <= 8.0)
        if np.any(b_hi) and np.any(b_lo):
            e_hi = float(np.sum(m_pow[:, b_hi]))
            e_lo = float(np.sum(m_pow[:, b_lo]))
            ms_high_ratio_db = float(10.0 * np.log10(max(e_hi, EPS) / max(e_lo, EPS)))

    # 7. Spectral Tilt (0.5-12 kHz, dB/octave)
    tilt_mask = (freqs >= 500.0) & (freqs <= min(12000.0, 0.92 * nyq))
    if np.sum(tilt_mask) >= 4 and len(act_idx) > 0:
        mean_pow_db = 10.0 * np.log10(np.maximum(np.mean(power[np.ix_(tilt_mask, act_idx)], axis=1), 1e-18))
        log2_f = np.log2(freqs[tilt_mask])
        slope, _ = np.polyfit(log2_f, mean_pow_db, 1)
        spectral_tilt_db_oct = float(slope)
    else:
        spectral_tilt_db_oct = -12.0

    return {
        "hnr_low_db": _safe_float(hnr_res["hnr_low_db"]),
        "hnr_mid_db": _safe_float(hnr_res["hnr_mid_db"]),
        "hnr_high_db": _safe_float(hnr_res["hnr_high_db"]),
        "phase_coherence_ifpc": _safe_float(phase_coherence_ifpc),
        "group_delay_dispersion": _safe_float(group_delay_dispersion),
        "comb_mod_peak_db": _safe_float(comb_mod_peak_db),
        "hf_aliasing_ratio": _safe_float(hf_aliasing_ratio),
        "checkerboard_index": _safe_float(checkerboard_index),
        "mel_global_variance": _safe_float(mel_global_variance),
        "ms_high_ratio_db": _safe_float(ms_high_ratio_db),
        "spectral_tilt_db_oct": _safe_float(spectral_tilt_db_oct),
    }


# ---------------------------------------------------------------------------
# Tier 1.2: Pitch & Prosody Naturalness (Detrended >8 Hz Jitter/Shimmer, Vibrato, Formant BW)
# ---------------------------------------------------------------------------


def _contiguous_runs(mask: np.ndarray, min_len: int) -> list[tuple[int, int]]:
    runs = []
    start = None
    for i in range(len(mask) + 1):
        val = bool(mask[i]) if i < len(mask) else False
        if val and start is None:
            start = i
        elif not val and start is not None:
            if i - start >= min_len:
                runs.append((start, i))
            start = None
    return runs


def compute_prosody_metrics(
    x: np.ndarray,
    freqs: np.ndarray,
    Z: np.ndarray,
    f0: np.ndarray,
    frame_rms: np.ndarray,
    active: np.ndarray,
    sr: int,
    n_fft: int = 2048,
    hop_len: int = 512,
) -> dict[str, float]:
    """Compute F0 median, voiced ratio, >8Hz detrended micro-jitter/shimmer, vibrato & formant BW."""
    n_frames = min(len(f0), len(active), Z.shape[1])
    voiced = (f0[:n_frames] > 0) & active[:n_frames]
    n_active = int(np.sum(active[:n_frames]))
    n_voiced = int(np.sum(voiced))
    voiced_ratio = float(n_voiced / max(n_active, 1))
    fs_f0 = sr / float(hop_len)

    if n_voiced < 4:
        return {
            "f0_median_hz": 0.0,
            "voiced_ratio": _safe_float(voiced_ratio),
            "micro_jitter_pct": 0.0,
            "micro_shimmer_db": 0.0,
            "vibrato_rate_hz": 0.0,
            "vibrato_extent_cents": 0.0,
            "formant_bw_hz": 120.0,
        }

    f0_median_hz = float(np.median(f0[:n_frames][voiced]))

    # 1. Detrended (> 8 Hz high-pass) micro-jitter (%) & micro-shimmer (dB) on voiced runs >= 150 ms
    min_run_150 = max(13, int(round(0.15 * fs_f0)))
    runs_150 = _contiguous_runs(voiced, min_run_150)
    sos_hp8 = sp_signal.butter(2, 8.0 / (0.5 * fs_f0), btype="highpass", output="sos")

    jit_vals, shim_vals = [], []
    for s, e in runs_150:
        f0_seg = f0[s:e]
        amp_db = 20.0 * np.log10(np.maximum(frame_rms[s:e], 1e-9))
        # Split sub-runs at note jumps > 1.5 semitones so melody steps don't pollute micro-jitter
        st = 12.0 * np.log2(np.maximum(f0_seg, EPS) / 440.0)
        jumps = np.where(np.abs(np.diff(st)) > 1.5)[0] + 1
        sub_bounds = [0, *jumps.tolist(), len(f0_seg)]
        for k in range(len(sub_bounds) - 1):
            a, b = sub_bounds[k], sub_bounds[k + 1]
            if b - a < 10:
                continue
            f_sub = f0_seg[a:b]
            a_sub = amp_db[a:b]
            f_hp = sp_signal.sosfiltfilt(sos_hp8, f_sub)
            a_hp = sp_signal.sosfiltfilt(sos_hp8, a_sub)
            jit = float(np.mean(np.abs(np.diff(f_hp))) / max(float(np.mean(f_sub)), EPS) * 100.0)
            shim = float(np.mean(np.abs(np.diff(a_hp))))
            jit_vals.append(jit)
            shim_vals.append(shim)

    micro_jitter_pct = float(np.median(jit_vals)) if jit_vals else 0.0
    micro_shimmer_db = float(np.median(shim_vals)) if shim_vals else 0.0

    # 2. Vibrato rate (4.5-7.5 Hz) & extent (cents, bandpassed 4-8 Hz) on voiced runs >= 400 ms
    min_run_400 = max(24, int(round(0.40 * fs_f0)))
    runs_400 = _contiguous_runs(voiced, min_run_400)
    sos_bp_vib = sp_signal.butter(2, [4.0 / (0.5 * fs_f0), 8.0 / (0.5 * fs_f0)], btype="bandpass", output="sos")
    vib_rates, vib_extents = [], []
    for s, e in runs_400:
        f0_seg = f0[s:e]
        cents = 1200.0 * np.log2(np.maximum(f0_seg, EPS) / max(float(np.median(f0_seg)), EPS))
        # Restrict to sustained sub-segments without >1.5 st note jumps
        jumps = np.where(np.abs(np.diff(cents)) > 150.0)[0] + 1
        sub_bounds = [0, *jumps.tolist(), len(cents)]
        for k in range(len(sub_bounds) - 1):
            a, b = sub_bounds[k], sub_bounds[k + 1]
            if b - a < min_run_400:
                continue
            c_sub = sp_signal.detrend(cents[a:b], type="linear")
            c_vib = sp_signal.sosfiltfilt(sos_bp_vib, c_sub)
            n_vfft = max(256, 1 << int(math.ceil(math.log2(len(c_vib) * 4))))
            v_freqs = sp_fft.rfftfreq(n_vfft, d=1.0 / fs_f0)
            v_spec = np.abs(sp_fft.rfft(c_vib * np.hanning(len(c_vib)), n=n_vfft)) ** 2
            vb = (v_freqs >= 4.5) & (v_freqs <= 7.5)
            if np.any(vb):
                pk = int(np.argmax(v_spec[vb]))
                vib_rates.append(float(v_freqs[vb][pk]))
                vib_extents.append(float(np.sqrt(2.0) * np.std(c_vib)))

    vibrato_rate_hz = float(np.median(vib_rates)) if vib_rates else 0.0
    vibrato_extent_cents = float(np.median(vib_extents)) if vib_extents else 0.0

    # 3. Formant Bandwidth Proxy (F1-F3 -3 dB half-power bandwidth via real-cepstrum liftered envelope)
    # Pre-emphasized log-magnitude spectrum liftered at quefrency <= 1.2 ms (~830 Hz, smooths out F0 harmonics)
    voiced_idx = np.where(voiced)[0]
    bw_vals = []
    if len(voiced_idx) > 0:
        x_pe = np.append(x[0], x[1:] - 0.97 * x[:-1]) if len(x) > 1 else x
        _, _, Z_pe = compute_stft(x_pe, sr, n_fft=n_fft, hop_len=hop_len)
        m_pe = np.abs(Z_pe[:, :n_frames])
        q_cut = max(12, int(round(0.0012 * sr)))  # ~53 samples @ 44.1 kHz
        f_range = np.where((freqs >= 300.0) & (freqs <= 3500.0))[0]
        bin_hz = sr / float(n_fft)

        # Subsample up to 60 voiced frames for speed
        step = max(1, len(voiced_idx) // 60)
        for t in voiced_idx[::step]:
            lm = np.log(np.maximum(m_pe[:, t], 1e-8))
            cep = sp_fft.irfft(lm, n=n_fft)
            lifter = np.zeros_like(cep)
            lifter[0] = 1.0
            lifter[1:q_cut] = 1.0
            lifter[-q_cut + 1 :] = 1.0
            env_db = (20.0 / math.log(10.0)) * np.real(sp_fft.rfft(cep * lifter))
            sub_env = env_db[f_range]
            peaks, _ = sp_signal.find_peaks(sub_env, distance=max(3, int(round(250.0 / bin_hz))), prominence=2.0)
            if len(peaks) == 0:
                continue
            # Take top 3 formants (F1-F3)
            peaks = peaks[:3]
            for pk in peaks:
                half_lvl = sub_env[pk] - 3.0
                left = pk
                while left > 0 and sub_env[left] > half_lvl:
                    left -= 1
                right = pk
                while right < len(sub_env) - 1 and sub_env[right] > half_lvl:
                    right += 1
                bw_hz = (right - left) * bin_hz
                if 20.0 <= bw_hz <= 800.0:
                    bw_vals.append(bw_hz)

    formant_bw_hz = float(np.median(bw_vals)) if bw_vals else 120.0

    return {
        "f0_median_hz": _safe_float(f0_median_hz),
        "voiced_ratio": _safe_float(voiced_ratio),
        "micro_jitter_pct": _safe_float(micro_jitter_pct),
        "micro_shimmer_db": _safe_float(micro_shimmer_db),
        "vibrato_rate_hz": _safe_float(vibrato_rate_hz),
        "vibrato_extent_cents": _safe_float(vibrato_extent_cents),
        "formant_bw_hz": _safe_float(formant_bw_hz),
    }


# ---------------------------------------------------------------------------
# Tier 1.3: Articulation & Word-Boundary Separation
# ---------------------------------------------------------------------------


def compute_articulation_metrics(
    freqs: np.ndarray,
    Z: np.ndarray,
    f0: np.ndarray,
    active: np.ndarray,
    sr: int,
    hop_len: int = 512,
) -> dict[str, float]:
    """Compute syllabic_mod_depth (2-10 Hz), boundary_dip_db, and cv_burst_ratio_db."""
    n_frames = min(Z.shape[1], len(active), len(f0))
    power = np.abs(Z[:, :n_frames]) ** 2
    fs_env = sr / float(hop_len)

    act_idx = np.where(active[:n_frames])[0]
    if len(act_idx) < 12:
        return {
            "syllabic_mod_depth": 0.0,
            "boundary_dip_db": 0.0,
            "cv_burst_ratio_db": -30.0,
        }

    t0, t1 = int(act_idx[0]), int(act_idx[-1]) + 1
    vox_mask = (freqs >= 300.0) & (freqs <= 3500.0)
    hf_mask = (freqs >= 2500.0) & (freqs <= min(10000.0, 0.45 * sr))
    lf_mask = (freqs >= 300.0) & (freqs <= 2500.0)

    e_vox = np.sqrt(np.mean(power[vox_mask, t0:t1], axis=0) + EPS)
    # 1. Syllabic Modulation Depth: std(E_vox^[2, 10 Hz]) / (mean(E_vox) + eps)
    if len(e_vox) >= 16:
        sos_syl = sp_signal.butter(2, [2.0 / (0.5 * fs_env), 10.0 / (0.5 * fs_env)], btype="bandpass", output="sos")
        e_bp = sp_signal.sosfiltfilt(sos_syl, e_vox)
        syllabic_mod_depth = float(np.std(e_bp) / (float(np.mean(e_vox)) + EPS))
    else:
        syllabic_mod_depth = 0.0

    # 2. Word/Syllable Boundary Dip Depth (dB) via find_peaks (min distance 100 ms)
    k_sm = max(1, int(round(0.03 * fs_env)))
    e_smooth = np.convolve(e_vox, np.ones(k_sm) / k_sm, mode="same") if k_sm > 1 else e_vox
    min_dist = max(2, int(round(0.10 * fs_env)))
    peaks, _ = sp_signal.find_peaks(e_smooth, distance=min_dist, prominence=0.05 * float(np.max(e_smooth)))
    dips = []
    for i in range(len(peaks) - 1):
        p1, p2 = int(peaks[i]), int(peaks[i + 1])
        if p2 > p1 + 1:
            valley = float(np.min(e_smooth[p1 : p2 + 1]))
            ref_pk = min(float(e_smooth[p1]), float(e_smooth[p2]))
            dips.append(float(20.0 * np.log10(max(ref_pk, EPS) / max(valley, EPS))))
    boundary_dip_db = float(np.median(dips)) if dips else 0.0

    # 3. Consonant-to-Vowel Burst Ratio (dB): P90(E_HF at onset/unvoiced) / median(E_LF at voiced)
    e_hf_all = np.mean(power[hf_mask, :n_frames], axis=0) + EPS
    e_lf_all = np.mean(power[lf_mask, :n_frames], axis=0) + EPS
    voiced = (f0[:n_frames] > 0) & active[:n_frames]
    unvoiced_act = (~voiced) & active[:n_frames]

    # Pre-voiced onset frames (40 ms before each voiced onset)
    onset_frames = max(1, int(round(0.04 * fs_env)))
    onset_mask = np.zeros(n_frames, dtype=bool)
    for t in range(1, n_frames):
        if voiced[t] and not voiced[t - 1]:
            lo_o = max(0, t - onset_frames)
            onset_mask[lo_o:t] = True

    c_mask = (unvoiced_act | onset_mask) & active[:n_frames]
    if np.sum(c_mask) < 3:
        # Fallback: frames with top 15% positive HF flux inside active region
        hf_diff = np.diff(e_hf_all, prepend=e_hf_all[0])
        c_mask = active[:n_frames] & (hf_diff >= np.percentile(hf_diff[active[:n_frames]], 85))

    if np.any(c_mask) and np.any(voiced):
        cv_burst_ratio_db = float(
            10.0 * np.log10(float(np.percentile(e_hf_all[c_mask], 90)) / (float(np.median(e_lf_all[voiced])) + EPS))
        )
    else:
        cv_burst_ratio_db = -30.0

    return {
        "syllabic_mod_depth": _safe_float(syllabic_mod_depth),
        "boundary_dip_db": _safe_float(boundary_dip_db),
        "cv_burst_ratio_db": _safe_float(cv_burst_ratio_db),
    }


# ---------------------------------------------------------------------------
# Tier 3: Reference-Paired A/B Comparison (--ref)
# ---------------------------------------------------------------------------


def compute_reference_metrics(
    x_syn: np.ndarray, sr_syn: int, x_ref: np.ndarray, sr_ref: int
) -> dict[str, float]:
    """Compute MCD (dB), MR-STFT Loss (512/1024/2048), Log-F0 RMSE (cents), Periodicity RMSE, V/UV F1."""
    if sr_ref != sr_syn:
        g = math.gcd(sr_syn, sr_ref)
        x_ref = sp_signal.resample_poly(x_ref, sr_syn // g, sr_ref // g)
    sr = sr_syn

    n = min(len(x_syn), len(x_ref))
    if n < 2048:
        return {
            "mcd_db": 0.0,
            "mr_stft_loss": 0.0,
            "log_f0_rmse_cents": 0.0,
            "periodicity_rmse": 0.0,
            "vuv_f1": 0.0,
        }
    xs = x_syn[:n]
    xr = x_ref[:n]
    xs_n = xs / max(float(np.sqrt(np.mean(xs * xs))), 1e-9)
    xr_n = xr / max(float(np.sqrt(np.mean(xr * xr))), 1e-9)

    # 1. Multi-Resolution STFT Loss (512/1024/2048)
    losses = []
    for n_fft in (512, 1024, 2048):
        hop = n_fft // 4
        _, _, Zs = compute_stft(xs_n, sr, n_fft=n_fft, hop_len=hop)
        _, _, Zr = compute_stft(xr_n, sr, n_fft=n_fft, hop_len=hop)
        m = min(Zs.shape[1], Zr.shape[1])
        Ms, Mr = np.abs(Zs[:, :m]), np.abs(Zr[:, :m])
        sc = float(np.linalg.norm(Mr - Ms) / (float(np.linalg.norm(Mr)) + EPS))
        mag = float(np.mean(np.abs(np.log(Mr + 1e-7) - np.log(Ms + 1e-7))))
        losses.append(sc + mag)
    mr_stft_loss = float(np.mean(losses))

    # 2. Kubichek MCD (24 MFCCs excluding c0)
    n_fft, hop = 2048, 512
    _, _, Zs = compute_stft(xs_n, sr, n_fft=n_fft, hop_len=hop)
    _, _, Zr = compute_stft(xr_n, sr, n_fft=n_fft, hop_len=hop)
    m = min(Zs.shape[1], Zr.shape[1])
    mel_fb = build_mel_filterbank(sr, n_fft=n_fft, n_mels=128)
    lm_s = np.log(np.maximum(np.dot(mel_fb, np.abs(Zs[:, :m]) ** 2), 1e-12))
    lm_r = np.log(np.maximum(np.dot(mel_fb, np.abs(Zr[:, :m]) ** 2), 1e-12))
    # Real cepstral coefficients of log-power mel spectrum (Kubichek 1993 normalization)
    c_s = (sp_fft.dct(lm_s, type=2, axis=0) / (2.0 * lm_s.shape[0]))[1:25, :]
    c_r = (sp_fft.dct(lm_r, type=2, axis=0) / (2.0 * lm_r.shape[0]))[1:25, :]

    f0_s, per_s, rms_s = extract_f0_and_periodicity(xs_n, sr, frame_len=n_fft, hop_len=hop)
    f0_r, per_r, rms_r = extract_f0_and_periodicity(xr_n, sr, frame_len=n_fft, hop_len=hop)
    k = min(len(f0_s), len(f0_r), c_s.shape[1])
    act_r = active_frame_mask(rms_r[:k])

    if np.any(act_r):
        diff_c = c_s[:, :k][:, act_r] - c_r[:, :k][:, act_r]
        mcd_db = float((10.0 / math.log(10.0)) * math.sqrt(2.0) * np.mean(np.linalg.norm(diff_c, axis=0)))
    else:
        mcd_db = 0.0

    # 3. Log-F0 RMSE (cents), Periodicity RMSE, V/UV F1
    vs = (f0_s[:k] > 0) & act_r
    vr = (f0_r[:k] > 0) & act_r
    both_v = vs & vr
    if np.any(both_v):
        cents_err = 1200.0 * np.log2(f0_s[:k][both_v] / f0_r[:k][both_v])
        log_f0_rmse_cents = float(np.sqrt(np.mean(cents_err ** 2)))
    else:
        log_f0_rmse_cents = 0.0

    periodicity_rmse = (
        float(np.sqrt(np.mean((per_s[:k][act_r] - per_r[:k][act_r]) ** 2))) if np.any(act_r) else 0.0
    )
    tp = int(np.sum(vs & vr))
    fp = int(np.sum(vs & (~vr) & act_r))
    fn = int(np.sum((~vs) & vr & act_r))
    vuv_f1 = float(2 * tp / max(2 * tp + fp + fn, 1))

    return {
        "mcd_db": round(_safe_float(mcd_db), 4),
        "mr_stft_loss": round(_safe_float(mr_stft_loss), 4),
        "log_f0_rmse_cents": round(_safe_float(log_f0_rmse_cents), 4),
        "periodicity_rmse": round(_safe_float(periodicity_rmse), 4),
        "vuv_f1": round(_safe_float(vuv_f1), 4),
    }


# ---------------------------------------------------------------------------
# Composite Scoring Rubric & Gate Verdicts (Section 3.1.4 & 4.1)
# ---------------------------------------------------------------------------


def _pen_low(val: float, pass_lo: float, fail_lo: float) -> tuple[float, str]:
    """Penalty when lower values are worse (PASS >= pass_lo, FAIL < fail_lo)."""
    if val >= pass_lo:
        return 0.0, "PASS"
    if val >= fail_lo:
        frac = (pass_lo - val) / max(pass_lo - fail_lo, EPS)
        return 0.5 * frac, "WARN"
    extra = (fail_lo - val) / max(pass_lo - fail_lo, EPS)
    return min(1.0, 0.5 + 0.5 * extra), "FAIL"


def _pen_high(val: float, pass_hi: float, fail_hi: float) -> tuple[float, str]:
    """Penalty when higher values are worse (PASS <= pass_hi, FAIL > fail_hi)."""
    if val <= pass_hi:
        return 0.0, "PASS"
    if val <= fail_hi:
        frac = (val - pass_hi) / max(fail_hi - pass_hi, EPS)
        return 0.5 * frac, "WARN"
    extra = (val - fail_hi) / max(fail_hi - pass_hi, EPS)
    return min(1.0, 0.5 + 0.5 * extra), "FAIL"


def _pen_band(
    val: float, fail_lo: float, pass_lo: float, pass_hi: float, fail_hi: float
) -> tuple[float, str]:
    """Two-sided penalty (PASS in [pass_lo, pass_hi], FAIL outside [fail_lo, fail_hi])."""
    if pass_lo <= val <= pass_hi:
        return 0.0, "PASS"
    if val < pass_lo:
        return _pen_low(val, pass_lo, fail_lo)
    return _pen_high(val, pass_hi, fail_hi)


def compute_scores_and_gates(
    metallic: dict[str, float],
    prosody: dict[str, float],
    articulation: dict[str, float],
) -> tuple[dict[str, float], dict[str, Any]]:
    """Compute Section 4.1 composite scores and PASS/WARN/FAIL gates."""
    metric_gates: dict[str, str] = {}

    r_hnr_lo, metric_gates["hnr_low_db"] = _pen_low(metallic["hnr_low_db"], 15.0, 11.0)
    r_hnr_mid, metric_gates["hnr_mid_db"] = _pen_band(metallic["hnr_mid_db"], 7.0, 10.0, 22.0, 26.0)
    r_hnr_hi, metric_gates["hnr_high_db"] = _pen_band(metallic["hnr_high_db"], -2.0, 2.0, 12.0, 16.0)
    r_banded_hnr = max(r_hnr_lo, r_hnr_mid, r_hnr_hi)

    r_ifpc, metric_gates["phase_coherence_ifpc"] = _pen_low(metallic["phase_coherence_ifpc"], 0.72, 0.52)
    r_gdd, metric_gates["group_delay_dispersion"] = _pen_band(
        metallic["group_delay_dispersion"], 0.15, 0.25, 1.15, 1.40
    )
    r_comb, metric_gates["comb_mod_peak_db"] = _pen_high(metallic["comb_mod_peak_db"], 9.0, 13.0)
    r_alias, metric_gates["hf_aliasing_ratio"] = _pen_high(metallic["hf_aliasing_ratio"], 0.04, 0.08)
    r_cb, metric_gates["checkerboard_index"] = _pen_high(metallic["checkerboard_index"], 1.25, 1.55)

    r_mel_gv, metric_gates["mel_global_variance"] = _pen_low(metallic["mel_global_variance"], 1.80, 1.10)
    r_ms_hi, metric_gates["ms_high_ratio_db"] = _pen_band(
        metallic["ms_high_ratio_db"], -20.0, -16.0, -6.0, -3.0
    )
    r_tilt, metric_gates["spectral_tilt_db_oct"] = _pen_band(
        metallic["spectral_tilt_db_oct"], -18.0, -15.5, -8.5, -6.5
    )

    r_jit, metric_gates["micro_jitter_pct"] = _pen_band(prosody["micro_jitter_pct"], 0.05, 0.12, 0.85, 1.30)
    r_shim, metric_gates["micro_shimmer_db"] = _pen_band(prosody["micro_shimmer_db"], 0.04, 0.08, 0.45, 0.70)
    r_fbw, metric_gates["formant_bw_hz"] = _pen_band(prosody["formant_bw_hz"], 55.0, 75.0, 210.0, 260.0)

    r_syl, metric_gates["syllabic_mod_depth"] = _pen_low(articulation["syllabic_mod_depth"], 0.22, 0.14)
    r_dip, metric_gates["boundary_dip_db"] = _pen_low(articulation["boundary_dip_db"], 6.0, 3.5)
    r_cv, metric_gates["cv_burst_ratio_db"] = _pen_band(
        articulation["cv_burst_ratio_db"], -25.0, -20.0, -6.0, -3.0
    )

    # Composite formulas from Section 4.1
    metallic_risk_score = 100.0 * (
        0.22 * r_gdd
        + 0.20 * r_ifpc
        + 0.18 * r_comb
        + 0.16 * r_cb
        + 0.14 * r_banded_hnr
        + 0.10 * r_alias
    )
    articulation_score = 100.0 * (1.0 - (0.35 * r_syl + 0.35 * r_dip + 0.20 * r_cv + 0.10 * r_fbw))
    dynamics_score = 100.0 * (1.0 - (0.45 * r_mel_gv + 0.35 * r_ms_hi + 0.20 * r_tilt))
    prosody_score = 100.0 * (1.0 - (0.45 * r_jit + 0.35 * r_shim + 0.20 * r_fbw))
    naturalness_index = (
        0.40 * (100.0 - metallic_risk_score)
        + 0.25 * dynamics_score
        + 0.20 * prosody_score
        + 0.15 * articulation_score
    )

    scores = {
        "metallic_risk_score": round(float(np.clip(metallic_risk_score, 0.0, 100.0)), 2),
        "articulation_score": round(float(np.clip(articulation_score, 0.0, 100.0)), 2),
        "naturalness_index": round(float(np.clip(naturalness_index, 0.0, 100.0)), 2),
        "dynamics_score": round(float(np.clip(dynamics_score, 0.0, 100.0)), 2),
        "prosody_score": round(float(np.clip(prosody_score, 0.0, 100.0)), 2),
    }

    g_metal = "PASS" if scores["metallic_risk_score"] <= 25.0 else ("WARN" if scores["metallic_risk_score"] <= 50.0 else "FAIL")
    g_art = "PASS" if scores["articulation_score"] >= 70.0 else ("WARN" if scores["articulation_score"] >= 50.0 else "FAIL")
    g_nat = "PASS" if scores["naturalness_index"] >= 75.0 else ("WARN" if scores["naturalness_index"] >= 55.0 else "FAIL")

    failed_metrics = [k for k, v in metric_gates.items() if v == "FAIL"]
    warned_metrics = [k for k, v in metric_gates.items() if v == "WARN"]

    core_metallic_keys = ("group_delay_dispersion", "comb_mod_peak_db", "checkerboard_index", "phase_coherence_ifpc")
    core_fail = any(metric_gates.get(k) == "FAIL" for k in core_metallic_keys)

    if "FAIL" in (g_metal, g_art, g_nat) or core_fail:
        overall = "FAIL"
    elif "WARN" in (g_metal, g_art, g_nat) or warned_metrics or failed_metrics:
        overall = "WARN"
    else:
        overall = "PASS"

    gates = {
        "overall": overall,
        "metallic_risk": g_metal,
        "articulation": g_art,
        "naturalness": g_nat,
        "failed_metrics": failed_metrics,
        "warned_metrics": warned_metrics,
    }
    return scores, gates


# ---------------------------------------------------------------------------
# Public Evaluation API
# ---------------------------------------------------------------------------


def evaluate_audio_array(
    x: np.ndarray,
    sr: int,
    meta: dict[str, Any] | None = None,
    x_ref: np.ndarray | None = None,
    sr_ref: int | None = None,
    ref_path: str | None = None,
) -> dict[str, Any]:
    """Run full Tier-1 (+ optional Tier-3) evaluation on a float64 mono waveform."""
    t_start = time.perf_counter()
    n_fft, hop_len = 2048, 512

    freqs, _, Z = compute_stft(x, sr, n_fft=n_fft, hop_len=hop_len)
    f0, _, frame_rms = extract_f0_and_periodicity(x, sr, frame_len=n_fft, hop_len=hop_len)
    active = active_frame_mask(frame_rms, rel_db=35.0, abs_dbfs=-50.0)

    metallic = compute_metallic_metrics(x, freqs, Z, f0, active, sr, n_fft=n_fft, hop_len=hop_len)
    prosody = compute_prosody_metrics(x, freqs, Z, f0, frame_rms, active, sr, n_fft=n_fft, hop_len=hop_len)
    articulation = compute_articulation_metrics(freqs, Z, f0, active, sr, hop_len=hop_len)
    scores, gates = compute_scores_and_gates(metallic, prosody, articulation)

    audio_meta = dict(meta) if meta else {
        "path": "<array>",
        "ref_path": ref_path,
        "sample_rate": int(sr),
        "duration_sec": round(_safe_float(len(x) / max(sr, 1)), 4),
        "peak_dbfs": round(_safe_float(20.0 * np.log10(max(float(np.max(np.abs(x))), 1e-9))), 3),
        "rms_dbfs": round(_safe_float(20.0 * np.log10(max(float(np.sqrt(np.mean(x * x))), 1e-9))), 3),
    }
    audio_meta["ref_path"] = ref_path
    audio_meta["active_duration_sec"] = round(_safe_float(int(np.sum(active)) * hop_len / max(sr, 1)), 4)

    tier3 = None
    if x_ref is not None and sr_ref is not None:
        tier3 = compute_reference_metrics(x, sr, x_ref, sr_ref)

    return {
        "schema_version": "1.0.0",
        "audio": audio_meta,
        "tier1_dsp": {
            "metallic": {k: round(_safe_float(v), 4) for k, v in metallic.items()},
            "prosody": {k: round(_safe_float(v), 4) for k, v in prosody.items()},
            "articulation": {k: round(_safe_float(v), 4) for k, v in articulation.items()},
        },
        "tier2_neural": None,
        "tier3_paired": tier3,
        "scores": scores,
        "gates": gates,
        "elapsed_sec": round(time.perf_counter() - t_start, 3),
    }


def evaluate_wav(wav_path: str | Path, ref_path: str | Path | None = None) -> dict[str, Any]:
    """Load WAV file(s) and run full evaluation."""
    x, sr, meta = load_audio(wav_path)
    x_ref, sr_ref = None, None
    if ref_path is not None:
        x_ref, sr_ref, _ = load_audio(ref_path)
    return evaluate_audio_array(
        x, sr, meta=meta, x_ref=x_ref, sr_ref=sr_ref, ref_path=str(ref_path) if ref_path else None
    )


# ---------------------------------------------------------------------------
# Markdown Formatting & CLI
# ---------------------------------------------------------------------------


def format_markdown_report(res: dict[str, Any]) -> str:
    """Format evaluation JSON as a Markdown report."""
    a = res["audio"]
    s = res["scores"]
    g = res["gates"]
    m = res["tier1_dsp"]["metallic"]
    p = res["tier1_dsp"]["prosody"]
    ar = res["tier1_dsp"]["articulation"]

    lines = [
        f"# Vocal Evaluation Report: `{Path(a.get('path', 'audio')).name}`",
        "",
        f"- **Overall Gate**: `{g['overall']}` | **Elapsed**: `{res.get('elapsed_sec', 0)}s`",
        f"- **Audio**: `{a['sample_rate']} Hz`, `{a['duration_sec']:.3f}s` (active `{a['active_duration_sec']:.3f}s`), Peak `{a['peak_dbfs']:.2f} dBFS`, RMS `{a['rms_dbfs']:.2f} dBFS`",
        "",
        "## Composite Scores",
        "",
        "| Dimension | Score | Gate | Target |",
        "|---|---:|:---:|---|",
        f"| **Metallic Risk Score** | **{s['metallic_risk_score']:.2f}** / 100 | `{g['metallic_risk']}` | Lower is better (<=25 PASS, <=50 WARN) |",
        f"| **Articulation Score** | **{s['articulation_score']:.2f}** / 100 | `{g['articulation']}` | Higher is better (>=70 PASS) |",
        f"| **Dynamics / Anti-Over-Smoothing** | **{s['dynamics_score']:.2f}** / 100 | — | Higher is better |",
        f"| **Prosody Naturalness** | **{s['prosody_score']:.2f}** / 100 | — | Higher is better |",
        f"| **Naturalness Index** | **{s['naturalness_index']:.2f}** / 100 | `{g['naturalness']}` | Higher is better (>=75 PASS) |",
        "",
        f"- **Failed Metrics**: `{g['failed_metrics']}`",
        f"- **Warned Metrics**: `{g['warned_metrics']}`",
        "",
        "## Tier-1 DSP Metrics",
        "",
        "| Category | Metric | Value |",
        "|---|---|---:|",
        f"| Metallic / Phase | `hnr_low_db` (0.08–2 kHz) | `{m['hnr_low_db']:.2f} dB` |",
        f"| Metallic / Phase | `hnr_mid_db` (2–6 kHz) | `{m['hnr_mid_db']:.2f} dB` |",
        f"| Metallic / Phase | `hnr_high_db` (6–16 kHz) | `{m['hnr_high_db']:.2f} dB` |",
        f"| Metallic / Phase | `phase_coherence_ifpc` | `{m['phase_coherence_ifpc']:.4f}` |",
        f"| Metallic / Phase | `group_delay_dispersion` | `{m['group_delay_dispersion']:.4f} rad/bin` |",
        f"| Metallic / Phase | `comb_mod_peak_db` (2–15 Hz) | `{m['comb_mod_peak_db']:.2f} dB` |",
        f"| Metallic / Phase | `hf_aliasing_ratio` | `{m['hf_aliasing_ratio']:.4f}` |",
        f"| Metallic / Phase | `checkerboard_index` | `{m['checkerboard_index']:.4f}` |",
        f"| Over-Smoothing | `mel_global_variance` | `{m['mel_global_variance']:.4f}` |",
        f"| Over-Smoothing | `ms_high_ratio_db` (10–30 vs 1–8 Hz) | `{m['ms_high_ratio_db']:.2f} dB` |",
        f"| Over-Smoothing | `spectral_tilt_db_oct` | `{m['spectral_tilt_db_oct']:.2f} dB/oct` |",
        f"| Prosody | `f0_median_hz` / `voiced_ratio` | `{p['f0_median_hz']:.1f} Hz` / `{p['voiced_ratio']:.3f}` |",
        f"| Prosody | `micro_jitter_pct` / `micro_shimmer_db` | `{p['micro_jitter_pct']:.3f}%` / `{p['micro_shimmer_db']:.3f} dB` |",
        f"| Prosody | `vibrato_rate_hz` / `vibrato_extent_cents` | `{p['vibrato_rate_hz']:.2f} Hz` / `{p['vibrato_extent_cents']:.1f} cents` |",
        f"| Prosody | `formant_bw_hz` | `{p['formant_bw_hz']:.1f} Hz` |",
        f"| Articulation | `syllabic_mod_depth` | `{ar['syllabic_mod_depth']:.4f}` |",
        f"| Articulation | `boundary_dip_db` | `{ar['boundary_dip_db']:.2f} dB` |",
        f"| Articulation | `cv_burst_ratio_db` | `{ar['cv_burst_ratio_db']:.2f} dB` |",
    ]

    if res.get("tier3_paired"):
        t3 = res["tier3_paired"]
        lines.extend(
            [
                f"| Tier-3 Paired | `mcd_db` | `{t3['mcd_db']:.2f} dB` |",
                f"| Tier-3 Paired | `mr_stft_loss` | `{t3['mr_stft_loss']:.4f}` |",
                f"| Tier-3 Paired | `log_f0_rmse_cents` | `{t3['log_f0_rmse_cents']:.2f} cents` |",
                f"| Tier-3 Paired | `periodicity_rmse` / `vuv_f1` | `{t3['periodicity_rmse']:.4f}` / `{t3['vuv_f1']:.3f}` |",
            ]
        )

    lines.append("")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="ku-seu Tier-1 DSP & Tier-3 Reference-Paired Vocal Quality Evaluator"
    )
    parser.add_argument("wav", help="Path to synthesized WAV file")
    parser.add_argument("--ref", default=None, help="Optional reference WAV for Tier-3 paired metrics")
    parser.add_argument("--json", dest="json_out", default=None, help="Optional path to write JSON report")
    parser.add_argument("--md", dest="md_out", default=None, help="Optional path to write Markdown report")
    args = parser.parse_args(argv)

    res = evaluate_wav(args.wav, ref_path=args.ref)

    if args.json_out:
        out_p = Path(args.json_out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")

    if args.md_out:
        out_p = Path(args.md_out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(format_markdown_report(res), encoding="utf-8")

    s = res["scores"]
    g = res["gates"]
    print(
        f"[{g['overall']}] {Path(args.wav).name} | "
        f"MetallicRisk={s['metallic_risk_score']:.1f} ({g['metallic_risk']}) | "
        f"Articulation={s['articulation_score']:.1f} ({g['articulation']}) | "
        f"Naturalness={s['naturalness_index']:.1f} ({g['naturalness']}) | "
        f"time={res['elapsed_sec']:.2f}s"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
