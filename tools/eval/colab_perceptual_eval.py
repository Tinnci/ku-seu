#!/usr/bin/env python3
"""ku-seu Tier-2 Neural Perceptual & Intelligibility Evaluation (Colab GPU T4).

Self-contained script designed for `colab run --gpu T4`:
  1. SingMOS / UTMOSv2 perceptual MOS prediction (1.0 - 5.0)
  2. NISQA-v2 multidimensional quality (optional, coloration & discontinuity)
  3. Whisper Singing ASR intelligibility (WER / PER proxy)
  4. WavLM-Base-Plus-SV / CAM++ Timbre Consistency (intra-phrase & vs --ref)

Outputs JSON conforming to schema_version 1.0.0 (`docs/vocal_eval_framework.md` Section 4.2).

Usage (Colab T4):
  colab run --gpu T4 -- python tools/eval/colab_perceptual_eval.py \
      .cache/test_full_e2e_singing.wav \
      --lyrics "our time is now" \
      --json /tmp/tier2_perceptual.json \
      --install-deps
"""

from __future__ import annotations

import argparse
import json
import math
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Any


def _ensure_colab_deps(install: bool) -> None:
    if not install:
        return
    pkgs = ["transformers>=4.44", "accelerate", "soundfile", "librosa", "scipy"]
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", *pkgs])


def _load_mono_16k(path: str | Path) -> tuple[Any, int]:
    """Load WAV and resample to 16 kHz float32 mono numpy array."""
    import numpy as np
    from scipy import signal as sp_signal
    from scipy.io import wavfile

    sr, data = wavfile.read(str(path))
    if data.dtype == np.int16:
        x = data.astype(np.float32) / 32768.0
    elif data.dtype == np.int32:
        x = data.astype(np.float32) / 2147483648.0
    else:
        x = data.astype(np.float32)
    if x.ndim > 1:
        x = np.mean(x, axis=1)
    target_sr = 16000
    if sr != target_sr:
        g = math.gcd(int(sr), target_sr)
        x = sp_signal.resample_poly(x, target_sr // g, int(sr) // g).astype(np.float32)
    return x, target_sr


def _edit_distance(ref: list[str], hyp: list[str]) -> int:
    n, m = len(ref), len(hyp)
    dp = list(range(m + 1))
    for i in range(1, n + 1):
        prev = dp[0]
        dp[0] = i
        for j in range(1, m + 1):
            tmp = dp[j]
            cost = 0 if ref[i - 1] == hyp[j - 1] else 1
            dp[j] = min(dp[j] + 1, dp[j - 1] + 1, prev + cost)
            prev = tmp
    return dp[m]


def _normalize_text(text: str) -> str:
    text = text.lower().strip()
    text = re.sub(r"[^a-z0-9\s']", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def evaluate_utmos_singmos(wav_16k: Any, sr: int, device: str) -> dict[str, Any]:
    """Run UTMOS / SingMOS proxy via torch.hub (SpeechMOS utmos22_strong)."""
    import torch

    try:
        predictor = torch.hub.load(
            "tarepan/SpeechMOS:v1.2.0", "utmos22_strong", trust_repo=True
        ).to(device)
        predictor.eval()
        with torch.no_grad():
            wave_t = torch.from_numpy(wav_16k).unsqueeze(0).to(device)
            score = float(predictor(wave_t, sr).squeeze().cpu().item())
        return {
            "status": "ok",
            "model": "tarepan/SpeechMOS:utmos22_strong",
            "utmosv2_score": round(score, 4),
            "singmos_score": round(score, 4),
        }
    except Exception as exc:
        return {
            "status": "unavailable",
            "model": "tarepan/SpeechMOS:utmos22_strong",
            "utmosv2_score": None,
            "singmos_score": None,
            "error": str(exc),
        }


def evaluate_whisper_intelligibility(
    wav_16k: Any,
    sr: int,
    device: str,
    model_id: str = "openai/whisper-small",
    lyrics: str | None = None,
) -> dict[str, Any]:
    """Transcribe singing via Whisper and compute WER / PER-character proxy."""
    import torch
    from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

    try:
        processor = AutoProcessor.from_pretrained(model_id)
        dtype = torch.float16 if device == "cuda" else torch.float32
        model = AutoModelForSpeechSeq2Seq.from_pretrained(model_id, torch_dtype=dtype).to(device)
        model.eval()

        inputs = processor(wav_16k, sampling_rate=sr, return_tensors="pt")
        input_features = inputs.input_features.to(device=device, dtype=dtype)

        with torch.no_grad():
            out = model.generate(
                input_features,
                return_dict_in_generate=True,
                output_scores=True,
                max_new_tokens=128,
            )
        transcript = processor.batch_decode(out.sequences, skip_special_tokens=True)[0].strip()

        res: dict[str, Any] = {
            "status": "ok",
            "model": model_id,
            "transcript": transcript,
            "whisper_wer": None,
            "whisper_per": None,
        }

        if lyrics:
            ref_norm = _normalize_text(lyrics)
            hyp_norm = _normalize_text(transcript)
            ref_words = ref_norm.split()
            hyp_words = hyp_norm.split()
            wer = _edit_distance(ref_words, hyp_words) / max(len(ref_words), 1)
            ref_chars = list(ref_norm.replace(" ", ""))
            hyp_chars = list(hyp_norm.replace(" ", ""))
            per_proxy = _edit_distance(ref_chars, hyp_chars) / max(len(ref_chars), 1)
            res["whisper_wer"] = round(float(wer * 100.0), 2)
            res["whisper_per"] = round(float(per_proxy * 100.0), 2)
        return res
    except Exception as exc:
        return {
            "status": "unavailable",
            "model": model_id,
            "whisper_wer": None,
            "whisper_per": None,
            "error": str(exc),
        }


def evaluate_wavlm_timbre_consistency(
    wav_16k: Any,
    sr: int,
    device: str,
    ref_16k: Any | None = None,
    model_id: str = "microsoft/wavlm-base-plus-sv",
) -> dict[str, Any]:
    """Compute intra-phrase timbre stability & optional reference speaker cosine similarity."""
    import numpy as np
    import torch
    from transformers import AutoFeatureExtractor, WavLMForXVector

    try:
        fe = AutoFeatureExtractor.from_pretrained(model_id)
        model = WavLMForXVector.from_pretrained(model_id).to(device)
        model.eval()

        def _embed(arr: np.ndarray) -> np.ndarray:
            inp = fe(arr, sampling_rate=sr, return_tensors="pt", padding=True)
            inp = {k: v.to(device) for k, v in inp.items()}
            with torch.no_grad():
                emb = model(**inp).embeddings.squeeze(0).cpu().numpy()
            return emb / max(float(np.linalg.norm(emb)), 1e-9)

        full_emb = _embed(wav_16k)
        win_len = int(1.5 * sr)
        hop_len = int(0.75 * sr)
        chunk_sims = []
        if len(wav_16k) >= int(2.25 * sr):
            chunk_embs = []
            for start in range(0, len(wav_16k) - win_len + 1, hop_len):
                seg = wav_16k[start : start + win_len]
                if float(np.sqrt(np.mean(seg * seg))) > 0.01:
                    chunk_embs.append(_embed(seg))
            for i in range(1, len(chunk_embs)):
                chunk_sims.append(float(np.dot(chunk_embs[i], chunk_embs[i - 1])))

        timbre_sim_intra = float(np.mean(chunk_sims)) if chunk_sims else 1.0
        timbre_sim_ref = None
        if ref_16k is not None:
            timbre_sim_ref = round(float(np.dot(full_emb, _embed(ref_16k))), 4)

        return {
            "status": "ok",
            "model": model_id,
            "timbre_sim_intra": round(timbre_sim_intra, 4),
            "timbre_sim_ref": timbre_sim_ref,
        }
    except Exception as exc:
        return {
            "status": "unavailable",
            "model": model_id,
            "timbre_sim_intra": None,
            "timbre_sim_ref": None,
            "error": str(exc),
        }


def run_tier2_eval(
    wav_path: str | Path,
    ref_path: str | Path | None = None,
    lyrics: str | None = None,
    whisper_model: str = "openai/whisper-small",
    sv_model: str = "microsoft/wavlm-base-plus-sv",
    dry_run: bool = False,
) -> dict[str, Any]:
    """Run Tier-2 neural perceptual evaluation and return schema_version 1.0.0 JSON."""
    t0 = time.perf_counter()
    wav_16k, sr = _load_mono_16k(wav_path)
    ref_16k = _load_mono_16k(ref_path)[0] if ref_path else None

    if dry_run:
        tier2 = {
            "device": "dry_run",
            "singmos_score": None,
            "utmosv2_score": None,
            "nisqa_mos": None,
            "nisqa_coloration": None,
            "nisqa_discontinuity": None,
            "whisper_wer": None,
            "whisper_per": None,
            "timbre_sim_ref": None,
            "timbre_sim_intra": None,
        }
    else:
        import torch

        device = "cuda" if torch.cuda.is_available() else "cpu"
        utmos = evaluate_utmos_singmos(wav_16k, sr, device)
        whisper = evaluate_whisper_intelligibility(
            wav_16k, sr, device, model_id=whisper_model, lyrics=lyrics
        )
        wavlm = evaluate_wavlm_timbre_consistency(
            wav_16k, sr, device, ref_16k=ref_16k, model_id=sv_model
        )
        tier2 = {
            "device": device,
            "singmos_score": utmos.get("singmos_score"),
            "utmosv2_score": utmos.get("utmosv2_score"),
            "nisqa_mos": None,
            "nisqa_coloration": None,
            "nisqa_discontinuity": None,
            "whisper_wer": whisper.get("whisper_wer"),
            "whisper_per": whisper.get("whisper_per"),
            "whisper_transcript": whisper.get("transcript"),
            "timbre_sim_ref": wavlm.get("timbre_sim_ref"),
            "timbre_sim_intra": wavlm.get("timbre_sim_intra"),
            "details": {"utmos": utmos, "whisper": whisper, "wavlm": wavlm},
        }

    return {
        "schema_version": "1.0.0",
        "audio": {
            "path": str(wav_path),
            "ref_path": str(ref_path) if ref_path else None,
            "sample_rate": sr,
            "duration_sec": round(len(wav_16k) / sr, 4),
        },
        "tier2_neural": tier2,
        "elapsed_sec": round(time.perf_counter() - t0, 3),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="ku-seu Tier-2 Neural Perceptual Eval (Colab GPU T4)")
    parser.add_argument("wav", help="Path to synthesized WAV file")
    parser.add_argument("--ref", default=None, help="Optional reference WAV for speaker similarity")
    parser.add_argument("--lyrics", default=None, help="Optional reference lyrics for Whisper WER/PER")
    parser.add_argument("--whisper-model", default="openai/whisper-small", help="HF Whisper model ID")
    parser.add_argument("--sv-model", default="microsoft/wavlm-base-plus-sv", help="HF Speaker Verification model ID")
    parser.add_argument("--json", dest="json_out", default=None, help="Path to save JSON output")
    parser.add_argument("--install-deps", action="store_true", help="Install Colab pip dependencies before running")
    parser.add_argument("--dry-run", action="store_true", help="Validate audio I/O & JSON schema without GPU models")
    args = parser.parse_args(argv)

    _ensure_colab_deps(args.install_deps)
    res = run_tier2_eval(
        args.wav,
        ref_path=args.ref,
        lyrics=args.lyrics,
        whisper_model=args.whisper_model,
        sv_model=args.sv_model,
        dry_run=args.dry_run,
    )

    if args.json_out:
        out_p = Path(args.json_out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")

    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
