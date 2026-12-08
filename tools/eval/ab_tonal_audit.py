#!/usr/bin/env python3
"""Controlled Tonal A/B Lab for ku-seu (Chiaki DiffSinger + ANE FP16 vs ORT FP32).

Runs controlled, isolated A/B experiments on the exact 12-note phrase from
OurTime_OpenUtau.ustx ("Something is stirring shifting ground it's just begun")
matching tools/kuseu_tests/main.cpp, without mutating src/ or live Ableton state:

  1. Neural predictor audit (dsdur / dspitch / dsvariance value distributions vs dsconfig.yaml)
  2. Controlled ANE FP16 (T=64, T=32) vs ORT FP32 Vocoder A/B on identical clean Mel+F0
     (plus legacy .cache/our_time_mel.bin for reference)
  3. Controlled Acoustic A/B:
     - depth=1.0 vs Chiaki max_depth=0.3
     - C++ ane_acoustic.cpp t_start bug (x_init at t=0.4 integrated over t=0.0->1.0) vs fixed t_start=max(1-depth, 0.4)
     - Chiaki built-in cw_* post-diffusion Mel formant sharpener + silence gate (OFF vs ON)
     - dsvariance ON vs OFF (breath=0.0 fallback vs neutral breath=-58.0 dB)
     - ODE solver & step sweep: Euler (10/20/50) vs Midpoint RK2 (10/20)

Usage:
  uv run --with onnxruntime --with onnx --with pyyaml python tools/eval/ab_tonal_audit.py --out /tmp/ab_tonal_results.json
"""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import onnx
import onnxruntime as ort
import yaml
from onnx import helper, numpy_helper
from scipy.io import wavfile

ROOT = Path("/Users/drie/dev/ku-seu")
CHIAKI_DIR = Path("/Users/drie/Library/OpenUtau/Singers/Chiaki")
USTX_PATH = Path("/Users/drie/Composer/resources/OurTime_OpenUtau.ustx")
TMP_DIR = Path("/tmp/kuseu_ab_lab")

SR = 44100
HOP = 512
FRAMES_PER_SEC = SR / HOP
UNVOICED_CORES = {
    "p", "t", "k", "f", "s", "sh", "th", "ch", "hh", "h",
    "ts", "q", "x", "c", "cl", "ph", "kh", "tsh",
}
VOWEL_CORES = {
    "aa", "ae", "ah", "ao", "aw", "ax", "ay", "eh", "er", "ey",
    "ih", "iy", "ow", "oy", "uh", "uw", "a", "i", "u", "e", "o",
}


def load_json(p: Path) -> Any:
    return json.loads(p.read_text(encoding="utf-8"))


def load_dict(path: Path) -> dict[str, list[str]]:
    d: dict[str, list[str]] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split("\t")
        if len(parts) < 2:
            parts = line.split(None, 1)
        if len(parts) >= 2:
            word = parts[0].strip().lower()
            phs = parts[1].strip().split()
            if word and phs and word not in d:
                d[word] = phs
    return d


def is_vowel(sym: str) -> bool:
    core = sym.split("/", 1)[-1]
    return core in VOWEL_CORES


def is_unvoiced(sym: str) -> bool:
    core = sym.split("/", 1)[-1]
    return core in UNVOICED_CORES


def load_phrase_12_notes() -> tuple[list[dict[str, Any]], float]:
    """Load first 12 notes of OurTime_OpenUtau.ustx with exact C++ phonemizer tokens."""
    ustx = yaml.safe_load(USTX_PATH.read_text(encoding="utf-8"))
    bpm = float(ustx.get("bpm", 135.0))
    if "tempos" in ustx and ustx["tempos"]:
        bpm = float(ustx["tempos"][0].get("bpm", bpm))
    notes = ustx["voice_parts"][0]["notes"][:12]

    # Exact phoneme slots, ratios, and note-level tension/breathiness from ku-seu C++ engine
    # (note 0 includes kuseu_tests overrides: phonemes="s ah m", timing=[0.2,0.6,0.2], preset="belting")
    exact_specs = [
        (["en/s", "en/ah", "en/m"], [0.2, 0.6, 0.2], True, 0.45, -0.15),
        (["en/th", "en/ih", "en/ng"], [0.14, 0.72, 0.14], False, 0.0, 0.0),
        (["en/ih", "en/z"], [0.72, 0.28], False, 0.0, 0.0),
        (["en/s", "en/t", "en/er"], [0.14, 0.14, 0.72], False, 0.0, 0.0),
        (["en/r", "en/ih", "en/ng"], [0.14, 0.72, 0.14], False, 0.0, 0.0),
        (["en/sh", "en/ih", "en/f", "en/t"], [0.0933, 0.72, 0.0933, 0.0933], False, 0.0, 0.0),
        (["en/ih", "en/ng"], [0.72, 0.28], False, 0.0, 0.0),
        (["en/g", "en/r", "en/aw", "en/n", "en/d"], [0.07, 0.07, 0.72, 0.07, 0.07], False, 0.1, 0.15),
        (["en/ih", "en/t", "en/s"], [0.72, 0.14, 0.14], False, 0.0, 0.0),
        (["en/jh", "en/ah", "en/s", "en/t"], [0.0933, 0.72, 0.0933, 0.0933], False, 0.0, 0.0),
        (["en/b", "en/iy"], [0.28, 0.72], False, 0.0, 0.0),
        (["en/g", "en/ah", "en/n"], [0.14, 0.72, 0.14], False, 0.1, 0.15),
    ]

    parsed = []
    for idx, n in enumerate(notes):
        lyric = str(n.get("lyric", "ah")).strip()
        phs, ratios, has_override, tension, breathiness = exact_specs[idx]
        parsed.append({
            "pos": int(n["position"]),
            "dur": int(n["duration"]),
            "midi": int(n["tone"]),
            "lyric": lyric,
            "phs": phs,
            "ratios": ratios,
            "has_override": has_override,
            "tension": tension,
            "breathiness": breathiness,
            "vibrato_depth": 0.25,
            "vibrato_rate_hz": 5.5,
        })
    return parsed, bpm


def build_phrase_tensors(notes: list[dict[str, Any]], bpm: float) -> dict[str, Any]:
    """Replicate full_engine.cpp scheduling + dsdur + dspitch + dsvariance in Python ORT."""
    ph_map = load_json(CHIAKI_DIR / "files/phonemes.json")
    lang_map = load_json(CHIAKI_DIR / "files/languages.json")

    def ph_id(sym: str) -> int:
        return int(ph_map.get(sym, ph_map.get("SP", 0)))

    def lang_id(sym: str) -> int:
        if "/" in sym:
            return int(lang_map.get(sym.split("/", 1)[0], 0))
        return 0

    def ticks_to_sec(ticks: float) -> float:
        return (ticks / 480.0) * (60.0 / bpm)

    lead_pad = 8
    start_tick = notes[0]["pos"]
    start_sec = ticks_to_sec(start_tick)
    first_midi = float(notes[0]["midi"])

    words: list[dict[str, Any]] = [{
        "is_silence": True, "note_idx": -1, "total_frames": lead_pad,
        "target_midi": first_midi, "slots": ["SP"], "slot_frames": [lead_pad],
    }]
    cur_frame = lead_pad
    for ni, n in enumerate(notes):
        ns = ticks_to_sec(n["pos"])
        ne = ticks_to_sec(n["pos"] + n["dur"])
        ts = lead_pad + int(round((ns - start_sec) * FRAMES_PER_SEC))
        te = lead_pad + int(round((ne - start_sec) * FRAMES_PER_SEC))
        if ts > cur_frame:
            gap = ts - cur_frame
            words.append({
                "is_silence": True, "note_idx": -1, "total_frames": gap,
                "target_midi": float(n["midi"]), "slots": ["SP"], "slot_frames": [gap],
            })
            cur_frame += gap
        nf = max(4, te - cur_frame)
        cur_frame += nf
        slots = list(n["phs"])
        ratios = list(n["ratios"])
        rsum = sum(max(0.01, r) for r in ratios)
        sframes = [max(1, int(round(nf * (max(0.01, r) / rsum)))) for r in ratios]
        diff = nf - sum(sframes)
        pv = next((i for i, s in enumerate(slots) if is_vowel(s)), len(slots) - 1)
        sframes[pv] = max(1, sframes[pv] + diff)
        words.append({
            "is_silence": False, "note_idx": ni, "total_frames": nf,
            "target_midi": float(n["midi"]), "slots": slots, "slot_frames": sframes,
        })
    words.append({
        "is_silence": True, "note_idx": -1, "total_frames": 10,
        "target_midi": float(notes[-1]["midi"]), "slots": ["SP"], "slot_frames": [10],
    })

    def load_emb(p: Path) -> np.ndarray:
        return np.fromfile(p, dtype=np.float32)

    spk_main = load_emb(CHIAKI_DIR / "embeds/chiaki.emb")
    spk_dur = load_emb(CHIAKI_DIR / "dsdur/embeds/chiaki.emb")
    spk_pitch = load_emb(CHIAKI_DIR / "dspitch/embeds/chiaki.emb")
    spk_var = load_emb(CHIAKI_DIR / "dsvariance/embeds/chiaki.emb")

    # Stage 1: dsdur
    d_toks, d_langs, d_midi, w_div, w_dur = [], [], [], [], []
    for w in words:
        w_div.append(len(w["slots"]))
        w_dur.append(w["total_frames"])
        for s in w["slots"]:
            d_toks.append(ph_id(s))
            d_langs.append(lang_id(s))
            is_rest = w["is_silence"] or s in ("SP", "AP")
            d_midi.append(0 if is_rest else int(np.clip(round(w["target_midi"]), 1, 127)))

    dur_ling = ort.InferenceSession(str(CHIAKI_DIR / "files/linguistic-dur.onnx"), providers=["CPUExecutionProvider"])
    dur_sess = ort.InferenceSession(str(CHIAKI_DIR / "files/dur.onnx"), providers=["CPUExecutionProvider"])
    enc_d, xmask_d = dur_ling.run(None, {
        "tokens": np.array([d_toks], dtype=np.int64),
        "languages": np.array([d_langs], dtype=np.int64),
        "word_div": np.array([w_div], dtype=np.int64),
        "word_dur": np.array([w_dur], dtype=np.int64),
    })
    dur_pred = dur_sess.run(None, {
        "encoder_out": enc_d,
        "x_masks": xmask_d,
        "ph_midi": np.array([d_midi], dtype=np.int64),
        "spk_embed": np.tile(spk_dur, (1, len(d_toks), 1)).astype(np.float32),
    })[0][0]

    tok_off = 0
    for w in words:
        k = len(w["slots"])
        if not w["is_silence"] and w["note_idx"] >= 0 and not notes[w["note_idx"]]["has_override"] and k > 1:
            wts = [max(0.5, float(dur_pred[tok_off + i])) for i in range(k)]
            wsum = sum(wts)
            nf = [max(1, int(round(w["total_frames"] * (wt / wsum)))) for wt in wts]
            pv = next((i for i, s in enumerate(w["slots"]) if is_vowel(s)), k - 1)
            while sum(nf) < w["total_frames"]:
                nf[pv] += 1
            while sum(nf) > w["total_frames"]:
                best = pv if nf[pv] > 1 else int(np.argmax(nf))
                if nf[best] <= 1:
                    break
                nf[best] -= 1
            if sum(nf) == w["total_frames"]:
                w["slot_frames"] = nf
        tok_off += k

    # Flatten to frame-level
    tokens, langs, durs = [], [], []
    note_midi_vec, note_dur_vec = [], []
    f0_frames, f0_voc, base_midi, active_midi, vib_off = [], [], [], [], []
    unvoiced, allow_pp = [], []
    user_t, user_b, gender, vel = [], [], [], []

    prev_midi = first_midi
    for w in words:
        note_midi_vec.append(w["target_midi"])
        note_dur_vec.append(w["total_frames"])
        if w["is_silence"]:
            tokens.append(ph_id("SP"))
            langs.append(0)
            durs.append(w["total_frames"])
            hz = 440.0 * (2.0 ** ((w["target_midi"] - 69.0) / 12.0))
            for _ in range(w["total_frames"]):
                f0_frames.append(hz)
                f0_voc.append(0.0)
                base_midi.append(w["target_midi"])
                active_midi.append(w["target_midi"])
                vib_off.append(0.0)
                unvoiced.append(1)
                allow_pp.append(0)
                user_t.append(0.0)
                user_b.append(0.0)
                gender.append(0.0)
                vel.append(1.0)
            continue

        note = notes[w["note_idx"]]
        tm = w["target_midi"]
        seen_v = False
        for i, s in enumerate(w["slots"]):
            pf = w["slot_frames"][i]
            tokens.append(ph_id(s))
            langs.append(lang_id(s))
            durs.append(pf)
            is_sp = s in ("SP", "AP")
            uv = 1 if (is_sp or is_unvoiced(s)) else 0
            vow = is_vowel(s)
            first_v = vow and not seen_v
            if vow:
                seen_v = True
            for f in range(pf):
                frac = f / max(1, pf)
                tsec = f / FRAMES_PER_SEC
                gw = (f + 1) / 2.0 if (first_v and f < 2) else 1.0
                sm = prev_midi + gw * (tm - prev_midi)
                ve = max(0.0, (frac - 0.25) / 0.75) if (vow and pf >= 14) else 0.0
                mp = (0.045 * math.sin(2 * math.pi * 1.7 * tsec + len(tokens) * 0.7)
                      + 0.025 * math.sin(2 * math.pi * 11.3 * tsec + f * 0.31)) if vow else 0.0
                ev = ve * note["vibrato_depth"] * math.sin(2 * math.pi * note["vibrato_rate_hz"] * tsec)
                mf = sm + mp + ev
                hz = 440.0 * (2.0 ** ((mf - 69.0) / 12.0))
                f0_frames.append(hz)
                f0_voc.append(0.0 if uv else hz)
                base_midi.append(tm)
                active_midi.append(mf)
                vib_off.append(ev)
                unvoiced.append(uv)
                allow_pp.append(0 if is_sp else 1)
                user_t.append(note["tension"])
                user_b.append(note["breathiness"])
                gender.append(0.0)
                vel.append(1.0)
        prev_midi = tm

    T = len(f0_frames)
    tokens_a = np.array([tokens], dtype=np.int64)
    langs_a = np.array([langs], dtype=np.int64)
    durs_a = np.array([durs], dtype=np.int64)

    # Stage 2: dspitch
    p_ling = ort.InferenceSession(str(CHIAKI_DIR / "files/linguistic-pitch.onnx"), providers=["CPUExecutionProvider"])
    p_sess = ort.InferenceSession(str(CHIAKI_DIR / "files/pitch.onnx"), providers=["CPUExecutionProvider"])
    enc_p, _ = p_ling.run(None, {"tokens": tokens_a, "languages": langs_a, "ph_dur": durs_a})
    expr_a = np.array([[0.85 if a else 0.0 for a in allow_pp]], dtype=np.float32)
    ret_p = np.array([[bool(a) for a in allow_pp]], dtype=bool)
    p_pred = p_sess.run(None, {
        "encoder_out": enc_p,
        "ph_dur": durs_a,
        "note_midi": np.array([note_midi_vec], dtype=np.float32),
        "note_dur": np.array([note_dur_vec], dtype=np.int64),
        "pitch": np.array([base_midi], dtype=np.float32),
        "expr": expr_a,
        "retake": ret_p,
        "spk_embed": np.tile(spk_pitch, (1, T, 1)).astype(np.float32),
        "steps": np.array(10, dtype=np.int64),
    })[0][0]

    pitch_deltas = []
    for f in range(T):
        if allow_pp[f]:
            delta = float(np.clip(p_pred[f] - base_midi[f], -6.0, 6.0))
            pitch_deltas.append(delta)
            mf = float(np.clip(base_midi[f] + delta + vib_off[f], 24.0, 108.0))
            active_midi[f] = mf
            hz = 440.0 * (2.0 ** ((mf - 69.0) / 12.0))
            f0_frames[f] = hz
            f0_voc[f] = 0.0 if unvoiced[f] else hz

    # Stage 3: dsvariance
    v_ling = ort.InferenceSession(str(CHIAKI_DIR / "files/linguistic-variance.onnx"), providers=["CPUExecutionProvider"])
    v_sess = ort.InferenceSession(str(CHIAKI_DIR / "files/variance.onnx"), providers=["CPUExecutionProvider"])
    enc_v, _ = v_ling.run(None, {"tokens": tokens_a, "languages": langs_a, "ph_dur": durs_a})
    b_pred, t_pred = v_sess.run(None, {
        "encoder_out": enc_v,
        "ph_dur": durs_a,
        "pitch": np.array([active_midi], dtype=np.float32),
        "breathiness": np.full((1, T), -58.0, dtype=np.float32),
        "tension": np.zeros((1, T), dtype=np.float32),
        "retake": np.ones((1, T, 2), dtype=bool),
        "spk_embed": np.tile(spk_var, (1, T, 1)).astype(np.float32),
        "steps": np.array(10, dtype=np.int64),
    })
    b_pred = b_pred[0]
    t_pred = t_pred[0]

    breath_final = np.clip(b_pred + np.array(user_b, dtype=np.float32) * 18.0, -96.0, -20.0)
    tension_final = np.clip(t_pred + np.array(user_t, dtype=np.float32) * 5.0, -10.0, 10.0)

    def stats(arr: np.ndarray) -> dict[str, float]:
        return {
            "min": round(float(np.min(arr)), 3),
            "p10": round(float(np.percentile(arr, 10)), 3),
            "median": round(float(np.median(arr)), 3),
            "mean": round(float(np.mean(arr)), 3),
            "p90": round(float(np.percentile(arr, 90)), 3),
            "max": round(float(np.max(arr)), 3),
        }

    return {
        "T": T,
        "tokens": tokens_a,
        "languages": langs_a,
        "durations": durs_a,
        "f0": np.array([f0_frames], dtype=np.float32),
        "f0_voc": np.array(f0_voc, dtype=np.float32),
        "breath_var": breath_final[None, :].astype(np.float32),
        "tension_var": tension_final[None, :].astype(np.float32),
        "breath_zero": np.array([user_b], dtype=np.float32),
        "tension_zero": np.array([user_t], dtype=np.float32),
        "breath_mid": np.full((1, T), -58.0, dtype=np.float32),
        "gender": np.array([gender], dtype=np.float32),
        "velocity": np.array([vel], dtype=np.float32),
        "spk_embed": np.tile(spk_main, (1, T, 1)).astype(np.float32),
        "predictor_audit": {
            "num_frames": T,
            "num_tokens": len(tokens),
            "dur_pred": stats(dur_pred),
            "pitch_delta_semitones": stats(np.array(pitch_deltas, dtype=np.float32)),
            "breathiness_pred_db": stats(b_pred),
            "tension_pred": stats(t_pred),
            "breathiness_final_db": stats(breath_final),
            "tension_final": stats(tension_final),
        },
    }


def build_acoustic_with_raw_output(out_onnx: Path) -> Path:
    """Clone acoustic.onnx adding cw_mel_raw as a second output so we isolate cw_* post-processing."""
    m = onnx.load(str(CHIAKI_DIR / "files/acoustic.onnx"))
    vi = helper.make_tensor_value_info("cw_mel_raw", onnx.TensorProto.FLOAT, [1, None, 128])
    m.graph.output.append(vi)
    onnx.save(m, str(out_onnx))
    return out_onnx


def build_single_step_denoiser(out_onnx: Path) -> tuple[Path, dict[str, str]]:
    """Extract the exact single-step LynxNet2 velocity_fn(x, cond, t_norm) from acoustic.onnx."""
    m = onnx.load(str(CHIAKI_DIR / "files/acoustic.onnx"))
    inits = {i.name: numpy_helper.to_array(i) for i in m.graph.initializer}
    def collect_consts(g):
        for i in g.initializer:
            inits[i.name] = numpy_helper.to_array(i)
        for n in g.node:
            if n.op_type == "Constant":
                for a in n.attribute:
                    if a.name == "value":
                        inits[n.output[0]] = numpy_helper.to_array(a.t)
            for a in n.attribute:
                if a.type == onnx.AttributeProto.GRAPH and a.g is not None:
                    collect_consts(a.g)
    collect_consts(m.graph)
    body = None
    for n in m.graph.node:
        if n.name == "/diffusion/If_2":
            for a in n.attribute:
                if a.name == "then_branch":
                    for bn in a.g.node:
                        if bn.op_type == "Loop":
                            body = [la.g for la in bn.attribute if la.name == "body"][0]
    assert body is not None

    t_input_name = "/diffusion/Gather_2_output_0"
    stop_out = "/diffusion/velocity_fn/Transpose_2_output_0"
    ordered_nodes = []
    for n in body.node:
        if n.name == "/diffusion/Gather_2":
            continue
        ordered_nodes.append(n)
        if stop_out in n.output:
            break

    produced = {o for n in ordered_nodes for o in n.output}
    graph_inputs = {"x.57", "/diffusion/backbone/cache.0", t_input_name}
    needed_inits = []
    seen_inits = set()
    for n in ordered_nodes:
        for inp in n.input:
            if inp and inp not in produced and inp not in graph_inputs and inp not in seen_inits:
                if inp in inits:
                    seen_inits.add(inp)
                    needed_inits.append(numpy_helper.from_array(inits[inp], name=inp))

    g = helper.make_graph(
        ordered_nodes,
        "lynxnet2_step",
        inputs=[
            helper.make_tensor_value_info("x.57", onnx.TensorProto.FLOAT, [1, 1, 128, None]),
            helper.make_tensor_value_info("/diffusion/backbone/cache.0", onnx.TensorProto.FLOAT, [1, 768, None]),
            helper.make_tensor_value_info(t_input_name, onnx.TensorProto.FLOAT, [1]),
        ],
        outputs=[
            helper.make_tensor_value_info(stop_out, onnx.TensorProto.FLOAT, [1, 128, None]),
        ],
        initializer=needed_inits,
    )
    model = helper.make_model(g, opset_imports=m.opset_import)
    onnx.save(model, str(out_onnx))
    return out_onnx, {"t_input_name": t_input_name}


def run_eval(wav_path: Path, ref_path: Path | None = None) -> dict[str, Any]:
    out_json = TMP_DIR / f"eval_{wav_path.stem}.json"
    cmd = ["uv", "run", "--frozen", "python", str(ROOT / "tools/eval/eval_vocal.py"), str(wav_path), "--json", str(out_json)]
    if ref_path is not None:
        cmd += ["--ref", str(ref_path)]
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL)
    return json.loads(out_json.read_text(encoding="utf-8"))


def summarize_eval(d: dict[str, Any]) -> dict[str, Any]:
    mt = d["tier1_dsp"]["metallic"]
    pr = d["tier1_dsp"]["prosody"]
    ar = d["tier1_dsp"]["articulation"]
    s = d["scores"]
    g = d["gates"]
    t3 = d.get("tier3_paired") or {}
    out = {
        "overall": g["overall"],
        "metallic_risk": round(s["metallic_risk_score"], 2),
        "metallic_gate": g["metallic_risk"],
        "articulation": round(s["articulation_score"], 1),
        "naturalness": round(s["naturalness_index"], 1),
        "hnr_low_db": round(mt["hnr_low_db"], 2),
        "hnr_mid_db": round(mt["hnr_mid_db"], 2),
        "hnr_high_db": round(mt["hnr_high_db"], 2),
        "formant_bw_hz": round(pr["formant_bw_hz"], 1),
        "spectral_tilt": round(mt["spectral_tilt_db_oct"], 2),
        "comb_mod_peak_db": round(mt["comb_mod_peak_db"], 2),
        "hf_aliasing": round(mt["hf_aliasing_ratio"], 4),
        "ifpc": round(mt["phase_coherence_ifpc"], 3),
        "gd_disp": round(mt["group_delay_dispersion"], 3),
        "mel_gv": round(mt["mel_global_variance"], 3),
        "failed": g["failed_metrics"],
        "warned": g["warned_metrics"],
    }
    if t3 and t3.get("mcd_db") is not None:
        out["tier3"] = {
            "mcd_db": round(t3["mcd_db"], 3),
            "mr_stft": round(t3["mr_stft_loss"], 4),
            "log_f0_cents": round(t3["log_f0_rmse_cents"], 2),
            "periodicity_rmse": round(t3["periodicity_rmse"], 4),
            "vuv_f1": round(t3["vuv_f1"], 4),
        }
    return out


def render_ort_vocoder(voc_sess: ort.InferenceSession, mel: np.ndarray, f0: np.ndarray, wav_path: Path) -> Path:
    wav = voc_sess.run(["waveform"], {"mel": mel[None, :, :].astype(np.float32), "f0": f0[None, :].astype(np.float32)})[0][0]
    wav = np.clip(wav, -1.0, 1.0)
    wavfile.write(str(wav_path), SR, (wav * 32767.0).astype(np.int16))
    return wav_path


def render_ane_vocoder(voc_dir: Path, mel: np.ndarray, f0: np.ndarray, wav_path: Path) -> Path:
    mel_bin = TMP_DIR / f"{wav_path.stem}_mel.bin"
    f0_bin = TMP_DIR / f"{wav_path.stem}_f0.bin"
    mel.astype(np.float32).tofile(mel_bin)
    f0.astype(np.float32).tofile(f0_bin)
    subprocess.run(
        [str(ROOT / "build/kuseu_synth"), str(voc_dir), str(mel_bin), str(f0_bin), str(wav_path)],
        check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    return wav_path


def run_ode(step_sess: ort.InferenceSession, t_in_name: str, x_init: np.ndarray, cond: np.ndarray,
            t_start: float, t_end: float, steps: int, solver: str) -> np.ndarray:
    """Integrate Rectified Flow ODE on LynxNet2 denoiser and denormalize mel = x * 6 - 6."""
    x = x_init.copy().astype(np.float32)  # [1, 1, 128, T]
    dt = (t_end - t_start) / float(steps)
    for s in range(steps):
        t_cur = t_start + s * dt
        v1 = step_sess.run(None, {
            "x.57": x,
            "/diffusion/backbone/cache.0": cond,
            t_in_name: np.array([t_cur], dtype=np.float32),
        })[0][:, None, :, :]
        if solver == "midpoint":
            x_mid = x + 0.5 * dt * v1
            t_mid = t_cur + 0.5 * dt
            v2 = step_sess.run(None, {
                "x.57": x_mid,
                "/diffusion/backbone/cache.0": cond,
                t_in_name: np.array([t_mid], dtype=np.float32),
            })[0][:, None, :, :]
            x = x + dt * v2
        else:
            x = x + dt * v1
    # [1, 1, 128, T] -> [T, 128] denormalized
    mel = (x[0, 0].T * 6.0) - 6.0
    return mel.astype(np.float32)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=Path("/tmp/ab_tonal_results.json"))
    args = parser.parse_args()
    TMP_DIR.mkdir(parents=True, exist_ok=True)

    print("[1/4] Building 12-note phrase & auditing dsdur/dspitch/dsvariance...")
    notes, bpm = load_phrase_12_notes()
    data = build_phrase_tensors(notes, bpm)
    print("  Predictor audit:", json.dumps(data["predictor_audit"], indent=2))

    voc_ort = ort.InferenceSession(str(CHIAKI_DIR / "dsvocoder/chiaki_vocoder_2026.11.1.onnx"), providers=["CPUExecutionProvider"])
    ac_raw_path = build_acoustic_with_raw_output(TMP_DIR / "acoustic_with_raw.onnx")
    ac_sess = ort.InferenceSession(str(ac_raw_path), providers=["CPUExecutionProvider"])
    fe_sess = ort.InferenceSession(str(ROOT / ".cache/chiaki_acoustic_t256/frontend.onnx"), providers=["CPUExecutionProvider"])
    step_path, step_meta = build_single_step_denoiser(TMP_DIR / "lynxnet2_step.onnx")
    step_sess = ort.InferenceSession(str(step_path), providers=["CPUExecutionProvider"])
    t_in_name = step_meta["t_input_name"]

    results: dict[str, Any] = {
        "predictor_audit": data["predictor_audit"],
        "baseline_cpp_e2e": summarize_eval(run_eval(ROOT / ".cache/test_full_e2e_singing.wav")),
        "vocoder_ab_clean": {},
        "vocoder_ab_legacy": {},
        "acoustic_ab": {},
        "ode_solver_ab": {},
    }

    def run_ac(depth: float, steps: int, breath: np.ndarray, tension: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        mel_final, mel_raw = ac_sess.run(["mel", "cw_mel_raw"], {
            "tokens": data["tokens"],
            "languages": data["languages"],
            "durations": data["durations"],
            "f0": data["f0"],
            "tension": tension,
            "breathiness": breath,
            "gender": data["gender"],
            "velocity": data["velocity"],
            "spk_embed": data["spk_embed"],
            "depth": np.array(depth, dtype=np.float32),
            "steps": np.array(steps, dtype=np.int64),
        })
        return mel_final[0], mel_raw[0]

    print("[2/4] Running Controlled Acoustic A/B (depth, dsvariance, cw_* post-proc)...")
    mel_d03_var, raw_d03_var = run_ac(0.3, 20, data["breath_var"], data["tension_var"])
    mel_d10_var, raw_d10_var = run_ac(1.0, 20, data["breath_var"], data["tension_var"])
    mel_d03_b0, _ = run_ac(0.3, 20, data["breath_zero"], data["tension_zero"])
    mel_d03_b58, _ = run_ac(0.3, 20, data["breath_mid"], data["tension_zero"])

    f0_voc = data["f0_voc"]
    ac_cases = [
        ("ort_ac_d03_var_with_cw", mel_d03_var),
        ("ort_ac_d03_var_raw_nocw", raw_d03_var),
        ("ort_ac_d10_var_with_cw", mel_d10_var),
        ("ort_ac_d10_var_raw_nocw", raw_d10_var),
        ("ort_ac_d03_novar_breath0", mel_d03_b0),
        ("ort_ac_d03_novar_breath_m58", mel_d03_b58),
    ]
    ref_clean_ort = render_ort_vocoder(voc_ort, mel_d03_var, f0_voc, TMP_DIR / "ab_clean_d03_ort_voc.wav")
    for name, mel in ac_cases:
        w_ort = render_ort_vocoder(voc_ort, mel, f0_voc, TMP_DIR / f"ab_{name}_ort.wav")
        w_ane = render_ane_vocoder(ROOT / ".cache/chiaki_vocoder_t64", mel, f0_voc, TMP_DIR / f"ab_{name}_ane64.wav")
        results["acoustic_ab"][f"{name}__ort_voc"] = summarize_eval(run_eval(w_ort, ref_clean_ort if name != "ort_ac_d03_var_with_cw" else None))
        results["acoustic_ab"][f"{name}__ane64_voc"] = summarize_eval(run_eval(w_ane, w_ort))

    print("[3/4] Running Controlled ANE FP16 (T64, T32) vs ORT FP32 Vocoder A/B...")
    w_ane64 = render_ane_vocoder(ROOT / ".cache/chiaki_vocoder_t64", mel_d03_var, f0_voc, TMP_DIR / "ab_clean_d03_ane64.wav")
    w_ane32 = render_ane_vocoder(ROOT / ".cache/chiaki_vocoder_t32", mel_d03_var, f0_voc, TMP_DIR / "ab_clean_d03_ane32.wav")
    results["vocoder_ab_clean"] = {
        "ort_fp32": summarize_eval(run_eval(ref_clean_ort)),
        "ane_fp16_t64_vs_ort": summarize_eval(run_eval(w_ane64, ref_clean_ort)),
        "ane_fp16_t32_vs_ort": summarize_eval(run_eval(w_ane32, ref_clean_ort)),
    }

    # Legacy our_time_mel.bin vocoder A/B
    leg_mel = np.fromfile(ROOT / ".cache/our_time_mel.bin", dtype=np.float32)
    leg_f0 = np.fromfile(ROOT / ".cache/our_time_f0.bin", dtype=np.float32)
    leg_mel = leg_mel.reshape(len(leg_f0), 128)
    leg_ort = render_ort_vocoder(voc_ort, leg_mel, leg_f0, TMP_DIR / "ab_leg_ort.wav")
    leg_ane64 = render_ane_vocoder(ROOT / ".cache/chiaki_vocoder_t64", leg_mel, leg_f0, TMP_DIR / "ab_leg_ane64.wav")
    leg_ane32 = render_ane_vocoder(ROOT / ".cache/chiaki_vocoder_t32", leg_mel, leg_f0, TMP_DIR / "ab_leg_ane32.wav")
    results["vocoder_ab_legacy"] = {
        "ort_fp32": summarize_eval(run_eval(leg_ort)),
        "ane_fp16_t64_vs_ort": summarize_eval(run_eval(leg_ane64, leg_ort)),
        "ane_fp16_t32_vs_ort": summarize_eval(run_eval(leg_ane32, leg_ort)),
    }

    print("[4/4] Running ODE Solver & t_start Bug A/B (Euler vs Midpoint RK2, steps 10/20/50)...")
    def run_fe(depth: float) -> tuple[np.ndarray, np.ndarray]:
        cond, xinit = fe_sess.run(["/diffusion/backbone/cache.0", "/diffusion/If_1_output_0"], {
            "tokens": data["tokens"],
            "languages": data["languages"],
            "durations": data["durations"],
            "f0": data["f0"],
            "tension": data["tension_var"],
            "breathiness": data["breath_var"],
            "gender": data["gender"],
            "velocity": data["velocity"],
            "spk_embed": data["spk_embed"],
            "depth": np.array(depth, dtype=np.float32),
        })
        return cond, xinit

    cond_d10, xinit_d10 = run_fe(1.0)  # frontend clamps t_start = max(1 - 1.0, 0.4) = 0.4!
    cond_d03, xinit_d03 = run_fe(0.3)  # frontend uses t_start = 0.7

    ode_configs = [
        ("bug_d10_t00_to_10_euler20", xinit_d10, cond_d10, 0.0, 1.0, 20, "euler"),
        ("fix_d10_t04_to_10_euler10", xinit_d10, cond_d10, 0.4, 1.0, 10, "euler"),
        ("fix_d10_t04_to_10_euler20", xinit_d10, cond_d10, 0.4, 1.0, 20, "euler"),
        ("fix_d10_t04_to_10_euler50", xinit_d10, cond_d10, 0.4, 1.0, 50, "euler"),
        ("fix_d10_t04_to_10_rk2_10", xinit_d10, cond_d10, 0.4, 1.0, 10, "midpoint"),
        ("fix_d10_t04_to_10_rk2_20", xinit_d10, cond_d10, 0.4, 1.0, 20, "midpoint"),
        ("fix_d03_t07_to_10_euler10", xinit_d03, cond_d03, 0.7, 1.0, 10, "euler"),
        ("fix_d03_t07_to_10_euler20", xinit_d03, cond_d03, 0.7, 1.0, 20, "euler"),
        ("fix_d03_t07_to_10_rk2_10", xinit_d03, cond_d03, 0.7, 1.0, 10, "midpoint"),
    ]
    for name, x0, cond, ts, te, st, sol in ode_configs:
        mel_ode = run_ode(step_sess, t_in_name, x0, cond, ts, te, st, sol)
        w_ort = render_ort_vocoder(voc_ort, mel_ode, f0_voc, TMP_DIR / f"ab_ode_{name}_ort.wav")
        w_ane = render_ane_vocoder(ROOT / ".cache/chiaki_vocoder_t64", mel_ode, f0_voc, TMP_DIR / f"ab_ode_{name}_ane64.wav")
        results["ode_solver_ab"][f"{name}__ort_voc"] = summarize_eval(run_eval(w_ort, ref_clean_ort))
        results["ode_solver_ab"][f"{name}__ane64_voc"] = summarize_eval(run_eval(w_ane, w_ort))

    args.out.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nSaved full A/B results to {args.out}")


if __name__ == "__main__":
    main()
