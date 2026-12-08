#!/usr/bin/env python3
"""Bidirectional MIDI note sync between ku-seu (:59990) and an Ableton Live MIDI track.

Modes:
  --push (default): Splits ku-seu vocal notes into musical phrases, creates phrase-aligned
                    Arrangement MIDI clips on the Ableton track, and creates lyric-named
                    Session clips (e.g. "Bar 3: Something is stirring").
  --pull          : Reads edited MIDI notes from Ableton's Arrangement clips on the target
                    track and pushes pitch/timing updates back into ku-seu (/v1/notes/sync_midi)
                    while preserving lyrics, phonemes, and vocal expression.
"""

import argparse
import json
import math
import subprocess
import tempfile
import urllib.request
from pathlib import Path


def kuseu_request(port: int, method: str, path: str, payload: dict | None = None) -> dict:
    url = f"http://127.0.0.1:{port}{path}"
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    req = urllib.request.Request(url, data=data, method=method)
    if data is not None:
        req.add_header("Content-Type", "application/json")
    with urllib.request.urlopen(req, timeout=10) as resp:
        return json.loads(resp.read().decode("utf-8"))


def run_ableton(*args: str) -> dict:
    res = subprocess.run(["ableton-cli", "--output", "json", *args], capture_output=True, text=True)
    out = res.stdout.strip()
    if not out:
        return {"ok": False, "error": res.stderr.strip()}
    try:
        return json.loads(out)
    except json.JSONDecodeError:
        return {"ok": False, "error": out}


def split_into_phrases(notes: list[dict], rest_gap_beats: float = 1.0, max_notes: int = 16) -> list[list[dict]]:
    if not notes:
        return []
    phrases: list[list[dict]] = [[notes[0]]]
    for n in notes[1:]:
        prev = phrases[-1][-1]
        prev_end = float(prev["beat"]) + float(prev["duration_beats"])
        gap = float(n["beat"]) - prev_end
        if gap >= rest_gap_beats or len(phrases[-1]) >= max_notes:
            phrases.append([n])
        else:
            phrases[-1].append(n)
    return phrases


def phrase_label(phrase: list[dict]) -> str:
    bar = int(float(phrase[0]["beat"]) // 4) + 1
    words = [str(n.get("lyric", "")).strip() for n in phrase if str(n.get("lyric", "")).strip() not in ("", "+")]
    snippet = " ".join(words[:6])
    if len(snippet) > 34:
        snippet = snippet[:31] + "..."
    return f"Bar {bar}: {snippet}" if snippet else f"Bar {bar} Vocal"


def do_push(track: int, port: int, max_session_slots: int = 8) -> int:
    resp = kuseu_request(port, "GET", "/v1/notes?offset=0&limit=4096")
    if not resp.get("ok"):
        raise RuntimeError(f"ku-seu error: {resp}")
    notes = resp.get("notes", [])
    if not notes:
        print("No notes found in ku-seu session.")
        return 1

    # 1. Clear existing Arrangement clips on target track (delete from highest index down)
    existing = run_ableton("arrangement", "clip", "list", str(track))
    if existing.get("ok"):
        clips = existing.get("result", {}).get("clips", [])
        for idx in range(len(clips) - 1, -1, -1):
            run_ableton("arrangement", "clip", "delete", str(track), str(idx))

    # 2. Split into musical phrases and create phrase-aligned Arrangement MIDI clips
    phrases = split_into_phrases(notes)
    created_arr = 0
    for pi, ph in enumerate(phrases):
        p_start = math.floor(float(ph[0]["beat"]) * 4.0) / 4.0
        p_end = max(float(n["beat"]) + float(n["duration_beats"]) for n in ph)
        p_len = max(1.0, math.ceil((p_end - p_start) * 4.0) / 4.0)
        label = phrase_label(ph)

        rel_notes = [
            {
                "pitch": int(n["midi"]),
                "start_time": round(max(0.0, float(n["beat"]) - p_start), 6),
                "duration": round(max(0.0625, float(n["duration_beats"])), 6),
                "velocity": 100,
                "mute": False,
            }
            for n in ph
        ]
        with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as tf:
            json.dump(rel_notes, tf)
            nf = Path(tf.name)
        try:
            r = run_ableton(
                "arrangement", "clip", "create", str(track),
                "--start", str(p_start),
                "--length", str(p_len),
                "--notes-file", str(nf),
            )
            if r.get("ok"):
                created_arr += 1

            # Also mirror first N phrases into lyric-named Session clips for instant lyric visibility
            if pi < max_session_slots:
                subprocess.run(
                    ["ableton-cli", "clip", "create", str(track), str(pi), "--length", str(p_len)],
                    capture_output=True, text=True,
                )
                subprocess.run(
                    ["ableton-cli", "clip", "notes", "clear", str(track), str(pi)],
                    capture_output=True, text=True,
                )
                subprocess.run(
                    ["ableton-cli", "clip", "notes", "add", str(track), str(pi), "--notes-file", str(nf)],
                    capture_output=True, text=True,
                )
                subprocess.run(
                    ["ableton-cli", "clip", "name", "set", str(track), str(pi), label],
                    capture_output=True, text=True,
                )
        finally:
            nf.unlink(missing_ok=True)

    print(f"PUSH OK: {len(notes)} notes split into {created_arr}/{len(phrases)} phrase clips on Ableton Track {track}")
    for pi, ph in enumerate(phrases[:6]):
        print(f"  [{pi}] {phrase_label(ph)} ({len(ph)} notes)")
    if len(phrases) > 6:
        print(f"  ... (+{len(phrases) - 6} more phrases)")
    return 0


def do_pull(track: int, port: int, render_after: bool = True) -> int:
    listed = run_ableton("arrangement", "clip", "list", str(track))
    if not listed.get("ok"):
        raise RuntimeError(f"Failed to list Arrangement clips on track {track}: {listed}")
    clips = listed.get("result", {}).get("clips", [])
    merged: list[dict] = []
    for idx, c in enumerate(clips):
        c_start = float(c.get("start_time", 0.0))
        nr = run_ableton("arrangement", "clip", "notes", "get", str(track), str(idx))
        if not nr.get("ok"):
            continue
        for n in nr.get("result", {}).get("notes", []):
            if n.get("mute", False):
                continue
            merged.append({
                "beat": round(c_start + float(n["start_time"]), 6),
                "duration_beats": round(float(n["duration"]), 6),
                "midi": int(n["pitch"]),
            })

    if not merged:
        print(f"No MIDI notes found in Arrangement clips on Ableton Track {track}.")
        return 1

    sync_res = kuseu_request(port, "POST", "/v1/notes/sync_midi", {"notes": merged})
    print("PULL -> ku-seu:", json.dumps(sync_res))
    if render_after and sync_res.get("ok"):
        ren = kuseu_request(port, "POST", "/v1/render", {"start_note": 0, "count": min(16, len(merged)), "steps": 16})
        print("ANE Render:", json.dumps(ren))
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Bidirectional ku-seu <-> Ableton Live MIDI note sync")
    ap.add_argument("--track", type=int, default=0, help="Ableton track index holding ku-seu.vst3 (default: 0)")
    ap.add_argument("--port", type=int, default=59990, help="ku-seu Agent HTTP port (default: 59990)")
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--push", action="store_true", help="Push ku-seu notes as phrase-split clips to Ableton (default)")
    mode.add_argument("--pull", action="store_true", help="Pull edited Ableton MIDI notes back into ku-seu")
    ap.add_argument("--no-render", action="store_true", help="Skip auto ANE render after --pull")
    args = ap.parse_args()

    if args.pull:
        return do_pull(args.track, args.port, render_after=not args.no_render)
    return do_push(args.track, args.port)


if __name__ == "__main__":
    raise SystemExit(main())
