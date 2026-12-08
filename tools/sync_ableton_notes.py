#!/usr/bin/env python3
"""Sync vocal notes from a running ku-seu instance (:59990) onto an Ableton Live MIDI track
so all notes appear natively on the DAW's Arrangement & Session timelines and piano roll."""

import argparse
import json
import math
import subprocess
import tempfile
import urllib.request
from pathlib import Path


def fetch_kuseu_notes(port: int) -> list[dict]:
    url = f"http://127.0.0.1:{port}/v1/notes?offset=0&limit=4096"
    with urllib.request.urlopen(url, timeout=5) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    if not data.get("ok"):
        raise RuntimeError(f"ku-seu error: {data}")
    return data.get("notes", [])


def main() -> int:
    ap = argparse.ArgumentParser(description="Mirror ku-seu vocal notes onto an Ableton Live MIDI track")
    ap.add_argument("--track", type=int, default=0, help="Ableton track index holding ku-seu.vst3 (default: 0)")
    ap.add_argument("--port", type=int, default=59990, help="ku-seu Agent HTTP port (default: 59990)")
    ap.add_argument("--clip-slot", type=int, default=0, help="Session clip slot index (default: 0)")
    ap.add_argument("--name", default="ku-seu Vocal Notes", help="Clip name")
    args = ap.parse_args()

    notes = fetch_kuseu_notes(args.port)
    if not notes:
        print("No notes found in ku-seu session.")
        return 1

    ableton_notes = []
    max_end = 4.0
    for n in notes:
        start = float(n["beat"])
        dur = max(0.0625, float(n["duration_beats"]))
        pitch = int(n["midi"])
        ableton_notes.append({
            "pitch": pitch,
            "start_time": round(start, 6),
            "duration": round(dur, 6),
            "velocity": 100,
            "mute": False,
        })
        max_end = max(max_end, start + dur)

    clip_len = float(math.ceil(max_end / 4.0) * 4.0)
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as tf:
        json.dump(ableton_notes, tf)
        notes_path = Path(tf.name)

    try:
        # 1. Create Arrangement clip on the target track with all vocal notes
        arr_cmd = [
            "ableton-cli", "--output", "json",
            "arrangement", "clip", "create", str(args.track),
            "--start", "0.0",
            "--length", str(clip_len),
            "--notes-file", str(notes_path),
        ]
        r1 = subprocess.run(arr_cmd, capture_output=True, text=True)
        print("Arrangement clip:", r1.stdout.strip() or r1.stderr.strip())

        # 2. Also populate Session clip slot so Session View displays the notes too
        subprocess.run(
            ["ableton-cli", "clip", "create", str(args.track), str(args.clip_slot), "--length", str(clip_len)],
            capture_output=True, text=True,
        )
        r2 = subprocess.run(
            ["ableton-cli", "--output", "json", "clip", "notes", "add",
             str(args.track), str(args.clip_slot), "--notes-file", str(notes_path)],
            capture_output=True, text=True,
        )
        subprocess.run(
            ["ableton-cli", "clip", "name", "set", str(args.track), str(args.clip_slot), args.name],
            capture_output=True, text=True,
        )
        print("Session clip:", r2.stdout.strip() or r2.stderr.strip())
        print(f"Synced {len(ableton_notes)} vocal notes ({clip_len:.0f} beats) -> Ableton Track {args.track}")
        return 0
    finally:
        notes_path.unlink(missing_ok=True)


if __name__ == "__main__":
    raise SystemExit(main())
