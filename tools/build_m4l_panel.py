#!/usr/bin/env python3
"""Generate the Ableton Live native-styled Max for Live companion panel:
    ableton/ku-seu-panel.amxd

Matches Ableton Live 12/13 EQ Eight & Compressor aesthetics (492 x 169 px):
  - Left   : 4 cyan-arc live.dial knobs (Tension, Breath, Growl, Falsetto) + Pitch numbox
  - Center : Dark #1C1C1C visualizer panel with live stereo meter, ANE telemetry,
             lyric/phoneme readout + 5 cyan/amber preset pills (Belt/Legato/Breath/Growl/Fals)
  - Right  : ANE Direct amber toggle, LQ/MQ/HQ mode selector, Render ANE button & Voicing dial
  - Audio  : Zero-latency stereo pass-through (plugin~ -> plugout~) + live.meter~
  - Control: Talks directly to ku-seu.vst3 embedded HTTP/JSON API (127.0.0.1:59990) via maxurl
"""

from __future__ import annotations

import json
import struct
from pathlib import Path


def make_dial(
    obj_id: str,
    shortname: str,
    longname: str,
    pres_rect: list[float],
    patch_rect: list[float],
    vmin: float,
    vmax: float,
    init: float,
    unitstyle: int = 5,  # 5 = %, 1 = float, 9 = custom
    units: str = "",
) -> dict:
    valueof = {
        "parameter_longname": longname,
        "parameter_shortname": shortname,
        "parameter_type": 0,
        "parameter_mmin": vmin,
        "parameter_mmax": vmax,
        "parameter_initial_enable": 1,
        "parameter_initial": [init],
        "parameter_unitstyle": unitstyle,
    }
    if units:
        valueof["parameter_units"] = units
    return {
        "box": {
            "id": obj_id,
            "maxclass": "live.dial",
            "numinlets": 1,
            "numoutlets": 2,
            "outlettype": ["", "float"],
            "parameter_enable": 1,
            "patching_rect": patch_rect,
            "presentation": 1,
            "presentation_rect": pres_rect,
            "varname": shortname.lower().replace(" ", "_"),
            "saved_attribute_attributes": {"valueof": valueof},
        }
    }


def make_button(
    obj_id: str,
    label: str,
    pres_rect: list[float],
    patch_rect: list[float],
    is_toggle: bool = False,
    amber: bool = False,
    init: int = 0,
) -> dict:
    box = {
        "id": obj_id,
        "maxclass": "live.text",
        "mode": 1 if is_toggle else 0,
        "numinlets": 1,
        "numoutlets": 2,
        "outlettype": ["", ""],
        "parameter_enable": 1,
        "patching_rect": patch_rect,
        "presentation": 1,
        "presentation_rect": pres_rect,
        "text": label,
        "texton": label,
        "varname": f"btn_{obj_id}",
        "saved_attribute_attributes": {
            "valueof": {
                "parameter_longname": label,
                "parameter_shortname": label,
                "parameter_type": 2,
                "parameter_enum": ["Off", "On"],
                "parameter_initial_enable": 1,
                "parameter_initial": [init],
            }
        },
    }
    if amber:
        box["activebgcolor"] = [0.95, 0.72, 0.12, 1.0]
        box["activebgoncolor"] = [0.98, 0.74, 0.10, 1.0]
    else:
        box["activebgoncolor"] = [0.16, 0.80, 0.96, 1.0]
    return {"box": box}


def build_patcher() -> dict:
    boxes: list[dict] = []
    lines: list[dict] = []

    def add_line(src: str, src_out: int, dst: str, dst_in: int) -> None:
        lines.append({"patchline": {"source": [src, src_out], "destination": [dst, dst_in]}})

    # 1. Audio I/O pass-through (zero-latency stereo pass-through)
    boxes.append({
        "box": {
            "id": "obj-in",
            "maxclass": "newobj",
            "text": "plugin~",
            "numinlets": 2,
            "numoutlets": 2,
            "outlettype": ["signal", "signal"],
            "patching_rect": [20.0, 20.0, 50.0, 22.0],
        }
    })
    boxes.append({
        "box": {
            "id": "obj-out",
            "maxclass": "newobj",
            "text": "plugout~",
            "numinlets": 2,
            "numoutlets": 2,
            "outlettype": ["signal", "signal"],
            "patching_rect": [20.0, 90.0, 56.0, 22.0],
        }
    })
    add_line("obj-in", 0, "obj-out", 0)
    add_line("obj-in", 1, "obj-out", 1)

    # 2. Left column: 4 Ableton cyan-arc live.dial knobs + Pitch numbox
    boxes.append(make_dial("dial-tension", "Tension", "Vocal Tension", [6.0, 6.0, 46.0, 48.0], [100.0, 20.0, 44.0, 48.0], -100.0, 100.0, 0.0, 5))
    boxes.append(make_dial("dial-breath", "Breath", "Breathiness", [56.0, 6.0, 46.0, 48.0], [150.0, 20.0, 44.0, 48.0], -100.0, 100.0, 0.0, 5))
    boxes.append(make_dial("dial-growl", "Growl", "Vocal Growl", [6.0, 60.0, 46.0, 48.0], [200.0, 20.0, 44.0, 48.0], 0.0, 100.0, 0.0, 5))
    boxes.append(make_dial("dial-falsetto", "Falsetto", "Falsetto", [56.0, 60.0, 46.0, 48.0], [250.0, 20.0, 44.0, 48.0], 0.0, 100.0, 0.0, 5))

    boxes.append({
        "box": {
            "id": "lbl-pitch",
            "maxclass": "live.comment",
            "text": "Pitch Shift",
            "numinlets": 1,
            "numoutlets": 0,
            "patching_rect": [100.0, 80.0, 60.0, 18.0],
            "presentation": 1,
            "presentation_rect": [8.0, 118.0, 94.0, 16.0],
            "textjustification": 1,
        }
    })
    boxes.append({
        "box": {
            "id": "num-pitch",
            "maxclass": "live.numbox",
            "numinlets": 1,
            "numoutlets": 2,
            "outlettype": ["", "float"],
            "parameter_enable": 1,
            "patching_rect": [100.0, 100.0, 56.0, 15.0],
            "presentation": 1,
            "presentation_rect": [14.0, 136.0, 82.0, 18.0],
            "varname": "pitch_shift",
            "saved_attribute_attributes": {
                "valueof": {
                    "parameter_longname": "Pitch Shift",
                    "parameter_shortname": "Pitch",
                    "parameter_type": 0,
                    "parameter_mmin": -12.0,
                    "parameter_mmax": 12.0,
                    "parameter_initial_enable": 1,
                    "parameter_initial": [0.0],
                    "parameter_unitstyle": 9,
                    "parameter_units": "st",
                }
            },
        }
    })

    # 3. Center Dark Visualizer Screen (EQ Eight / Compressor #1E1E1E style!)
    boxes.append({
        "box": {
            "id": "panel-screen",
            "maxclass": "panel",
            "mode": 0,
            "bgcolor": [0.118, 0.125, 0.145, 1.0],
            "border": 1,
            "bordercolor": [0.24, 0.27, 0.32, 1.0],
            "rounded": 4,
            "numinlets": 1,
            "numoutlets": 0,
            "patching_rect": [320.0, 20.0, 120.0, 60.0],
            "presentation": 1,
            "presentation_rect": [110.0, 8.0, 276.0, 122.0],
            "background": 1,
        }
    })
    boxes.append({
        "box": {
            "id": "txt-title",
            "maxclass": "live.comment",
            "text": "ku-seu  ·  Chiaki v1.7 (DiffSinger + ANE)",
            "textcolor": [0.92, 0.96, 1.0, 1.0],
            "fontface": 1,
            "fontsize": 10.5,
            "numinlets": 1,
            "numoutlets": 0,
            "patching_rect": [320.0, 90.0, 200.0, 18.0],
            "presentation": 1,
            "presentation_rect": [118.0, 14.0, 260.0, 18.0],
        }
    })
    boxes.append({
        "box": {
            "id": "txt-ane",
            "maxclass": "live.comment",
            "text": "● ANE M6 · 7.09 TFLOPS · 131x RT · :59990",
            "textcolor": [0.24, 0.94, 0.66, 1.0],
            "fontsize": 9.5,
            "numinlets": 1,
            "numoutlets": 0,
            "patching_rect": [320.0, 112.0, 220.0, 18.0],
            "presentation": 1,
            "presentation_rect": [118.0, 34.0, 260.0, 16.0],
        }
    })
    boxes.append({
        "box": {
            "id": "txt-lyric",
            "maxclass": "live.comment",
            "text": "Vocal Studio · Rectified Flow (LQ 6-step / HQ 20-step)",
            "textcolor": [0.98, 0.80, 0.34, 1.0],
            "fontsize": 9.5,
            "numinlets": 1,
            "numoutlets": 0,
            "patching_rect": [320.0, 134.0, 260.0, 18.0],
            "presentation": 1,
            "presentation_rect": [118.0, 56.0, 260.0, 16.0],
        }
    })
    boxes.append({
        "box": {
            "id": "txt-hint",
            "maxclass": "live.comment",
            "text": "Click presets below or open ku-seu 🔧 for Metal Piano Roll",
            "textcolor": [0.62, 0.68, 0.78, 1.0],
            "fontsize": 9.0,
            "numinlets": 1,
            "numoutlets": 0,
            "patching_rect": [320.0, 156.0, 260.0, 18.0],
            "presentation": 1,
            "presentation_rect": [118.0, 76.0, 260.0, 16.0],
        }
    })

    # Live stereo meter embedded right at the bottom of the dark visualizer screen!
    boxes.append({
        "box": {
            "id": "meter-out",
            "maxclass": "live.meter~",
            "orientation": 1,
            "numinlets": 2,
            "numoutlets": 1,
            "outlettype": ["list"],
            "patching_rect": [20.0, 52.0, 90.0, 16.0],
            "presentation": 1,
            "presentation_rect": [118.0, 102.0, 260.0, 18.0],
        }
    })
    add_line("obj-in", 0, "meter-out", 0)
    add_line("obj-in", 1, "meter-out", 1)

    # 5 EQ-Eight-style preset pills directly below the dark screen
    presets = [
        ("p-belt", "Belt", "belting"),
        ("p-leg", "Legato", "legato"),
        ("p-brth", "Breath", "breathy"),
        ("p-grwl", "Growl", "growl"),
        ("p-fals", "Fals", "falsetto"),
    ]
    for idx, (pid, lbl, pkey) in enumerate(presets):
        px = 110.0 + idx * 56.0
        boxes.append(make_button(pid, lbl, [px, 136.0, 52.0, 22.0], [100.0 + idx * 70.0, 180.0, 54.0, 20.0], is_toggle=False, amber=False))
        msg_id = f"msg-{pid}"
        boxes.append({
            "box": {
                "id": msg_id,
                "maxclass": "message",
                "text": f'post http://127.0.0.1:59990/v1/phonemes/preset {{"id":0,"preset":"{pkey}"}}',
                "numinlets": 2,
                "numoutlets": 1,
                "outlettype": [""],
                "patching_rect": [100.0 + idx * 70.0, 215.0, 260.0, 22.0],
            }
        })
        add_line(pid, 0, msg_id, 0)
        add_line(msg_id, 0, "obj-url", 0)

    # 4. Right Column: ANE Direct amber pill, LQ/MQ/HQ mode tab, Render ANE button, Voicing dial
    boxes.append(make_button("btn-ane", "ANE Direct", [394.0, 8.0, 90.0, 20.0], [500.0, 20.0, 80.0, 20.0], is_toggle=True, amber=True, init=1))
    boxes.append({
        "box": {
            "id": "tab-quality",
            "maxclass": "live.tab",
            "num_lines_patching": 1,
            "num_lines_presentation": 1,
            "numinlets": 1,
            "numoutlets": 3,
            "outlettype": ["", "", "float"],
            "parameter_enable": 1,
            "patching_rect": [500.0, 50.0, 90.0, 20.0],
            "presentation": 1,
            "presentation_rect": [394.0, 34.0, 90.0, 22.0],
            "varname": "render_quality",
            "saved_attribute_attributes": {
                "valueof": {
                    "parameter_longname": "Render Quality",
                    "parameter_shortname": "Quality",
                    "parameter_type": 2,
                    "parameter_enum": ["LQ", "MQ", "HQ"],
                    "parameter_initial_enable": 1,
                    "parameter_initial": [2],
                    "parameter_unitstyle": 9,
                }
            },
        }
    })
    boxes.append(make_button("btn-render", "Render ANE", [394.0, 62.0, 90.0, 24.0], [500.0, 80.0, 84.0, 22.0], is_toggle=False, amber=True))
    boxes.append(make_dial("dial-voicing", "Voicing", "Vocal Voicing", [416.0, 96.0, 46.0, 48.0], [500.0, 115.0, 44.0, 48.0], 0.0, 100.0, 100.0, 5))

    # HTTP bridge via Max built-in maxurl
    boxes.append({
        "box": {
            "id": "msg-render",
            "maxclass": "message",
            "text": 'post http://127.0.0.1:59990/v1/render {"start_note":0,"count":16,"quality":"hq"}',
            "numinlets": 2,
            "numoutlets": 1,
            "outlettype": [""],
            "patching_rect": [500.0, 215.0, 310.0, 22.0],
        }
    })
    boxes.append({
        "box": {
            "id": "obj-url",
            "maxclass": "newobj",
            "text": "maxurl",
            "numinlets": 1,
            "numoutlets": 2,
            "outlettype": ["dictionary", ""],
            "patching_rect": [320.0, 265.0, 52.0, 22.0],
        }
    })
    add_line("btn-render", 0, "msg-render", 0)
    add_line("msg-render", 0, "obj-url", 0)

    return {
        "patcher": {
            "fileversion": 1,
            "appversion": {"major": 9, "minor": 0, "revision": 0, "architecture": "arm64", "modernui": 1},
            "classnamespace": "box",
            "rect": [100.0, 100.0, 860.0, 340.0],
            "openinpresentation": 1,
            "devicewidth": 492.0,
            "description": "ku-seu Ableton-native Vocal Control & ANE Monitor Panel (492x169)",
            "boxes": boxes,
            "lines": lines,
            "dependency_cache": [],
            "autosave": 0,
        }
    }


def write_amxd(out_path: Path, patcher: dict) -> None:
    payload = json.dumps(patcher, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    # Standard Ableton Max for Live Audio Effect (.amxd) binary container:
    #   'ampf' + u32(4) + 'aaaa' + 'meta' + u32(4) + u32(0) + 'ptch' + u32(len) + JSON
    header = (
        b"ampf" + struct.pack("<I", 4) + b"aaaa"
        + b"meta" + struct.pack("<I", 4) + struct.pack("<I", 0)
        + b"ptch" + struct.pack("<I", len(payload))
    )
    out_path.write_bytes(header + payload)


def main() -> int:
    root = Path(__file__).resolve().parent.parent
    out = root / "ableton" / "ku-seu-panel.amxd"
    patcher = build_patcher()
    write_amxd(out, patcher)
    print(f"Generated {out} ({out.stat().st_size} bytes, {len(patcher['patcher']['boxes'])} Max objects)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
