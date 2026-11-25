#!/usr/bin/env python3
"""3D model for F1: two Littelfuse 100-series 5x20 fuse clips holding a 5x20 glass fuse.

KiCad's Fuseholder_Clip-5x20mm_Littelfuse_100 footprint points at a STEP that the library does not ship.
This writes an approximate model (clip outline from the footprint's F.Fab; heights approximate) and a
copy of the footprint in the project library that uses it.

Run with the project venv (cadquery): .venv/bin/python scripts/gen_fuseclip_step.py
"""
import pathlib
import re

import cadquery as cq

ROOT = pathlib.Path(__file__).resolve().parents[1]
NAME = "Fuseholder_Clip-5x20mm_Littelfuse_100_Inline_P20.50x4.60mm_D1.30mm_Horizontal"
SRC_FP = pathlib.Path("/usr/share/kicad/footprints/Fuse.pretty") / f"{NAME}.kicad_mod"
STEP = ROOT / "kicad/lib/3dmodels" / f"{NAME}.step"
DST_FP = ROOT / "kicad/lib/geforce2llm.pretty" / f"{NAME}.kicad_mod"

CLIP_X = ((0.05, 4.55), (15.95, 20.45))   # F.Fab outline of each clip
CLIP_W = 5.94                             # y extent
T = 0.4                                   # sheet thickness
AXIS_Z = 5.6                              # fuse centre height above the board
FINGER_H = 8.0
PIN_D, PIN_L = 0.9, 3.5
PADS = (0.0, 4.6, 15.9, 20.5)


def clip(x0, x1):
    w = x1 - x0
    base = cq.Workplane("XY").box(w, CLIP_W, T, centered=(False, True, False)).translate((x0, 0, 0))
    for s in (-1, 1):
        finger = (cq.Workplane("XY").box(w, T, FINGER_H, centered=(False, True, False))
                  .translate((x0, s * (CLIP_W / 2 - T / 2), 0)))
        base = base.union(finger)
    return base


def main():
    clips = clip(*CLIP_X[0]).union(clip(*CLIP_X[1]))
    for x in PADS:
        clips = clips.union(cq.Workplane("XY").circle(PIN_D / 2).extrude(PIN_L).translate((x, 0, -PIN_L)))
    cx = (CLIP_X[0][0] + CLIP_X[1][1]) / 2
    glass = cq.Workplane("YZ").circle(2.5).extrude(20 - 2 * 4.5).translate((cx - 5.5, 0, AXIS_Z))
    caps = None
    for x in (cx - 10, cx + 5.5):
        c = cq.Workplane("YZ").circle(2.6).extrude(4.5).translate((x, 0, AXIS_Z))
        caps = c if caps is None else caps.union(c)
    asm = cq.Assembly()
    asm.add(clips, name="clips", color=cq.Color(0.80, 0.80, 0.82))
    asm.add(caps, name="caps", color=cq.Color(0.85, 0.85, 0.85))
    asm.add(glass, name="glass", color=cq.Color(0.75, 0.85, 0.90, 0.5))
    STEP.parent.mkdir(parents=True, exist_ok=True)
    asm.save(str(STEP))
    fp = SRC_FP.read_text()
    fp = re.sub(r'\(model "[^"]+"', f'(model "${{KIPRJMOD}}/lib/3dmodels/{NAME}.step"', fp)
    fp = fp.replace('(descr "', '(descr "Project copy with generated 3D model (gen_fuseclip_step.py). ', 1)
    DST_FP.write_text(fp)
    print("wrote", STEP.relative_to(ROOT), "and", DST_FP.relative_to(ROOT))


if __name__ == "__main__":
    main()
