#!/usr/bin/env python3
"""Differential test: random legal celsius scenes (gen.py) on the card and on the simulator, VRAM compared byte for
byte. On a divergence: the first differing byte, the draw that last wrote it in the simulator and that draw's
state, the attribute values / texel the simulator used at that pixel, and (with --bisect) the first draw after which
the card and the simulator differ.

    diff.py --card [--seeds 50] [--start 0] [--unverified] [--bisect] [--save-dir fails/] [--max-size 48]
    diff.py --card --replay fails/seed_17.json [--bisect]
    diff.py --sim-only ...          (no hardware: the simulator against itself, to check the harness)

The card is opened as the measure scripts do (teensy.TeensyLink, nv11.Nv11.bring_up + init_3d) once per run.
Every scene uploads every byte it reads (textures, palettes, render-target backgrounds), so scenes do not depend on
what VRAM held before. Reads go through BAR1 one dword at a time (no burst reads on the link), which bounds the
target sizes (default up to 48x48).
"""
import argparse
import json
import math
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common  # noqa: E402,F401
import gen  # noqa: E402
import nv11  # noqa: E402
import numpy as np  # noqa: E402
from card import Nv11Sim  # noqa: E402
from link import SimAgp  # noqa: E402

HOST = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "host")


def open_card():
    sys.path.insert(0, HOST)
    import teensy
    link = teensy.TeensyLink()
    if not link.enable(True) & 2:
        raise SystemExit("FPGA / card not answering (teensy enable)")
    gpu = nv11.Nv11(teensy.TeensyAgp(link), log=lambda s: None)
    gpu.bring_up()
    gpu.init_3d()
    return gpu, link


def open_sim(hazards="record"):
    sim = Nv11Sim(hazards=hazards)
    gpu = nv11.Nv11(SimAgp(sim), log=None)
    gpu.bring_up()
    gpu.init_3d()
    return gpu, sim


def explain(sim, scene, k, i):
    """the simulator's view of byte i of region k: the draw that wrote it and what it computed there"""
    rg = scene["regions"][k]
    addr = rg["off"] + i
    x, y = (i % rg["pitch"]) // rg["cpp"], i // rg["pitch"]
    g = int(sim.byte_gen[addr])
    out = [f"region {k}: {rg['fmt']} {rg['w']}x{rg['h']} pitch {rg['pitch']} at {rg['off']:#x}; byte {i} = pixel "
           f"({x}, {y}) channel {i % rg['cpp']} (B, G, R, A)"]
    d = (sim.draw_log or {}).get(g)
    if d is None:
        out.append("  the simulator did not draw this byte (it holds the uploaded background)")
        return "\n".join(out)
    out.append(f"  last written by draw #{d['draw']} ({d['prim']}, {d['pixels']} fragments), write generation {g}")
    out.append(f"  state: " + ", ".join(f"{a}={b:#x}" for a, b in d["state"].items()))
    out.append(f"  combiners (IN_ALPHA0/1 IN_RGB0/1 C0 C1 OUT_ALPHA0/1 OUT_RGB0/1 FINAL0/1): {' '.join(d['rc'])}")
    if d["colours"]:
        out.append(f"  flat colours (BGRA): {d['colours']}")
    fa, (ox, oy) = d["fa"], d["origin"]
    px, py = x + 0.5 - ox, y + 0.5 - oy
    A = [fa[0][j] + px * fa[1][j] + py * fa[2][j] for j in range(8)]
    if d["fw"]:
        W = d["fw"][0] + px * d["fw"][1] + py * d["fw"][2]
        A = [v / W for v in A]
    for u, un in enumerate(d["units"]):
        if un is None:
            continue
        s, t, q = float(A[4 * u]), float(A[4 * u + 1]), float(A[4 * u + 3])
        if q != 1.0:
            s, t = s / q, t / q
        rect = un["name"].endswith("_RECT")
        ti, tj = (math.floor(s), math.floor(t)) if rect else (math.floor(s * un["w"]), math.floor(t * un["h"]))
        out.append(f"  unit {u}: {un['name']} {un['w']}x{un['h']} at {un['base']:#x} wrap {un['wrap']}: "
                   f"s={s!r} t={t!r} -> texel ({ti}, {tj}) before wrap" +
                   (" (a coordinate within 1e-6 of a texel edge: the raster / interpolation rule decides)"
                    if min(abs(s * (1 if rect else un['w']) - round(s * (1 if rect else un['w']))),
                           abs(t * (1 if rect else un['h']) - round(t * (1 if rect else un['h'])))) < 1e-6 else ""))
    return "\n".join(out)


def compare(scene, got_card, got_sim):
    for k, (a, b) in enumerate(zip(got_card, got_sim)):
        if a != b:
            ca = np.frombuffer(a, np.uint8)
            cb = np.frombuffer(b, np.uint8)
            bad = np.nonzero(ca != cb)[0]
            return k, int(bad[0]), len(bad), int(ca[bad[0]]), int(cb[bad[0]])
    return None


def run_one(scene, card_gpu, sim_hazards, upto=None):
    sgpu, sim = open_sim(sim_hazards)
    sim.draw_log = {}
    gen.run_scene(sgpu, scene, upto=upto)
    got_sim = [bytes(sim.vram[r["off"]:r["off"] + r["nbytes"]]) for r in scene["regions"]]
    if card_gpu is None:
        return got_sim, got_sim, sim
    gen.run_scene(card_gpu, scene, upto=upto)
    errs = card_gpu.check_errors()
    if errs:
        print("  card latched: " + "; ".join(errs))
    got_card = gen.read_regions(card_gpu, scene)
    return got_card, got_sim, sim


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--card", action="store_true")
    g.add_argument("--sim-only", action="store_true")
    ap.add_argument("--seeds", type=int, default=50)
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--unverified", action="store_true", help="also the ASSUMED features (gen.py docstring)")
    ap.add_argument("--max-size", type=int, default=48)
    ap.add_argument("--max-draws", type=int, default=6)
    ap.add_argument("--bisect", action="store_true", help="on a divergence, find the first draw that differs")
    ap.add_argument("--replay", help="a saved scene (JSON) instead of generated ones")
    ap.add_argument("--save-dir", default="nv11sim_fails")
    ap.add_argument("--hazards", default="record")
    a = ap.parse_args()
    card_gpu = None
    if a.card:
        card_gpu, link = open_card()
    if a.replay:
        with open(a.replay) as f:
            scenes = [json.load(f)]
    else:
        scenes = (gen.generate(s, verified=not a.unverified, max_draws=a.max_draws, max_size=a.max_size)
                  for s in range(a.start, a.start + a.seeds))
    n = bad = 0
    t0 = time.time()
    for scene in scenes:
        n += 1
        got_card, got_sim, sim = run_one(scene, card_gpu, a.hazards)
        hz = [k for k, _, _ in sim.policy.events]
        d = compare(scene, got_card, got_sim)
        if d is None:
            print(f"seed {scene['seed']}: identical ({sum(r['nbytes'] for r in scene['regions'])} bytes)"
                  + (f"; simulator hazards {hz}" if hz else ""))
            continue
        bad += 1
        k, i, nb, vc, vs = d
        print(f"seed {scene['seed']}: DIVERGES: region {k}, {nb} bytes differ; first byte {i}: card {vc} sim {vs}")
        print(explain(sim, scene, k, i))
        if hz:
            print(f"  simulator hazards: {hz}")
        os.makedirs(a.save_dir, exist_ok=True)
        path = os.path.join(a.save_dir, f"seed_{scene['seed']}.json")
        with open(path, "w") as f:
            json.dump(scene, f)
        print(f"  scene saved: {path}")
        if a.bisect and card_gpu is not None:
            ndraws = sum(1 for st in scene["steps"] if st["op"] == "m" and st["mthd"] == nv11.C3D["VERTEX_BEGIN_END"]
                         and st["data"] == [0])
            lo, hi = 0, ndraws               # invariant: after lo draws equal, after hi draws different
            while hi - lo > 1:
                mid = (lo + hi) // 2
                c, s, _ = run_one(scene, card_gpu, a.hazards, upto=mid)
                if compare(scene, c, s) is None:
                    lo = mid
                else:
                    hi = mid
            print(f"  bisect: identical after {lo} draws, different after {hi}: draw #{hi} is the first that differs")
    print(f"{n - bad}/{n} scenes identical; {time.time() - t0:.1f} s")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
