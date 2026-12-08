"""The C fragment kernel against the numpy reference: random scenes (gen.py), each run on two simulated cards, one per
engine; every compared region and every hazard event must be identical.

    python nv11sim/selftest.py [--seeds 200] [--start 0] [--unverified] [--hazards record]
"""
import argparse
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common  # noqa: E402,F401
import fast  # noqa: E402
import gen  # noqa: E402
import nv11  # noqa: E402
from card import Nv11Sim  # noqa: E402
from common import SimUnsupported  # noqa: E402
from link import SimAgp  # noqa: E402


def fresh(hazards):
    card = Nv11Sim(hazards=hazards)
    gpu = nv11.Nv11(SimAgp(card), log=None)
    gpu.bring_up()
    gpu.init_3d()
    return card, gpu


def run(scene, engine, hazards):
    fast.use(engine)
    card, gpu = fresh(hazards)
    try:
        gen.run_scene(gpu, scene)
        err = None
    except (SimUnsupported, nv11.GpuError) as e:
        err = f"{type(e).__name__}: {e}"
    regions = [bytes(card.vram[r["off"]:r["off"] + r["nbytes"]]) for r in scene["regions"]]
    kinds = [k for k, _, _ in card.policy.events]
    return regions, err, kinds, card


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=200)
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--unverified", action="store_true")
    ap.add_argument("--hazards", default="record")
    a = ap.parse_args()
    bad = 0
    tc = tn = 0.0
    counts = dict(c=0, numpy=0)
    for seed in range(a.start, a.start + a.seeds):
        scene = gen.generate(seed, verified=not a.unverified)
        t = time.time()
        rc, ec, kc, cc = run(scene, "c", a.hazards)
        tc += time.time() - t
        t = time.time()
        rn, en, kn, cn = run(scene, "numpy", a.hazards)
        tn += time.time() - t
        counts["c"] += cc.celsius().stats["c_prims"]
        counts["numpy"] += cc.celsius().stats["numpy_prims"]
        ok = rc == rn and ec == en and kc == kn
        if not ok:
            bad += 1
            why = []
            if ec != en:
                why.append(f"errors differ: C {ec!r} / numpy {en!r}")
            if kc != kn:
                why.append(f"hazards differ: C {kc} / numpy {kn}")
            for k, (x, y) in enumerate(zip(rc, rn)):
                if x != y:
                    i = next(j for j in range(len(x)) if x[j] != y[j])
                    rg = scene["regions"][k]
                    why.append(f"region {k} ({rg['fmt']} {rg['w']}x{rg['h']} pitch {rg['pitch']}) byte {i} "
                               f"(x {i % rg['pitch'] // rg['cpp']}, y {i // rg['pitch']}): C {x[i]} numpy {y[i]}")
                    break
            print(f"seed {seed}: MISMATCH; " + "; ".join(why))
        elif ec:
            print(f"seed {seed}: both stopped: {ec}")
    print(f"{a.seeds - bad}/{a.seeds} scenes identical ({'unverified' if a.unverified else 'verified'} features); "
          f"primitives on C {counts['c']}, on numpy fallback {counts['numpy']}; time C {tc:.1f} s, numpy {tn:.1f} s")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
