#!/usr/bin/env python3
"""Run stories260K generation through SimCard (the compiled passes, executed per pixel) beside the pinned
gpu_model.py simulation, and compare the generated tokens and every recorded intermediate site bit for bit.

  python3 verify.py [--tokens 120] [--prompt "Once upon a time"] [--stats]
"""
import argparse
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import calib  # noqa: E402
from gpu_model import Q  # noqa: E402
from compiler import Compiler, pow2  # noqa: E402
from simcard import SimCard  # noqa: E402


def run_with_sites(card, comp, passes, sites, env, hw, T):
    """execute the token's passes, reading each named site right after the pass that completes it"""
    R = {}
    done = 0
    for site in sorted(sites, key=lambda s: s[4]):
        card.run_all(passes[done:site[4]], env)
        done = site[4]
        R.update(read_sites(card, [site], hw, T))
    card.run_all(passes[done:], env)
    R["argmax"] = card.read32(comp.result_addr) & 0xFFFF
    return R


def read_sites(card, sites, hw, T):
    R = {}
    for name, vec, fac, extra, _ in sites:
        if extra is not None and extra[0] == "att_p":
            _, SC, H = extra
            u = np.concatenate([card.read_bytes(SC.off(0, h), T) for h in range(H)])
            R[name] = Q(u, 1.0 / 255.0, "U8").value(hw)
            continue
        rb = getattr(vec.img, "row_bytes", None)       # a wrapped vector in a working set narrower than its pitch
        if rb and rb != vec.img.pitch and vec.n > rb:
            u = np.concatenate([card.read_bytes(vec.addr + r * vec.img.pitch, min(rb, vec.n - r * rb))
                                for r in range(-(-vec.n // rb))])
        else:
            u = card.read_bytes(vec.addr, vec.n)
        v = Q(u, vec.unit, vec.fmt, vec.off).value(hw)
        R[name] = v * fac if fac is not None else v
        if name == "logits":
            R["logit_bytes"] = u
    return R


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokens", type=int, default=120)
    ap.add_argument("--prompt", default="Once upon a time")
    ap.add_argument("--quiet", action="store_true")
    ap.add_argument("--pitch", type=int, default=640, help="working-set row stride (1664: a 1600 x 1200 mode)")
    a = ap.parse_args()
    cfg, w, tok, gm = calib.calibrated()
    hw = gm.hw
    t0 = time.time()
    comp = Compiler(gm, cfg, a.pitch)
    card = SimCard()
    card.upload(comp.load_uploads())
    print(f"compiled 10 Tp variants and uploaded {sum(len(u.data) for u in comp.load_uploads()) / 1e6:.2f} MB "
          f"in {time.time() - t0:.1f} s; working set {comp.ws_rows} of 480 rows")
    ids = tok.encode(a.prompt)
    gm.reset()
    out_g, out_c = list(ids), list(ids)
    nsite = nbad = 0
    worst = {}
    tg = tc = 0.0
    for pos in range(a.tokens):
        tokg = out_g[pos]
        tokc = out_c[pos]
        Rg = {}
        t1 = time.time()
        gm.forward(tokg, pos, Rg)
        t2 = time.time()
        passes, sites = comp.compile(pow2(pos + 1))
        Rc = run_with_sites(card, comp, passes, sites, {"token": tokc, "pos": pos}, hw, pos + 1)
        t3 = time.time()
        tg += t2 - t1
        tc += t3 - t2
        bad = []
        for k, v in Rc.items():
            nsite += 1
            if not np.array_equal(np.asarray(v), np.asarray(Rg[k])):
                nbad += 1
                bad.append(k)
                d = np.abs(np.asarray(v, float) - np.asarray(Rg[k], float))
                worst[k] = max(worst.get(k, 0), float(d.max()))
        if pos + 1 >= len(out_g):
            out_g.append(Rg["argmax"])
            out_c.append(Rc["argmax"])
        if bad and not a.quiet:
            print(f"pos {pos}: {len(bad)} sites differ: {bad[:6]}")
        if not a.quiet and pos % 20 == 0:
            print(f"pos {pos:4d}  Tp {pow2(pos + 1):3d}  passes {len(passes)}  gm {t2 - t1:.2f} s  simcard {t3 - t2:.2f} s",
                  flush=True)
    same = out_g == out_c
    print(f"\n{a.tokens} positions: tokens identical: {same}; sites compared {nsite}, differing {nbad}")
    if worst:
        print("worst differences:", worst)
    print("gpu_model:", repr(tok.decode(out_g[1:])))
    print("SimCard:  ", repr(tok.decode(out_c[1:])))
    print(f"time: gpu_model {tg:.1f} s, SimCard {tc:.1f} s")
    return 0 if same and nbad == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
