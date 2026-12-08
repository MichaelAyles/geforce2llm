#!/usr/bin/env python3
"""PlanarMzCompiler (compiler_mz_planar.py) against MzCompiler on SimCard: every token id, the residual stream
(xa, xb), the logits image, and every matvec output vector at the end of each token must be byte-identical.
With --sched the planar passes also run as a barrier schedule on a SimCard with the stale-cache check.

  interface/.venv/bin/python verify_planar.py [--tokens 8] [--sched] [--i8-direct]
"""
import argparse
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import mz_calib  # noqa: E402  (first)
import numpy as np  # noqa: E402
from compiler import pow2  # noqa: E402
from compiler_mz_planar import build  # noqa: E402
from simcard import SimCard  # noqa: E402
from run import Runner  # noqa: E402
import barrier_sched as B  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokens", type=int, default=8)
    ap.add_argument("--question", default="What is the capital of France?")
    ap.add_argument("--sched", action="store_true")
    ap.add_argument("--i8-direct", action="store_true", help="(needs SimCard i8_replicates)")
    ap.add_argument("--net", default="minueza", choices=["minueza", "q12"])
    ap.add_argument("--wide", action="store_true")
    a = ap.parse_args()
    cfg, w, tok, gm, ref_c = build(a.net, planar=False, wide=a.wide)
    _, _, _, _, pl_c = build(a.net, planar=True, wide=a.wide)
    pl_c.i8_direct = a.i8_direct
    card = SimCard(cache_check=a.sched)
    card.i8_replicates = a.i8_direct
    ref = Runner(SimCard(), ref_c, tok)
    pl = Runner(card, B.Scheduled(pl_c) if a.sched else pl_c, tok)
    ref.load()
    pl.load()
    ref.reset()
    pl.reset()
    names = ["xa", "xb", "q", "k", "v", "o", "h1", "h3", "w2", "logits"]
    ids = tok.chat(a.question)
    out = list(ids)
    bad = 0
    for pos in range(len(ids) - 1 + a.tokens):
        t0 = time.time()
        tr = ref.step(out[pos], pos)
        tp = pl.step(out[pos], pos)
        diff = []
        for nm in names:
            img = ref_c.v[nm]
            nb = 4 * img.w
            r_ = ref.card.read_bytes(img.off(), nb)
            p_ = pl.card.read_bytes(pl_c.v[nm].off(), nb)
            if not np.array_equal(r_, p_):
                diff.append(nm)
        n1 = len(ref_c.compile(pow2(pos + 1))[0])
        n2 = len(pl_c.compile(pow2(pos + 1))[0])
        px1 = sum(p.pixels({"token": 1, "pos": pos, "noise": 0}) for p in ref_c.compile(pow2(pos + 1))[0])
        px2 = sum(p.pixels({"token": 1, "pos": pos, "noise": 0}) for p in pl_c.compile(pow2(pos + 1))[0])
        print(f"pos {pos:3d}: token {tr} planar {tp}  vectors differing {diff}  passes {n1} -> {n2}, "
              f"pixels {px1 / 1e6:.2f} M -> {px2 / 1e6:.2f} M  ({time.time() - t0:.1f} s)", flush=True)
        bad += (tr != tp) or bool(diff)
        if pos + 1 >= len(out):
            out.append(tr)
            if tr == tok.eos:
                break
    print("answer:", repr(tok.decode(out[len(ids):])))
    print("ALL IDENTICAL" if not bad else f"{bad} positions differ")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
