#!/usr/bin/env python3
"""Minueza-32M-Chat (or --model q12) through SimCard (compiler_mz's passes, executed per pixel) beside the simulator's own forward
pass (gpu/sim/gpu_model.py, calibrated by mz_calib.py): the generated tokens and every recorded intermediate site
must agree bit for bit.

  python3 verify_mz.py [--model minueza|q12] [--pitch 1600] [--tokens 40] [--question "What is the capital of France?"] [--quiet]

The prompt is the chat template of the question; generation is greedy.
"""
import argparse
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import mz_calib  # noqa: E402  (first: the simulator's gpu_model)
import numpy as np  # noqa: E402
from compiler import pow2  # noqa: E402
from compiler_mz import MODELS, build  # noqa: E402
from simcard import SimCard  # noqa: E402
from verify import run_with_sites  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokens", type=int, default=40)
    ap.add_argument("--question", default="What is the capital of France?")
    ap.add_argument("--start", type=int, default=0, help="check sites from this position on (earlier: tokens only)")
    ap.add_argument("--quiet", action="store_true")
    ap.add_argument("--cal-len", type=int, default=80, help="the calibration (mz_calib cache key)")
    ap.add_argument("--model", default="minueza", choices=sorted(MODELS))
    ap.add_argument("--pitch", type=int, default=None, help="working-set pitch (default: the model's)")
    ap.add_argument("--wide", action="store_true", help="the 1600 x 1200 layout (pitch 1664, 1600 bytes a row)")
    a = ap.parse_args()
    t0 = time.time()
    cfg, w, tok, gm, comp = build(a.model, cal_len=a.cal_len, wide=a.wide, **({"pitch": a.pitch} if a.pitch else {}))
    hw = gm.hw
    card = SimCard()
    ups = comp.load_uploads()
    card.upload(ups)
    print(f"compiled {int(np.log2(cfg.seq_len)) + 1} Tp variants, {sum(len(u.data) for u in ups) / 1e6:.2f} MB "
          f"uploaded in {time.time() - t0:.1f} s; working set {comp.ws_rows} rows; const end {comp.mem.cur:#x}")
    ids = tok.chat(a.question)
    gm.reset()
    card.upload(comp.reset_uploads())
    out_g, out_c = list(ids), list(ids)
    nsite = nbad = 0
    worst = {}
    tg = tc = 0.0
    for pos in range(len(ids) - 1 + a.tokens):
        tokg, tokc = out_g[pos], out_c[pos]
        Rg = {}
        t1 = time.time()
        gm.forward(tokg, pos, Rg)
        t2 = time.time()
        passes, sites = comp.compile(pow2(pos + 1))
        env = {"token": tokc, "pos": pos}
        card.upload(comp.token_uploads(tokc))
        if pos >= a.start:
            Rc = run_with_sites(card, comp, passes, sites, env, hw, pos + 1)
        else:
            card.run_all(passes, env)
            Rc = {"argmax": card.read32(comp.result_addr) & 0xFFFF}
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
            print(f"pos {pos}: {len(bad)} sites differ: {bad[:6]}", flush=True)
        if not a.quiet and pos % 10 == 0:
            print(f"pos {pos:4d}  Tp {pow2(pos + 1):3d}  passes {len(passes)}  gm {t2 - t1:.2f} s  "
                  f"simcard {t3 - t2:.2f} s", flush=True)
        if out_g[-1] == tok.eos and pos + 1 >= len(ids):
            break
    same = out_g == out_c
    print(f"\n{pos + 1} positions: tokens identical: {same}; sites compared {nsite}, differing {nbad}")
    if worst:
        print("worst differences:", worst)
    print("gpu_model:", repr(tok.decode(out_g[len(ids):])))
    print("SimCard:  ", repr(tok.decode(out_c[len(ids):])))
    print(f"time: gpu_model {tg:.1f} s, SimCard {tc:.1f} s")
    return 0 if same and nbad == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
