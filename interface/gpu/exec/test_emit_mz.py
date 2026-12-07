#!/usr/bin/env python3
"""test_emit.py for Minueza: the pieced resident command stream (PiecedNv11Card: common pieces shared by every Tp,
per-Tp attention pieces, chained by patched JUMPs) decoded by test_emit's fake NV11 and executed on a SimCard must
reproduce the direct SimCard run of the passes: the token ids and the whole working set, every token.

  python3 test_emit_mz.py [--tokens 6] [--cal-len 80] [--stream]
"""
import argparse
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import mz_calib  # noqa: E402  (first)
import numpy as np  # noqa: E402
from compiler import pow2  # noqa: E402
from compiler_mz import MzCompiler, SEG_BASE, SEG_END, PITCH, WS_BASE  # noqa: E402
from simcard import SimCard  # noqa: E402
from nv11card import Nv11Card, PiecedNv11Card  # noqa: E402
from test_emit import FakeGpu  # noqa: E402
from run import Runner  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokens", type=int, default=6)
    ap.add_argument("--cal-len", type=int, default=80)
    ap.add_argument("--stream", action="store_true")
    ap.add_argument("--question", default="What is the capital of France?")
    a = ap.parse_args()
    cfg, w, tok, gm = mz_calib.calibrated(cal_len=a.cal_len)
    comp = MzCompiler(gm, cfg)
    ref = Runner(SimCard(), comp, tok)
    ref.load()
    fake = FakeGpu(SimCard())
    card = Nv11Card(fake, "rebind+ref") if a.stream else \
        PiecedNv11Card(fake, "rebind+ref", seg_base=SEG_BASE, seg_end=SEG_END)
    via = Runner(card, comp, tok, key_by_tp=not a.stream)
    via.load()
    ids = tok.chat(a.question)
    out = list(ids)
    ref.reset()
    via.reset()
    ok = True
    nws = comp.ws_rows * PITCH
    for pos in range(len(ids) - 1 + a.tokens):
        tr = ref.step(out[pos], pos)
        tv = via.step(out[pos], pos)
        same = np.array_equal(ref.card.read_bytes(WS_BASE, nws), fake.card.read_bytes(WS_BASE, nws))
        if tr != tv or not same:
            ok = False
            print(f"pos {pos}: token {tr} vs {tv}, working set identical: {same}", flush=True)
        if pos + 1 >= len(out):
            out.append(tr)
    used = card.used() if hasattr(card, "used") else 0
    print(f"{pos + 1} positions, {'stream' if a.stream else 'pieced resident'} mode: decoded method stream "
          f"{'reproduces' if ok else 'DIFFERS FROM'} the direct SimCard run; segments {used / 1e6:.2f} MB")
    print("answer:", repr(tok.decode(out[len(ids):])))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
