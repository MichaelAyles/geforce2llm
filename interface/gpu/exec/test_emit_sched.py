#!/usr/bin/env python3
"""End to end, offline: the barrier schedule as the card would receive it. The scheduled pass lists go through
ExplicitEmitter into a resident command stream (ResidentNv11Card for stories260K, PiecedNv11Card for Minueza,
optionally the Fast* host classes), test_emit's fake NV11 decodes the methods and executes them on a SimCard
whose texture-cache check is on; REF_CNT is the barrier (ExplicitEmitter always re-sends the texture state before
it). Every token id and the whole working set must equal a plain SimCard running the compiler's original order.

  python3 test_emit_sched.py --model stories [--tokens 20] [--fast]
  interface/.venv/bin/python test_emit_sched.py --model mz|mz-planar [--tokens 4] [--fast]
"""
import argparse
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["stories", "mz", "mz-planar"], default="stories")
    ap.add_argument("--tokens", type=int, default=20)
    ap.add_argument("--fast", action="store_true", help="FastResidentCard / FastPiecedCard")
    ap.add_argument("--granule", type=int, default=1)
    a = ap.parse_args()
    if a.model.startswith("mz"):
        import mz_calib  # noqa: F401  (first)
    import numpy as np
    import passes  # noqa: F401  (puts gpu/ on the path for nv11)
    import nv11
    from simcard import SimCard
    from test_emit import FakeGpu
    from run import Runner
    import barrier_sched as B
    import fastcard
    from nv11card import ResidentNv11Card, PiecedNv11Card

    class CheckedFake(FakeGpu):
        def method(self, m, d):
            if m == nv11.M_REF_CNT:
                self.card.barrier()
            return super().method(m, d)

    if a.model.startswith("mz"):
        from compiler_mz import MzCompiler, SEG_BASE, SEG_END, PITCH, WS_BASE
        from compiler_mz_planar import PlanarMzCompiler
        cfg, w, tok, gm = mz_calib.calibrated()
        comp = (PlanarMzCompiler if a.model == "mz-planar" else MzCompiler)(gm, cfg)
        ids = tok.chat("What is the capital of France?")
        nws = comp.ws_rows * PITCH
    else:
        import calib
        from compiler import Compiler, WS_BASE, WS_PITCH, WS_ROWS
        cfg, w, tok, gm = calib.calibrated()
        comp = Compiler(gm, cfg)
        ids = tok.encode("Once upon a time")
        nws = WS_PITCH * WS_ROWS
    sc = B.Scheduled(comp, granule=a.granule)
    ref = Runner(SimCard(), comp, tok)
    fake = CheckedFake(SimCard(cache_check=True, granule=a.granule))
    if a.model.startswith("mz"):
        cls = fastcard.FastPiecedCard if a.fast else PiecedNv11Card
        card = cls(fake, "none", seg_base=SEG_BASE, seg_end=SEG_END)
    else:
        cls = fastcard.FastResidentCard if a.fast else ResidentNv11Card
        card = cls(fake, "none")
    B.explicit(card)
    via = Runner(card, sc, tok, key_by_tp=True)
    ref.load()
    via.load()
    ref.reset()
    via.reset()
    out = list(ids)
    ok = True
    for pos in range(min(len(ids) - 1 + a.tokens, cfg.seq_len)):
        tr = ref.step(out[pos], pos)
        tv = via.step(out[pos], pos)
        same = np.array_equal(ref.card.read_bytes(WS_BASE, nws), fake.card.read_bytes(WS_BASE, nws))
        print(f"pos {pos}: token {tr} vs {tv}, working set identical: {same}", flush=True)
        ok &= tr == tv and same
        if pos + 1 >= len(out):
            out.append(tr)
    print(f"barriers executed (REF_CNT) {fake.card.stats['barriers']}, draws {fake.draws}")
    print(("emitted schedule reproduces the original order, no stale read" if ok else "DIFFERS"))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
