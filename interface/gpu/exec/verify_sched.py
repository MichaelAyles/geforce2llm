#!/usr/bin/env python3
"""The barrier schedule (barrier_sched.py) proven on SimCard: the scheduled pass lists (reordered, explicit
Barrier markers) run on a SimCard with the stale-texture-cache check on (any fetch of a byte written since the last
barrier raises StaleRead), beside a plain SimCard running the compiler's original order. Every token id and the
whole working set must be identical after every token.

  python3 verify_sched.py --model stories [--tokens 40] [--granule 1] [--in-order]
  python3 verify_sched.py --model mz [--tokens 12]
  python3 verify_sched.py --model stories --negative     the detector must fire when barriers are dropped
  python3 verify_sched.py --model mz --counts           barrier counts per Tp: every gap / today / exact / scheduled
  python3 verify_sched.py --model mz --all-tp            every Tp bucket at its last position, from a random KV cache

--model mz needs the venv with `tokenizers` (interface/.venv/bin/python).
"""
import argparse
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)


def load(model, wide=False):
    if model != "stories":
        import mz_calib  # noqa: F401
        from compiler_mz import WS_BASE
        from compiler_mz_planar import build
        cfg, w, tok, gm, comp = build("q12" if model.startswith("q12") else "minueza",
                                      planar=model.endswith("planar"), wide=wide)
        ids = tok.chat("What is the capital of France?")
        return comp, tok, ids, WS_BASE, comp.ws_rows * comp.pitch
    import calib
    from compiler import Compiler, WS_BASE, WS_PITCH, WS_ROWS
    cfg, w, tok, gm = calib.calibrated()
    comp = Compiler(gm, cfg)
    return comp, tok, tok.encode("Once upon a time"), WS_BASE, WS_PITCH * WS_ROWS


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["stories", "mz", "mz-planar", "q12", "q12-planar"], default="stories")
    ap.add_argument("--wide", action="store_true")
    ap.add_argument("--tokens", type=int, default=40)
    ap.add_argument("--granule", type=int, default=1)
    ap.add_argument("--in-order", action="store_true", help="exact barriers, original order (no reordering)")
    ap.add_argument("--negative", action="store_true")
    ap.add_argument("--all-tp", action="store_true")
    ap.add_argument("--counts", action="store_true", help="barrier counts per Tp (no simulation)")
    a = ap.parse_args()
    if a.model != "stories":
        import mz_calib  # noqa: F401  (first: the simulator's gpu_model)
    import numpy as np
    from compiler import pow2
    from simcard import SimCard, StaleRead
    import barrier_sched as B
    from run import Runner
    comp, tok, ids, wsb, wsn = load(a.model, a.wide)
    sc = B.Scheduled(comp, granule=a.granule, reorder=not a.in_order)
    ref = Runner(SimCard(), comp, tok)
    chk = Runner(SimCard(cache_check=True, granule=a.granule), sc, tok)
    ref.load()
    chk.load()
    if a.counts:
        comp.load_uploads()
        print(f"{a.model}: barriers per token (granule {a.granule})")
        for Tp in [1 << i for i in range(int(np.log2(comp.cfg.seq_len)) + 1)]:
            r = B.barrier_counts(comp, Tp, a.granule)
            print(f"Tp {Tp:4d}: " + ", ".join(f"{k} {v}" for k, v in r.items()), flush=True)
        return 0
    if a.negative:
        # drop every barrier but the leading one: the first dependent read must be caught
        Tp = 1
        lst = sc.compile(Tp)[0] if not hasattr(comp, "pieces") else [p for _, ps in sc.pieces(Tp) for p in ps]
        lst = [lst[0]] + [p for p in lst[1:] if not B.is_barrier(p)]
        chk.reset()
        if hasattr(comp, "token_uploads"):
            chk.card.upload(comp.token_uploads(ids[0]))
        try:
            chk.card.run_all(lst, {"token": ids[0], "pos": 0, "noise": 0})
        except StaleRead as e:
            print("detector fired as it must:", e)
            return 0
        print("FAIL: no StaleRead without barriers")
        return 1
    if a.all_tp:
        rng = np.random.default_rng(0)
        bad = 0
        for Tp in [1 << i for i in range(int(np.log2(comp.cfg.seq_len)) + 1)]:
            pos = Tp - 1
            ref.reset()
            chk.reset()
            caches = comp.reset_uploads()
            for u in caches:                 # a random (S8-ish) KV cache, the same on both cards
                d = rng.integers(96, 160, len(u.data), dtype=np.uint8).tobytes()
                ref.card.write_bytes(u.offset, d)
                chk.card.write_bytes(u.offset, d)
            t0 = time.time()
            tr = ref.step(5, pos)
            tc = chk.step(5, pos)
            same = np.array_equal(ref.card.read_bytes(wsb, wsn), chk.card.read_bytes(wsb, wsn))
            nb = sum(B.n_barriers(ps) for _, ps in sc.pieces(Tp)) if hasattr(comp, "pieces") \
                else B.n_barriers(sc.compile(Tp)[0])
            print(f"Tp {Tp:4d} pos {pos:4d}: token ref {tr} sched {tc}, working set identical {same}, "
                  f"barriers {nb}  ({time.time() - t0:.1f} s)", flush=True)
            bad += (tr != tc) or not same
        print("ALL OK" if not bad else f"{bad} FAILURES")
        return 1 if bad else 0
    ref.reset()
    chk.reset()
    out = list(ids)
    nbad = 0
    eos = getattr(tok, "eos", None)
    for pos in range(min(len(ids) - 1 + a.tokens, comp.cfg.seq_len)):
        t0 = time.time()
        tr = ref.step(out[pos], pos)
        tc = chk.step(out[pos], pos)
        same = np.array_equal(ref.card.read_bytes(wsb, wsn), chk.card.read_bytes(wsb, wsn))
        nbad += (tr != tc) or not same
        print(f"pos {pos:3d} Tp {pow2(pos + 1):3d}: ref {tr} sched {tc} ws identical {same} "
              f"({time.time() - t0:.1f} s)", flush=True)
        if pos + 1 >= len(out):
            out.append(tr)
            if tr == eos:
                break
    print("generated:", repr(tok.decode(out[len(ids):]) if hasattr(tok, "decode") else out[len(ids):]))
    print(f"barriers seen by the checked SimCard: {chk.card.stats['barriers']}, passes {chk.card.stats['passes']}")
    print("ALL IDENTICAL, no stale read" if nbad == 0 else f"{nbad} positions differ")
    return 1 if nbad else 0


if __name__ == "__main__":
    sys.exit(main())
