#!/usr/bin/env python3
"""Minueza-32M-Chat (or --model q12 / q28) on the GeForce2 MX's 3D engine (compiler_mz.py, plan D), or on SimCard.

  run_mz.py --card [--question Q] [--tokens N]       answer greedily, print tok/s
  run_mz.py --card --check                           SimCard in lockstep: compare every token id
  run_mz.py --card --bisect POS                      positions < POS as usual, then position POS pass by pass
                                                     (streamed) against SimCard, reading back each pass's target
  run_mz.py --sim ...                                SimCard only
  run_mz.py --dry                                    sizes: passes, dwords, pixels, VRAM map

The card runs resident pieces (nv11card.PiecedNv11Card) unless --stream.
"""
import argparse
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "..", "host"))
import mz_calib  # noqa: E402  (first)
import numpy as np  # noqa: E402
from compiler_mz import MODELS, build, SEG_BASE, WS_BASE, VRAM_END  # noqa: E402
from run import Runner, pass_rows  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--sim", action="store_true")
    g.add_argument("--card", action="store_true")
    g.add_argument("--dry", action="store_true")
    ap.add_argument("--question", default="What is the capital of France?")
    ap.add_argument("--tokens", type=int, default=40)
    ap.add_argument("--cal-len", type=int, default=80)
    ap.add_argument("--barrier", default="rebind+ref")
    ap.add_argument("--stream", action="store_true")
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--check-ws", action="store_true")
    ap.add_argument("--bisect", type=int, default=None, metavar="POS")
    ap.add_argument("--model", default="minueza", choices=sorted(MODELS))
    ap.add_argument("--pitch", type=int, default=None, help="working-set pitch (default: the model's)")
    ap.add_argument("--temperature", type=float, default=0.0, help="> 0: Gumbel-max sampling on the card")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--wide", action="store_true", help="the 1600 x 1200 layout (pitch 1664, 1600 bytes a row)")
    a = ap.parse_args()
    cfg, w, tok, gm, comp = build(a.model, a.temperature, a.cal_len, a.wide,
                                  **({"pitch": a.pitch} if a.pitch else {}))
    PITCH = comp.pitch
    rng = np.random.default_rng(a.seed)
    if a.dry:
        from nv11card import DryCard
        comp.load_uploads()
        for pos in (0, 63, cfg.seq_len - 1):
            passes, _ = comp.compile(comp.tp(pos))
            env = {"token": 1, "pos": pos}
            print(f"pos {pos}: {len(passes)} passes, {sum(p.pixels(env) for p in passes)} pixels,",
                  DryCard(a.barrier).count(passes, env))
        for off, n, name in comp.vram_map()[:3]:
            print(f"{off:#09x} {n:9d} {name}")
        print(f"... const end {comp.mem.cur:#x}")
        # the resident command segments every Tp variant needs, built as PiecedNv11Card would (writes dropped)
        import nv11
        from nv11card import PiecedNv11Card

        class NoGpu:
            ref = 0

            def fb_write(self, off, words):
                pass
        pc = PiecedNv11Card(NoGpu(), a.barrier, seg_base=SEG_BASE, seg_end=VRAM_END)   # measured, not capped
        for Tp in comp.tps():
            for k, ps in comp.pieces(Tp):
                if k not in pc.resident:
                    pc.build(k, ps, {"token": 1, "pos": Tp - 1, "noise": 0}, lead_barrier=True)
        ups = comp.mem.uploads
        nconst = sum(len(u.data) for u in ups)
        print(f"working set {comp.ws_rows} rows x {comp.pitch} = {comp.ws_rows * comp.pitch} bytes; constants "
              f"{nconst} bytes in {len(ups)} uploads, {comp.mem.cur:#x}..{VRAM_END:#x} free "
              f"({VRAM_END - comp.mem.cur} bytes)")
        print(f"hole {nv11.PUSH_VRAM:#x}..{comp.seg_end:#x}: ring + notifier, resident segments {SEG_BASE:#x}.."
              f"{pc.next_seg:#x} ({pc.used()} bytes, {comp.seg_end - pc.next_seg} spare)")
        if pc.next_seg > comp.seg_end:
            print("RESIDENT SEGMENTS OVERFLOW the hole: raise the model's seg_end")
            return 1
        return 0
    link = None
    if a.sim:
        from simcard import SimCard
        card = SimCard()
        gpu = None
    else:
        import nv11
        import teensy
        from nv11card import Nv11Card, PiecedNv11Card
        link = teensy.TeensyLink()
        if not link.enable(True) & 2:
            sys.exit("Teensy link would not enable")
        d = link.stats()["delay"]
        if d > 64:          # seen once: 42354 cycles a nibble (1,400 dwords/s) after an aborted run
            print(f"link nibble delay was {d} cycles: back to the firmware default 16", file=sys.stderr)
            link.set_delay(16)
        gpu = nv11.Nv11(teensy.TeensyAgp(link), log=lambda s: None)
        gpu.extend_push_dma(comp.seg_end - nv11.PUSH_VRAM)
        gpu.bring_up()
        gpu.init_3d()
        card = Nv11Card(gpu, a.barrier) if a.stream else \
            PiecedNv11Card(gpu, a.barrier, seg_base=SEG_BASE, seg_end=comp.seg_end)
    runner = Runner(card, comp, tok, key_by_tp=not a.sim)
    try:
        t0 = time.time()
        nbytes, dt = runner.load()
        print(f"loaded {nbytes / 1e6:.2f} MB in {dt:.1f} s; working set {comp.ws_rows} rows at {WS_BASE:#x}",
              flush=True)
        ids = tok.chat(a.question)
        out = list(ids)
        runner.reset()
        ref = None
        if a.check or a.check_ws or a.bisect is not None:
            from simcard import SimCard
            ref = Runner(SimCard(), comp, tok)
            ref.load()
            ref.reset()
        last = a.bisect if a.bisect is not None else len(ids) - 1 + a.tokens
        times, n_ans = [], 0
        for pos in range(min(last, cfg.seq_len)):
            t1 = time.time()
            ex = {"noise": int(rng.integers(comp.noise_k))}
            t = runner.step(out[pos], pos, ex)
            times.append(time.time() - t1)
            if ref:
                ts = ref.step(out[pos], pos, ex)
                msg = f"pos {pos}: card {t} sim {ts}  ({times[-1] * 1e3:.0f} ms)"
                if a.check_ws:
                    nws = comp.ws_rows * PITCH
                    wc, ws_ = card.read_bytes(WS_BASE, nws), ref.card.read_bytes(WS_BASE, nws)
                    bad = np.nonzero(wc != ws_)[0]
                    msg += f", ws bytes differing {len(bad)}" + (f" first row {bad[0] // PITCH} byte "
                                                                  f"{bad[0] % PITCH}" if len(bad) else "")
                print(msg, flush=True)
                if t != ts and a.bisect is None:
                    print(f"token ids differ at pos {pos}: rerun with --bisect {pos}")
                    return 1
                t = ts
            if pos + 1 >= len(out):
                if t == tok.eos:
                    break
                out.append(t)
                n_ans += 1
                if not ref:
                    print(tok.decode(out[len(ids):]).replace("\n", " ")[-60:], end="\r", flush=True)
        print()
        print("answer:", repr(tok.decode(out[len(ids):])))
        if times:
            ts_ = np.array(times[1:] or times)
            print(f"{len(times)} positions, per token {ts_.mean() * 1e3:.0f} ms mean, {np.median(ts_) * 1e3:.0f} "
                  f"ms median: {1 / ts_.mean():.2f} tok/s" + (" (with SimCard in lockstep)" if ref else ""))
            if hasattr(card, "used"):
                print(f"resident segments: {card.used() / 1e6:.2f} MB")
        if a.bisect is not None:
            from nv11card import Nv11Card
            pos = a.bisect
            sc = Nv11Card(gpu, a.barrier) if gpu else card
            sc.begin_program()
            Tp = comp.tp(pos)
            passes, _ = comp.compile(Tp)
            env = {"token": out[pos], "pos": pos}
            card.upload(comp.token_uploads(out[pos]))
            ref.card.upload(comp.token_uploads(out[pos]))
            for i, p in enumerate(passes):
                sc.run_all([p], env)
                ref.card.run(p, env)
                for off, nb in pass_rows(p, env):
                    c, s_ = card.read_bytes(off, nb), ref.card.read_bytes(off, nb)
                    if not np.array_equal(c, s_):
                        k = int(np.nonzero(c != s_)[0][0])
                        print(f"pass {i} ({p.name}) differs at {off:#x}+{k}: card {c[k:k + 16].tolist()} "
                              f"sim {s_[k:k + 16].tolist()}")
                        return 1
            print(f"all {len(passes)} passes of position {pos} identical")
        if gpu:
            errs = gpu.check_errors()
            if errs:
                print("errors latched: " + "; ".join(errs))
    finally:
        if link:
            link.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
