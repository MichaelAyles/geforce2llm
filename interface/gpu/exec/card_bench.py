#!/usr/bin/env python3
"""Card tests for the cost model, the planar matvec, the barrier schedule and the fast host path.
NEEDS THE CARD (Teensy link, POSTed GeForce2 MX). Nothing runs without --go.

  card_bench.py --go --fill              M13/M14+: fill and per-pass cost by pass type (chains of 400 passes, resident):
                                         copy RGBA, copy RGBA colour-masked to 1 byte (does the ROP read-modify-
                                         write?), the dot4 product pass into RGBA masked vs into B8 (the planar
                                         change, measured directly), I8_RECT -> B8 (planar tree level), 2-texture
                                         RGBA tree level, MAX blend; each also at 8x8 for the per-pass cost, and
                                         barrier none / rebind+ref / offset+ref (TEX_OFFSET re-sent only)
  card_bench.py --go --i8                does an I8_RECT texel reach G, R and A too, or only blue?
                                         (compiler_mz_planar's i8_direct needs all four)
  card_bench.py --go --host              link costs: a read round trip, a 1-dword burst, a queued write frame,
                                         stock vs fast sync for a 2-pass resident token
  card_bench.py --go --run stories|mz|mz-planar [--sched] [--fast] [--barrier-variant rebind+ref|offset+ref]
                [--check] [--tokens N]   generate with the card, ms/token and tok/s; --check runs SimCard in
                                         lockstep and stops at the first differing token id (as run.py --check)

Suggested order tomorrow (each line is independent; the card is brought up per invocation):
  1. --fill            (~1 min)  -> paste the table into costmodel.py's MEAS / Model defaults
  2. --i8 --host       (~1 min)
  3. --run stories --check --tokens 40                    baseline (stock classes, today's barriers)
  4. --run stories --sched --check --tokens 40            the barrier schedule (explicit rebind+ref)
  5. --run stories --sched --fast --check --tokens 120    + the fast host path
  6. --run mz --sched --fast --check --tokens 20
  7. --run mz-planar --sched --fast --check --tokens 40   the planar matvecs
  8. --run mz-planar --sched --fast --barrier-variant offset+ref --check --tokens 40
Each --run prints "all token ids identical" or the first position that differs (then: run_mz.py --bisect).
"""
import argparse
import os
import statistics
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "..", "host"))

SEG_END_ALL = 0x00D00000


def bring_up():
    import passes  # noqa: F401
    import nv11
    import teensy
    link = teensy.TeensyLink()
    if not link.enable(True) & 2:
        sys.exit("Teensy link would not enable")
    if link.stats()["delay"] > 64:
        link.set_delay(16)
    gpu = nv11.Nv11(teensy.TeensyAgp(link), log=lambda s: None)
    gpu.extend_push_dma(SEG_END_ALL - nv11.PUSH_VRAM)
    gpu.bring_up()
    gpu.init_3d()
    return link, gpu


class OffsetRefEmitter:
    """barrier variant: re-send only TEX_OFFSET of each bound unit (not the whole texture state), then REF_CNT"""
    @staticmethod
    def make():
        import nv11card
        import barrier_sched as B

        class E(B.ExplicitEmitter):
            def methods(self, p, env=None, resident=False):
                if B.is_barrier(p):
                    self.stats["barriers"] += 1
                    for u in (0, 1):
                        if isinstance(self.tex[u], dict):
                            self.tex[u] = dict(self.tex[u], offset=None)
                    return [(nv11card.nv11.M_REF_CNT, [self.ref_value()])]
                return nv11card.Emitter.methods(self, p, env, resident)
        return E()


# ---------------------------------------------------------------------------------------------------------------
def fill(gpu):
    import compiler as C
    import nv11
    import barrier_sched as B
    from passes import Target, Tex, Quad, Map, Pass, Programme, prod, ONE, T0
    from nv11card import ResidentNv11Card
    from costmodel import Model
    A, Bo, WT, XV = 0x200000, 0x280000, 0x300000, 0x3F0000     # ping, pong, "weights" (640 px x 512 rows), x row
    gpu.fb_write(WT, [0x80808080 ^ (i * 2654435761 & 0x3F3F3F3F) for i in range(640 * 512)])
    gpu.fb_write(XV, [0x80808080] * 640)
    gpu.fb_write(A, [0x80808080] * (640 * 64))
    gpu.fb_write(Bo, [0x80808080] * (640 * 64))
    rgba = lambda off: Target(off, 4 * 640, 640, 64)
    b8 = lambda off: Target(off, 640, 640, 64, "B8")
    trgba = lambda off: Tex(off, 4 * 640, 640, 64)
    ti8 = lambda off: Tex(off, 640, 640, 64, "I8_RECT")
    W = Tex(WT, 4 * 640, 640, 512)
    X = Tex(XV, 4 * 640, 640, 1)
    dot4 = C.prog_dot4(1)
    kinds = {
        "copy RGBA": lambda i, w, h, s, d: Pass("c", rgba(d), C.prog_copy(), [Quad(0, 0, w, h, Map())], (trgba(s), None)),
        "copy RGBA mask 1 byte": lambda i, w, h, s, d: Pass("m", rgba(d), C.prog_copy(), [Quad(0, 0, w, h, Map())],
                                                           (trgba(s), None), mask=1 << (i % 4)),
        "dot4 product RGBA mask": lambda i, w, h, s, d: Pass("p", rgba(d), dot4, [Quad(0, 0, w, h, Map(t0=(8 * i) % 448),
                                                                                  Map(t0=0.5, ty=0))], (W, X), mask=1 << (i % 4)),
        "dot4 product B8": lambda i, w, h, s, d: Pass("p8", b8(d), dot4, [Quad(0, 0, w, h, Map(t0=(8 * i) % 448),
                                                                           Map(t0=0.5, ty=0))], (W, X)),
        "I8 -> B8 tree level": lambda i, w, h, s, d: Pass("t8", b8(d), C.prog_pair("sum", "S8"),
                                                          [Quad(0, 0, w // 2, h, Map(), Map(s0=w // 2))], (ti8(s), ti8(s))),
        "RGBA tree level (2 tex)": lambda i, w, h, s, d: Pass("t", rgba(d), C.prog_pair("sum", "S8"),
                                                              [Quad(0, 0, w // 2, h, Map(), Map(s0=w // 2))], (trgba(s), trgba(s))),
        "copy RGBA MAX blend": lambda i, w, h, s, d: Pass("x", rgba(d), C.prog_copy(), [Quad(0, 0, w, h, Map())],
                                                          (trgba(s), None), blend="max"),
    }
    m = Model()
    print(f"{'pass':26s} {'size':>7s} {'barrier':>11s} {'us/pass':>8s} {'Mpix/s':>7s} {'model us':>8s}")
    for name, mk in kinds.items():
        for (w, h) in ((8, 8), (640, 64)):
            for mode in ("none", "rebind+ref", "offset+ref"):
                res = {}
                for n in (2, 402):
                    ps = []
                    for i in range(n):
                        s, d = (A, Bo) if i % 2 == 0 else (Bo, A)
                        ps.append(mk(i, w, h, s, d))
                        if mode != "none":
                            ps.append(B.BARRIER)
                    card = ResidentNv11Card(gpu, "none", seg_base=nv11.NOTIFY_VRAM + 0x1000, seg_end=SEG_END_ALL)
                    card.em = OffsetRefEmitter.make() if mode == "offset+ref" else B.ExplicitEmitter()
                    card.em.ref_value = lambda: gpu.ref
                    card.begin_program()
                    card.run_all(ps, {}, key=(name, w, n, mode))
                    ts = []
                    for _ in range(5):
                        t0 = time.perf_counter()
                        card.run_all(ps, {}, key=(name, w, n, mode))
                        ts.append(time.perf_counter() - t0)
                    res[n] = min(ts)
                per = (res[402] - res[2]) / 400
                px = ps[0].pixels({})
                fp = B.Footprints([{}])
                rd, wr, rmw = m.pass_bytes(ps[0], len(fp(ps[0])[0]), {})
                pred = (rd + wr + rmw) / m.bw * 1e6
                print(f"{name:26s} {w:3d}x{h:<3d} {mode:>11s} {per * 1e6:8.1f} {px / per / 1e6:7.1f} {pred:8.1f}",
                      flush=True)
    print("errors:", gpu.check_errors())


def i8(gpu):
    import compiler as C
    from passes import Target, Tex, Quad, Map, Pass
    from nv11card import Nv11Card
    SRC, DST = 0x200000, 0x280000
    vals = bytes((7 * i + 3) & 255 for i in range(64))
    gpu.fb_write(SRC, [int.from_bytes(vals[i:i + 4], "little") for i in range(0, 64, 4)])
    gpu.fb_write(DST, [0x11223344] * 64)
    card = Nv11Card(gpu, "none")
    card.begin_program()
    card.run_all([Pass("i8", Target(DST, 256, 64, 1), C.prog_copy(), [Quad(0, 0, 64, 1, Map(t0=0.5, ty=0))],
                       (Tex(SRC, 64, 64, 1, "I8_RECT"), None))], {})
    got = card.read_bytes(DST, 256)
    for c, nm in enumerate("BGRA"):
        same = sum(int(got[4 * i + c]) == vals[i] for i in range(64))
        print(f"I8_RECT -> channel {nm}: {same}/64 equal to the texel byte; first {list(got[c:32:4])[:6]}")
    print("i8_direct usable" if all(int(got[4 * i + c]) == vals[i] for i in range(64) for c in range(4))
          else "i8_direct NOT usable (keep the interleave passes)")


def host(gpu):
    import nv11
    import barrier_sched as B
    import compiler as C
    import fastcard
    from passes import Target, Tex, Quad, Map, Pass
    from nv11card import ResidentNv11Card
    N = 200
    t0 = time.perf_counter()
    for _ in range(N):
        gpu.rd(nv11.USER + nv11.USER_REF)
    t_rt = (time.perf_counter() - t0) / N
    t0 = time.perf_counter()
    for i in range(N):
        gpu.fb_write(0x200000 + 4 * i, [i])
    gpu.rd(nv11.USER + nv11.USER_REF)
    t_b = (time.perf_counter() - t0 - t_rt) / N
    t0 = time.perf_counter()
    for i in range(N):
        gpu.card.wr32(gpu.bar1 + 0x200000 + 4 * i, i)
    gpu.rd(nv11.USER + nv11.USER_REF)
    t_q = (time.perf_counter() - t0 - t_rt) / N
    print(f"read round trip {t_rt * 1e6:.0f} us, 1-dword burst {t_b * 1e6:.1f} us, queued write frame {t_q * 1e6:.1f} us")
    ps = [Pass(f"p{i}", Target(0x280000 if i % 2 == 0 else 0x200000, 2560, 640, 64), C.prog_copy(),
               [Quad(0, 0, 8, 8, Map())], (Tex(0x200000 if i % 2 == 0 else 0x280000, 2560, 640, 64), None))
          for i in range(2)]
    for nm, cls, kw in (("stock ResidentNv11Card", ResidentNv11Card, {}),
                        ("FastResidentCard python poll", fastcard.FastResidentCard, dict(teensy=False)),
                        ("FastResidentCard teensy poll", fastcard.FastResidentCard, dict(teensy=True))):
        card = cls(gpu, "rebind+ref", seg_base=nv11.NOTIFY_VRAM + 0x1000, seg_end=SEG_END_ALL)
        if kw.get("teensy"):
            card.poll_on_teensy = True
        card.begin_program()
        card.run_all(ps, {}, key=nm)
        ts = []
        for _ in range(50):
            t0 = time.perf_counter()
            card.run_all(ps, {}, key=nm)
            card.read32(0x280000)
            ts.append(time.perf_counter() - t0)
        print(f"{nm:32s} 2-pass token incl. id read: median {statistics.median(ts) * 1e3:.2f} ms, "
              f"min {min(ts) * 1e3:.2f} ms")
    print("errors:", gpu.check_errors())


def run_model(gpu, a):
    import numpy as np
    from compiler import pow2
    import barrier_sched as B
    import fastcard
    from run import Runner
    from simcard import SimCard
    from nv11card import ResidentNv11Card, PiecedNv11Card
    if a.run != "stories":
        from compiler_mz import SEG_BASE, SEG_END
        from compiler_mz_planar import build
        cfg, w, tok, gm, comp = build("q12" if a.run.startswith("q12") else "minueza",
                                      planar=a.run.endswith("planar"), wide=a.wide)
        comp.i8_direct = a.i8_direct
        ids = tok.chat(a.question)
        cls = fastcard.FastPiecedCard if a.fast else PiecedNv11Card
        card = cls(gpu, "rebind+ref", seg_base=SEG_BASE, seg_end=SEG_END)
    else:
        import calib
        from compiler import Compiler
        cfg, w, tok, gm = calib.calibrated()
        comp = Compiler(gm, cfg)
        ids = tok.encode(a.prompt)
        cls = fastcard.FastResidentCard if a.fast else ResidentNv11Card
        card = cls(gpu, "rebind+ref")
    if a.fast and a.teensy_poll:
        card.poll_on_teensy = True
    src = comp
    if a.sched:
        src = B.Scheduled(comp)
        B.explicit(card)
        if a.barrier_variant == "offset+ref":
            e = OffsetRefEmitter.make()
            e.ref_value = card.em.ref_value
            card.em = e
    runner = Runner(card, src, tok, key_by_tp=True)
    t0 = time.time()
    runner.load()
    print(f"loaded in {time.time() - t0:.1f} s", flush=True)
    ref = None
    if a.check:
        sim = SimCard()
        sim.i8_replicates = a.i8_direct
        ref = Runner(sim, comp, tok)
        ref.load()
        ref.reset()
    runner.reset()
    out = list(ids)
    times = []
    eos = getattr(tok, "eos", None)
    for pos in range(min(len(ids) - 1 + a.tokens, cfg.seq_len)):
        t1 = time.perf_counter()
        t = runner.step(out[pos], pos)
        times.append(time.perf_counter() - t1)
        if ref:
            ts = ref.step(out[pos], pos)
            print(f"pos {pos}: card {t} sim {ts} ({times[-1] * 1e3:.1f} ms)", flush=True)
            if t != ts:
                print(f"token ids differ at pos {pos}")
                return 1
        if pos + 1 >= len(out):
            out.append(t)
            if t == eos:
                break
    first_new = {pow2(p + 1) for p in range(len(times))}
    steady = times[1:] if len(times) > 1 else times
    print(f"{len(times)} positions: median {statistics.median(steady) * 1e3:.1f} ms/token, "
          f"{1 / statistics.median(steady):.1f} tok/s (first token of each Tp includes building its segments: "
          f"{len(first_new)} Tp values)")
    if ref:
        print("all token ids identical")
    errs = gpu.check_errors()
    print("errors latched:", errs)
    return 0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--go", action="store_true", help="really use the card")
    ap.add_argument("--fill", action="store_true")
    ap.add_argument("--i8", action="store_true")
    ap.add_argument("--host", action="store_true")
    ap.add_argument("--run", choices=["stories", "mz", "mz-planar", "q12", "q12-planar"])
    ap.add_argument("--wide", action="store_true", help="Minueza in the 1600 x 1200 layout")
    ap.add_argument("--sched", action="store_true")
    ap.add_argument("--fast", action="store_true")
    ap.add_argument("--teensy-poll", action="store_true", help="--fast: poll REF on the Teensy (one round trip)")
    ap.add_argument("--barrier-variant", default="rebind+ref", choices=["rebind+ref", "offset+ref"])
    ap.add_argument("--i8-direct", action="store_true", help="mz-planar: only if --i8 said usable")
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--tokens", type=int, default=40)
    ap.add_argument("--prompt", default="Once upon a time")
    ap.add_argument("--question", default="What is the capital of France?")
    a = ap.parse_args()
    if not a.go:
        sys.exit("card_bench.py talks to the card: add --go when the card is yours to use")
    global mz_calib
    if a.run and a.run != "stories":
        import mz_calib  # noqa: F401  (before anything imports exec/ref)
    link, gpu = bring_up()
    try:
        if a.fill:
            fill(gpu)
        if a.i8:
            i8(gpu)
        if a.host:
            host(gpu)
        if a.run:
            return run_model(gpu, a)
    finally:
        link.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
