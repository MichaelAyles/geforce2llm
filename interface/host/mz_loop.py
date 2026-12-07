#!/usr/bin/env python3
"""Minueza-32M-Chat on the GeForce2 MX, forever: ask it the questions of ask_loop.py and stream the answers to the
capture page's chat panel.

  mz_loop.py [--max 80] [--pause 3] [--barrier rebind+ref] [--server http://127.0.0.1:8090] [--sim] [--check]

Every multiply, sum, max, exp, rsqrt and argmax of the 32M-parameter chat model runs in the card's 3D engine
(gpu/exec/compiler_mz.py, plan D: all weights 8-bit in VRAM, 24 MB). Per token the host writes the token's
312-byte embedding row, patches the token-dependent dwords of the resident command stream, kicks, and reads one
dword back: the next token id. Prompts use the model's ChatML template; an answer ends at <|im_end|>, --max tokens
or the 256-token context.

The display is pointed at the working set (VRAM 0, pitch 640, 8-bit, diverging palette: 128 = black): vectors,
attention rows, logits, the product/reduction zone, then the KV cache below the screen.

  --sim     the same passes on SimCard (no hardware; slow): checks the loop end to end
  --check   card and SimCard in lockstep on the first question; stops at the first differing token id
"""
import argparse
import itertools
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "gpu"))
sys.path.insert(0, str(HERE.parent / "gpu" / "exec"))

import mz_calib  # noqa: E402  (first: the simulator's gpu_model)
from ask_loop import QUESTIONS, post  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--max", type=int, default=80)
    ap.add_argument("--pause", type=float, default=3)
    ap.add_argument("--barrier", default="rebind+ref")
    ap.add_argument("--server", default="http://127.0.0.1:8090")
    ap.add_argument("--no-scanout", action="store_true")
    ap.add_argument("--sim", action="store_true")
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--once", action="store_true", help="each question once, then exit")
    a = ap.parse_args()

    from compiler_mz import MzCompiler, SEG_BASE, SEG_END
    from run import Runner

    post(a.server, {"type": "info", "text": "loading Minueza-32M-Chat onto the GeForce2 MX ..."})
    cfg, w, tok, gm = mz_calib.calibrated()
    comp = MzCompiler(gm, cfg)
    link = agp = None

    def bring_up():
        if a.sim:
            from simcard import SimCard
            runner = Runner(SimCard(), comp, tok)
            nbytes, dt = runner.load()
            return runner, nbytes, dt
        import nv11
        import scanout
        from nv11card import PiecedNv11Card
        gpu = nv11.Nv11(agp, log=lambda s: None)
        gpu.extend_push_dma(SEG_END - nv11.PUSH_VRAM)
        gpu.bring_up()
        gpu.init_3d()
        card = PiecedNv11Card(gpu, a.barrier, seg_base=SEG_BASE, seg_end=SEG_END)
        runner = Runner(card, comp, tok, key_by_tp=True)
        nbytes, dt = runner.load()
        if not a.no_scanout:
            scanout.palette(agp, "diverging")
            scanout.set_pitch(agp, 640)
            scanout.set_start(agp, 0)
        return runner, nbytes, dt

    if not a.sim:
        import teensy
        link = teensy.TeensyLink()
        if not link.enable(True) & 2:
            sys.exit("Teensy link would not enable")
        d = link.stats()["delay"]
        if d > 64:          # seen once: 42354 cycles a nibble (1,400 dwords/s) after an aborted run
            print(f"link nibble delay was {d} cycles: back to the firmware default 16", file=sys.stderr)
            link.set_delay(16)
        agp = teensy.TeensyAgp(link)
    try:
        import nv11
        GpuError = nv11.GpuError
        runner, nbytes, dt = bring_up()
        where = "the simulated card" if a.sim else "the GeForce2 MX"
        print(f"loaded {nbytes / 1e6:.1f} MB in {dt:.1f} s", flush=True)
        post(a.server, {"type": "info", "text": f"Minueza-32M-Chat: {nbytes / 1e6:.1f} MB of weights, tables and "
                                                f"palettes in VRAM ({dt:.0f} s); the screen shows its working set"})
        ref = None
        if a.check:
            from simcard import SimCard
            from run import Runner as R_
            ref = R_(SimCard(), comp, tok)
            ref.load()
        for q in (QUESTIONS if a.once else itertools.cycle(QUESTIONS)):
            post(a.server, {"type": "q", "text": q})
            ids = tok.chat(q)
            out, shown, n = list(ids), "", 0
            t0 = time.time()
            try:
                runner.reset()
                if ref:
                    ref.reset()
                for pos in range(min(len(ids) + a.max, cfg.seq_len) - 1):
                    t = runner.step(out[pos], pos)
                    if ref:
                        ts = ref.step(out[pos], pos)
                        print(f"pos {pos}: card {t} sim {ts}", flush=True)
                        if ts != t:
                            print("token ids differ", flush=True)
                            return 1
                    if pos + 1 >= len(out):
                        if t == tok.eos:
                            break
                        out.append(t)
                        n += 1
                        text = tok.decode(out[len(ids):])
                        if len(text) > len(shown) and not text.endswith("�"):
                            post(a.server, {"type": "tok", "text": text[len(shown):]})
                            shown = text
                dt = time.time() - t0
                post(a.server, {"type": "end", "text": f"Minueza-32M-Chat on {where}: {n} tokens, "
                                                       f"{n / dt:.2f} tok/s"})
                print(f"{q} -> {shown!r}  ({n} tokens, {dt:.1f} s, {n / dt:.2f} tok/s)", flush=True)
            except GpuError as e:
                msg = str(e)[:200]
                print(f"card fault: {msg}", flush=True)
                post(a.server, {"type": "end", "text": f"card fault after {n} tokens: {msg}; bringing the engine "
                                                       f"up again"})
                runner, _, _ = bring_up()
            if ref:
                print("check: every token id identical", flush=True)
                return 0
            time.sleep(a.pause)
    finally:
        if link:
            link.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
