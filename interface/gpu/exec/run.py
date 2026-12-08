#!/usr/bin/env python3
"""Generate text with stories260K on the GeForce2 MX's 3D engine, or on the simulated card.

  run.py --sim  [--prompt TEXT] [--tokens N]          SimCard: the same passes, executed per pixel in numpy
  run.py --card [--resident] [--barrier none|nop|ref] the card, over the Teensy link (interface/host/teensy.py)
  run.py --dry                                        print what one token sends, touch nothing
  run.py --card --check                               also run SimCard in lockstep: compare every token id
                                                      (and with --check-ws the whole 300 KB working set)
  run.py --card --bisect POS                          run the tokens up to POS normally, then position POS
                                                      pass by pass against SimCard, reading back each pass's
                                                      target rectangle: stops at the first pass that differs

The model is loaded into VRAM once (weights, tables, palettes, the working set's initial state: bursts), then
every token is: [patch the token-dependent dwords] -> kick -> wait -> read one dword (the token id). The host
does no arithmetic on activations. Tokens are printed as they arrive; generate() takes an on_token callback
(piece, token_id, pos) so a web page can stream them.

VRAM: the working set (KV cache, activations, scratch, logits, result) is 640 x 480 bytes at 0xC00000 with a
pitch of 640, so an 8-bit 640x480 scanout started at 0xC00000 shows the computation raw. Weights etc. follow.
"""
import argparse
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "..", "host"))
import calib  # noqa: E402
from compiler import Compiler, pow2, WS_BASE  # noqa: E402


class Runner:
    def __init__(self, card, comp, tok, key_by_tp=False):
        self.card, self.comp, self.tok = card, comp, tok
        self.key_by_tp = key_by_tp

    def load(self):
        t0 = time.time()
        ups = self.comp.load_uploads()
        self.card.upload(ups)
        return sum(len(u.data) for u in ups), time.time() - t0

    def reset(self):
        self.card.upload(self.comp.reset_uploads())

    def step(self, token, pos, extra=None):
        """extra: more env values, e.g. {"noise": k} (compiler_mz sampling: the noise window)"""
        Tp = self.comp.tp(pos) if hasattr(self.comp, "tp") else pow2(pos + 1)
        passes, _ = self.comp.compile(Tp)
        env = {"token": token, "pos": pos, **(extra or {})}
        if hasattr(self.comp, "token_uploads"):          # plan D: the host writes the embedding row
            self.card.upload(self.comp.token_uploads(token))
        if hasattr(self.card, "run_pieces") and hasattr(self.comp, "pieces"):
            self.card.run_pieces(self.comp.pieces(Tp), env)
        elif self.key_by_tp:
            self.card.run_all(passes, env, key=Tp)
        else:
            self.card.run_all(passes, env)
        return self.card.read32(self.comp.result_addr) & 0xFFFF

    def generate(self, prompt, n, on_token=None):
        ids = self.tok.encode(prompt)
        out = list(ids)
        self.reset()
        for pos in range(min(n, self.comp.cfg.seq_len)):
            t = self.step(out[pos], pos)
            if pos + 1 >= len(out):
                out.append(t)
                if on_token:
                    on_token(self.tok.piece(out[pos], t).decode("utf-8", "replace"), t, pos)
        return out


def pass_rows(p, env):
    """(offset, nbytes) of every target row a pass writes"""
    from passes import val
    tg = p.target
    off = val(tg.offset, env)
    cpp = 1 if tg.fmt == "B8" else 4
    out = []
    for q in p.quads:
        x0, y0, x1, y1 = (int(val(v, env)) for v in (q.x0, q.y0, q.x1, q.y1))
        for y in range(y0, y1):
            out.append((off + y * tg.pitch + x0 * cpp, (x1 - x0) * cpp))
    return out


def lockstep(runner, comp, tok, a):
    """hardware bring-up: the card and SimCard side by side"""
    import numpy as np
    from simcard import SimCard
    from compiler import WS_PITCH, WS_ROWS
    sim = SimCard()
    sim.upload(comp.load_uploads())
    ref = Runner(sim, comp, tok)
    ids = tok.encode(a.prompt)
    out = list(ids)
    runner.reset()
    ref.reset()
    last = a.bisect if a.bisect is not None else a.tokens
    for pos in range(last):
        tc = runner.step(out[pos], pos)
        ts = ref.step(out[pos], pos)
        msg = f"pos {pos}: card {tc} sim {ts}"
        if a.check_ws:
            wc = runner.card.read_bytes(WS_BASE, WS_PITCH * WS_ROWS)
            ws = sim.read_bytes(WS_BASE, WS_PITCH * WS_ROWS)
            bad = np.nonzero(wc != ws)[0]
            msg += f", working-set bytes differing: {len(bad)}" + (f" (first at row {bad[0] // WS_PITCH}, byte "
                                                                   f"{bad[0] % WS_PITCH})" if len(bad) else "")
        print(msg, flush=True)
        if tc != ts and a.bisect is None:
            print("token ids differ: rerun with --bisect", pos)
            return 1
        if pos + 1 >= len(out):
            out.append(ts)
    if a.bisect is None:
        print("all token ids identical")
        return 0
    pos = a.bisect
    passes, _ = comp.compile(pow2(pos + 1))
    env = {"token": out[pos], "pos": pos}
    for i, p in enumerate(passes):
        runner.card.run_all([p], env)
        sim.run(p, env)
        for off, n in pass_rows(p, env):
            c, s_ = runner.card.read_bytes(off, n), sim.read_bytes(off, n)
            if not np.array_equal(c, s_):
                print(f"pass {i} ({p.name}) differs at {off:#x}: card {c[:16].tolist()} sim {s_[:16].tolist()}")
                return 1
    print(f"all {len(passes)} passes of position {pos} identical")
    return 0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--sim", action="store_true")
    g.add_argument("--card", action="store_true")
    g.add_argument("--dry", action="store_true")
    ap.add_argument("--prompt", default="Once upon a time")
    ap.add_argument("--tokens", type=int, default=100)
    ap.add_argument("--resident", action="store_true", help="card: keep each Tp's command stream in VRAM")
    ap.add_argument("--barrier", default="none", choices=["none", "nop", "ref", "rebind", "rebind+ref", "rebind+nop"])
    ap.add_argument("--check", action="store_true", help="card: compare with SimCard every token")
    ap.add_argument("--check-ws", action="store_true", help="card: and the whole working set (slow reads)")
    ap.add_argument("--bisect", type=int, default=None, metavar="POS")
    a = ap.parse_args()
    cfg, w, tok, gm = calib.calibrated()
    comp = Compiler(gm, cfg)
    if a.dry:
        from nv11card import DryCard
        comp.load_uploads()
        for pos in (0, 63, 511):
            passes, _ = comp.compile(pow2(pos + 1))
            print(f"pos {pos}: {len(passes)} passes,", DryCard(a.barrier).count(passes, {"token": 1, "pos": pos}))
        return 0
    link = None
    if a.sim:
        from simcard import SimCard
        card = SimCard()
        runner = Runner(card, comp, tok)
    else:
        import nv11
        import teensy
        from nv11card import Nv11Card, ResidentNv11Card
        link = teensy.TeensyLink()
        if not link.enable(True) & 2:
            sys.exit("Teensy link would not enable")
        gpu = nv11.Nv11(teensy.TeensyAgp(link), log=lambda s: None)
        if a.resident:
            gpu.extend_push_dma(ResidentNv11Card.SEG_END - nv11.PUSH_VRAM)
        gpu.bring_up()
        gpu.init_3d()
        card = ResidentNv11Card(gpu, a.barrier) if a.resident else Nv11Card(gpu, a.barrier)
        runner = Runner(card, comp, tok, key_by_tp=a.resident)
    try:
        nbytes, dt = runner.load()
        if a.card and (a.check or a.check_ws or a.bisect is not None):
            return lockstep(runner, comp, tok, a)
        print(f"loaded {nbytes / 1e6:.2f} MB in {dt:.1f} s; working set at {WS_BASE:#x}, pitch 640, "
              f"{comp.ws_rows} rows", file=sys.stderr)
        print(a.prompt, end="", flush=True)
        t0 = time.time()
        cnt = [0]

        def show(piece, t, pos):
            cnt[0] += 1
            print(piece, end="", flush=True)
        runner.generate(a.prompt, a.tokens, show)
        dt = time.time() - t0
        print(f"\n[{cnt[0]} tokens generated, {a.tokens} positions in {dt:.1f} s: {a.tokens / dt:.2f} tok/s]",
              file=sys.stderr)
        if not a.sim:
            errs = card.gpu.check_errors()
            if errs:
                print("errors latched: " + "; ".join(errs), file=sys.stderr)
    finally:
        if link:
            link.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
