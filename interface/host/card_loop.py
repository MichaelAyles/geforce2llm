#!/usr/bin/env python3
"""Run the LLM on the GeForce2 MX forever and stream it to the capture page's chat panel.

  card_loop.py [--tokens 120] [--pause 3] [--barrier rebind+ref] [--server http://127.0.0.1:8090]

stories260K through gpu/exec, resident mode (every multiply, sum, max, exp, rsqrt and argmax in the card's 3D engine; the
Teensy patches ~72 dwords per token and reads one dword back: the token id). It's a story model, not a Q&A
model, so the "questions" are story openings it continues. The display is pointed at the model's working set
(0xC00000, pitch 640, 8-bit, diverging palette): KV cache, products, reduction trees, vectors and logits, live.

A card fault (pushbuffer or PGRAPH error) is posted to the page, then the engine is brought up again, the model
reloaded, and the loop goes on with the next prompt.
"""
import argparse
import os
import itertools
import json
import sys
import time
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "gpu"))
sys.path.insert(0, str(HERE.parent / "gpu" / "exec"))

PROMPTS = [
    "Once upon a time", "Lily and Ben went to the park", "The little dog was sad because",
    "One day, a big red ball", "Tom wanted to fly like a bird", "The cat saw a fish in the water",
    "Mom said it was time for bed, but", "There was a tiny frog who", "The sun was hot, so the children",
    "A girl found a shiny key", "The old tree in the garden", "Sam had a new toy car",
]


def post(server, ev):
    req = urllib.request.Request(server + "/chat/event", data=json.dumps(ev).encode(),
                                 headers={"Content-Type": "application/json"}, method="POST")
    try:
        urllib.request.urlopen(req, timeout=5).read()
    except OSError as e:
        print(f"(chat server: {e})", file=sys.stderr)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tokens", type=int, default=120)
    ap.add_argument("--pause", type=float, default=3)
    ap.add_argument("--barrier", default="rebind+ref")
    ap.add_argument("--server", default=os.environ.get("GF2_CAPTURE", "http://127.0.0.1:8090"))
    ap.add_argument("--no-scanout", action="store_true")
    ap.add_argument("--stream", action="store_true", help="send every token's ~58k command dwords over the link "
                    "(5 tok/s) instead of keeping each command stream resident in VRAM and patching ~72 (60 tok/s)")
    a = ap.parse_args()

    import calib
    import nv11
    import scanout
    import teensy
    from compiler import Compiler, WS_BASE
    from nv11card import Nv11Card, ResidentNv11Card
    from run import Runner

    post(a.server, {"type": "info", "text": "loading stories260K onto the GeForce2 MX ..."})
    cfg, w, tok, gm = calib.calibrated()
    comp = Compiler(gm, cfg)
    link = teensy.TeensyLink()
    if not link.enable(True) & 2:
        sys.exit("Teensy link would not enable")
    agp = teensy.TeensyAgp(link)

    def bring_up():
        gpu = nv11.Nv11(agp, log=lambda s: None)
        if not a.stream:
            gpu.extend_push_dma(ResidentNv11Card.SEG_END - nv11.PUSH_VRAM)
        gpu.bring_up()
        gpu.init_3d()
        card = Nv11Card(gpu, a.barrier) if a.stream else ResidentNv11Card(gpu, a.barrier)
        runner = Runner(card, comp, tok, key_by_tp=not a.stream)
        nbytes, dt = runner.load()
        if not a.no_scanout:
            scanout.palette(agp, "diverging")
            scanout.set_pitch(agp, 640)
            scanout.set_start(agp, WS_BASE)
        return runner, nbytes, dt

    try:
        runner, nbytes, dt = bring_up()
        post(a.server, {"type": "info", "text": f"stories260K: {nbytes / 1e6:.2f} MB of weights, tables and palettes "
                                                f"in VRAM ({dt:.1f} s); the screen shows its working set at "
                                                f"{WS_BASE:#x}"})
        for prompt in itertools.cycle(PROMPTS):
            post(a.server, {"type": "q", "text": prompt})
            post(a.server, {"type": "tok", "text": prompt})
            t0, n = time.time(), 0
            try:
                ids = tok.encode(prompt)
                out = list(ids)
                runner.reset()
                for pos in range(min(len(ids) + a.tokens, cfg.seq_len)):
                    t = runner.step(out[pos], pos)
                    if pos + 1 >= len(out):
                        if t == 1:                       # BOS: the story is over
                            break
                        out.append(t)
                        n += 1
                        post(a.server, {"type": "tok", "text": tok.piece(out[pos], t).decode("utf-8", "replace")})
                dt = time.time() - t0
                post(a.server, {"type": "end", "text": f"stories260K on the GeForce2 MX: {n} tokens, {n / dt:.2f} tok/s"})
                print(f"{prompt}: {n} tokens, {dt:.1f} s", flush=True)
            except nv11.GpuError as e:
                msg = str(e)[:200]
                print(f"card fault: {msg}", flush=True)
                post(a.server, {"type": "end", "text": f"card fault after {n} tokens: {msg}; bringing the engine up again"})
                runner, _, _ = bring_up()
            time.sleep(a.pause)
    finally:
        link.close()


if __name__ == "__main__":
    main()
