#!/usr/bin/env python3
"""A chat model on the GeForce2 MX, forever: ask it the questions of ask_loop.py and stream the answers to the
capture page's chat panel.

  mz_loop.py [--model minueza|q12|q28] [--temperature 0.7] [--max 80] [--pause 3] [--barrier rebind+ref]
             [--server http://127.0.0.1:8090] [--sim] [--check]

  --model minueza   Minueza-32M-Chat (default), ChatML, ends at <|im_end|>
  --model q12       our 12M Q&A model (gpu/train): BOS <|user|> question <|assistant|>, ends at EOS; asked
                    ask_loop.py's questions plus some of its own training questions (gpu/train/questions.py)
  --model q28       its 28M successor (dim 512, 8 layers; same prompt format and questions)
  --temperature T   sample at temperature T by Gumbel-max on the card: the logits plus T x a window of a resident
                    Gumbel-noise table (the host picks the window per token), then the same argmax; still one
                    dword read back a token. 0 = greedy (bit-exact with the simulator).

Every multiply, sum, max, exp, rsqrt and argmax of the 32M-parameter chat model runs in the card's 3D engine
(gpu/exec/compiler_mz.py, plan D: all weights 8-bit in VRAM, 24 MB). Per token the host writes the token's
embedding row, patches the token-dependent dwords of the resident command stream, kicks, and reads one
dword back: the next token id. An answer ends at the model's end token, --max tokens
or the 256-token context.

The display is pointed at the working set (VRAM 0, 8-bit, diverging palette: 128 = black): vectors, attention
rows, logits, the product/reduction zone, the KV cache. Minueza: pitch 640 in the current (640x480) mode;
q12: VBE 145h 1600x1200, CRTC pitch 1664 (1600 bytes of each working-set row on screen), the whole working set
visible. q28: the same mode, CRTC pitch 2048 (its 512-pixel K cache rows): the left 1600 bytes of the first
1200 working-set rows on screen. The working set's labelled map goes to the capture page (POST /layout) for its memory-map overlay.

  --sim     the same passes on SimCard (no hardware; slow): checks the loop end to end
  --check   card and SimCard in lockstep on the first question; stops at the first differing token id
"""
import argparse
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "gpu"))
sys.path.insert(0, str(HERE.parent / "gpu" / "exec"))

import mz_calib  # noqa: E402  (first: the simulator's gpu_model)
from ask_loop import QUESTIONS, post  # noqa: E402
import chat_queue  # noqa: E402


def post_layout(server, comp, label, cfg):
    """the scanout window's memory map (compiler_mz.layout_map) to the capture page's overlay (POST /layout)"""
    import json
    import urllib.request
    lay = comp.layout_map((1600, min(1200, comp.ws_rows)) if comp.width >= 1600 else (640, 480))
    lay["model"] = f"{label} ({cfg.dim} wide, {cfg.n_layers} layers, ctx {cfg.seq_len})"
    post_layout.last = lay
    req = urllib.request.Request(server + "/layout", data=json.dumps(lay).encode(),
                                 headers={"Content-Type": "application/json"}, method="POST")
    try:
        urllib.request.urlopen(req, timeout=5).read()
    except OSError as e:
        print(f"(layout not posted: {e})", file=sys.stderr)


def cursor_rects(lay, pos, tid):
    """screen rectangles [x, y, w, h, kind] that this position writes / this token id reads, for the capture page's
    token cursor: each layer's V cache column (position -> column), K cache row (position / 4 -> row) and the
    chosen token's byte in the logits tiles ("ids a..b")"""
    import re
    out, sw = [], lay["screen"]["w"]
    for r in lay["regions"]:
        n, d = r["name"], r["descr"]
        if re.fullmatch(r"L\d+ V cache", n) and "position -> column" in d and pos < r["w"]:
            out.append([r["x"] + pos, r["y"], 1, r["h"], "v"])
        elif re.fullmatch(r"L\d+ K cache", n) and "position / 4 -> row" in d and pos // 4 < r["h"]:
            out.append([r["x"], r["y"] + pos // 4, r["w"], 1, "k"])
        elif tid is not None and n.startswith("logits tile"):
            m = re.search(r"ids (\d+)\.\.(\d+)", d)
            if m and int(m[1]) <= tid <= int(m[2]) and r["x"] + tid - int(m[1]) < sw:
                out.append([r["x"] + tid - int(m[1]), r["y"], 1, r["h"], "logit"])
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--max", type=int, default=80)
    ap.add_argument("--pause", type=float, default=3)
    ap.add_argument("--barrier", default="rebind+ref")
    ap.add_argument("--server", default=os.environ.get("GF2_CAPTURE", "http://127.0.0.1:8090"))
    ap.add_argument("--no-scanout", action="store_true")
    ap.add_argument("--palette", default="sqrt", choices=["sqrt", "diverging"],
                    help="sqrt: |value| on a square-root scale, so small activations show (default); diverging: linear")
    ap.add_argument("--no-cursor", action="store_true", help="don't post the token cursor (the K/V cache column "
                    "and row of each position, the logit of each chosen token) to the capture page")
    ap.add_argument("--no-calibrate", action="store_true", help="don't measure the capture map (calibrate_map.py) "
                    "after the mode set")
    ap.add_argument("--sim", action="store_true")
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--once", action="store_true", help="each question once, then exit")
    ap.add_argument("--queue", action="store_true", help="visitors' questions first, from public_server.py's "
                    "queue at --server (its private port); the own list fills in when nobody is waiting")
    ap.add_argument("--model", default="minueza", choices=["minueza", "q12", "q28"])
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--wide", action="store_true", help="Minueza in the 1600 x 1200 layout (q12 and q28 always are)")
    ap.add_argument("--vbe", default="auto", help="VBE mode to set first (int 10h 4F02 through teensy_post.py): "
                    "auto = 4145 (1600x1200x8) for a wide working set, none for pitch 640 (mode left as it is)")
    a = ap.parse_args()

    import numpy as np
    from compiler_mz import MODELS, build, SEG_BASE
    from run import Runner

    label = MODELS[a.model]["label"]
    post(a.server, {"type": "info", "text": f"loading {label} onto the GeForce2 MX ..."})
    cfg, w, tok, gm, comp = build(a.model, a.temperature, wide=a.wide)
    rng = np.random.default_rng(a.seed)
    questions = list(QUESTIONS)
    if a.model in ("q12", "q28"):
        sys.path.insert(0, str(HERE.parent / "gpu" / "train"))
        import importlib.util
        spec = importlib.util.spec_from_file_location("train_questions", HERE.parent / "gpu" / "train" / "questions.py")
        tq = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(tq)
        questions += [q for q in tq.QUESTIONS if q not in questions][:14]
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
        gpu.extend_push_dma(comp.seg_end - nv11.PUSH_VRAM)
        gpu.bring_up()
        gpu.init_3d()
        card = PiecedNv11Card(gpu, a.barrier, seg_base=SEG_BASE, seg_end=comp.seg_end)
        runner = Runner(card, comp, tok, key_by_tp=True)
        if not a.no_scanout:
            scanout.palette(agp, a.palette)
            scanout.set_pitch(agp, comp.pitch)
            scanout.set_start(agp, 0)
            if not a.no_calibrate:
                # a test pattern where the working set goes (the load overwrites it), measured in the capture,
                # so the overlay follows the converter's horizontal re-lock after every mode set or power cycle
                import calibrate_map
                w, h = (1600, min(1200, comp.ws_rows)) if comp.width >= 1600 else (640, 480)
                try:
                    _, rep = calibrate_map.calibrate(agp, w, h, comp.pitch, 0)   # capture_server itself ($GF2_CAPTURE),
                    #                                   not --server, which may be public_server's private port
                    print("capture " + rep, flush=True)
                except Exception as e:          # no capture server, no signal: the overlay keeps its old map
                    print(f"(capture map not measured: {e})", file=sys.stderr)
        nbytes, dt = runner.load()
        return runner, nbytes, dt

    vbe = ("4145" if comp.width >= 1600 else None) if a.vbe == "auto" else (None if a.vbe == "none" else a.vbe)
    if not a.sim and vbe and not a.no_scanout:
        import subprocess
        r = subprocess.run([sys.executable, str(HERE / "teensy_post.py"), "--skip-post", "--int10", f"4F02,{vbe}"],
                           cwd=str(HERE.parent), capture_output=True, text=True)
        print(f"VBE mode {vbe}: " + (r.stdout.strip().splitlines() or ["?"])[0], flush=True)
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
        post_layout(a.server, comp, label, cfg)
        how = f"sampling at T={a.temperature:g} on the card" if a.temperature > 0 else "greedy"
        post(a.server, {"type": "info", "text": f"{label}: {nbytes / 1e6:.1f} MB of weights, tables and "
                                                f"palettes in VRAM ({dt:.0f} s), {how}; the screen shows its "
                                                f"working set"})
        ref = None
        if a.check:
            from simcard import SimCard
            from run import Runner as R_
            ref = R_(SimCard(), comp, tok)
            ref.load()
        for q in chat_queue.questions(questions, a.server if a.queue else None, once=a.once):
            post(a.server, {"type": "q", "text": q})
            ids = tok.chat(q)
            out, shown, n = list(ids), "", 0
            t0 = time.time()
            try:
                runner.reset()
                if ref:
                    ref.reset()
                for pos in range(min(len(ids) + a.max, cfg.seq_len) - 1):
                    ex = {"noise": int(rng.integers(comp.noise_k))}
                    t = runner.step(out[pos], pos, ex)
                    if not a.no_cursor and getattr(post_layout, "last", None):
                        post(a.server, {"type": "cur", "pos": pos, "id": int(t), "piece": tok.decode([t]),
                                        "rects": cursor_rects(post_layout.last, pos, int(t))})
                    if ref:
                        ts = ref.step(out[pos], pos, ex)
                        print(f"pos {pos}: card {t} sim {ts}", flush=True)
                        if ts != t:
                            print("token ids differ", flush=True)
                            return 1
                    if pos + 1 >= len(out):
                        if t == tok.eos or t >= cfg.vocab_size:
                            break
                        out.append(t)
                        n += 1
                        text = tok.decode(out[len(ids):])
                        if len(text) > len(shown) and not text.endswith("�"):
                            post(a.server, {"type": "tok", "text": text[len(shown):]})
                            shown = text
                dt = time.time() - t0
                post(a.server, {"type": "end", "text": f"{label} on {where}: {n} tokens, {n / dt:.2f} tok/s"
                                                       + (f", T={a.temperature:g}" if a.temperature > 0 else "")})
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
