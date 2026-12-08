#!/usr/bin/env python3
"""Ask a model a list of questions, forever, and stream the answers to the capture page's chat panel.

  ask_loop.py [--backend float|sim|card] [--model minueza] [--max 80] [--pause 4] [--server http://127.0.0.1:8090]

Every question is posted as a "q" event to the capture server (POST /chat/event), every answer token as a "tok"
event as soon as it is decoded, and an "end" event after <|im_end|> or --max tokens. Each answer is labelled with
the backend that produced it, so the page never passes host arithmetic off as the card's:

  float   float32 reference on the host (numpy): for checking the pipeline end to end
  sim     the bit-exact NV11 simulator (gpu/sim/gpu_model.py) on the host: what the card will answer
  card    the GeForce itself, through gpu/exec (the pass executor); the Teensy reads back one token id per token

Model files are found as gpu/sim/model.py says (LLM_MODEL_DIR).
"""
import argparse
import itertools
import json
import os
import sys
import time
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
GPU = HERE.parent / "gpu"
sys.path.insert(0, str(GPU / "sim"))
sys.path.insert(0, str(GPU / "minueza"))

QUESTIONS = [
    "What is the capital of France?", "Why is the sky blue?", "How many legs does a spider have?",
    "What is a GPU?", "Tell me a short story about a robot.", "What do bees make?",
    "Who wrote Romeo and Juliet?", "What is the largest ocean?", "How do I make a cup of tea?",
    "What is 2 + 2?", "Why do cats purr?", "Name three colours of the rainbow.",
    "What is the boiling point of water?", "Write a haiku about winter.", "What is the Moon made of?",
    "Give me a tip for learning to code.",
]


def post(server, ev):
    req = urllib.request.Request(server + "/chat/event", data=json.dumps(ev).encode(),
                                 headers={"Content-Type": "application/json"}, method="POST")
    try:
        urllib.request.urlopen(req, timeout=5).read()
    except OSError as e:
        print(f"(chat server: {e})", file=sys.stderr)


def build(backend, name):
    from model import load_net, FloatModel
    cfg, w, tok = load_net(name)
    if backend == "float":
        return cfg, tok, FloatModel(cfg, w), False
    if backend == "sim":
        import numpy as np
        import gpusim as G
        from compare import site_stats
        from gpu_model import GPUModel
        from chat_eval import CAL_QUESTIONS, answer_stream
        fm = FloatModel(cfg, w)
        rng = np.random.default_rng(1)
        cal = [answer_stream(fm, tok, q, 80, 0, rng) for q in CAL_QUESTIONS]
        gm = GPUModel(cfg, w, site_stats(fm, cal, cfg), G.HW(), dict(alpha=0.75))
        gm.calib_mode = True
        for s in cal:
            gm.reset()
            for pos in range(len(s) - 1):
                gm.forward(s[pos], pos, {})
        gm.calib_mode = False
        gm.finish_calibration()
        return cfg, tok, gm, True
    sys.path.insert(0, str(GPU / "exec"))
    import run  # noqa: F401  gpu/exec/run.py: the card backend
    return cfg, tok, run.card_model(cfg, w), True


def answer(model, tok, q, n, uses_rec, on_text):
    ids = tok.chat(q)
    model.reset()
    out, shown, pos = list(ids), "", 0
    while len(out) < len(ids) + n:
        rec = {}
        lg = model.forward(out[pos], pos, rec) if uses_rec else model.forward(out[pos], pos)
        if pos + 1 >= len(out):
            nxt = rec["argmax"] if uses_rec else int(lg.argmax())
            if nxt == tok.eos:
                break
            out.append(nxt)
            text = tok.decode(out[len(ids):])
            if len(text) > len(shown) and not text.endswith("�"):
                on_text(text[len(shown):])
                shown = text
        pos += 1
    return len(out) - len(ids)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--backend", default="float", choices=["float", "sim", "card"])
    ap.add_argument("--model", default="minueza")
    ap.add_argument("--max", type=int, default=80)
    ap.add_argument("--pause", type=float, default=4)
    ap.add_argument("--server", default=os.environ.get("GF2_CAPTURE", "http://127.0.0.1:8090"))
    ap.add_argument("--once", action="store_true")
    a = ap.parse_args()
    label = {"float": "host float32 reference", "sim": "NV11 simulator (host)", "card": "GeForce2 MX"}[a.backend]
    post(a.server, {"type": "info", "text": f"loading {a.model} for the {label} ..."})
    cfg, tok, model, uses_rec = build(a.backend, a.model)
    post(a.server, {"type": "info", "text": f"{a.model} ready on the {label}"})
    qs = QUESTIONS if not a.once else QUESTIONS[:1]
    for q in itertools.cycle(qs) if not a.once else qs:
        post(a.server, {"type": "q", "text": q})
        t0 = time.time()
        n = answer(model, tok, q, a.max, uses_rec, lambda s: post(a.server, {"type": "tok", "text": s}))
        dt = time.time() - t0
        post(a.server, {"type": "end", "text": f"{a.model} on the {label}: {n} tokens, {n / dt:.1f} tok/s"})
        print(f"{q}  ({n} tokens, {dt:.1f} s)", flush=True)
        time.sleep(a.pause)


if __name__ == "__main__":
    main()
