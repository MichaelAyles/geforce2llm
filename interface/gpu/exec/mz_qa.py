#!/usr/bin/env python3
"""Greedy answers of a Q&A model (q12 / q28) in float (sim/model.py FloatModel) and in the card's 8-bit arithmetic
(gpu_model as calibrated by mz_calib.py, which SimCard and the card match bit for bit: verify_mz.py) on
gpu/train/questions.py's QUESTIONS and QUESTIONS_EXTRA, side by side, for judging by hand.

  mz_qa.py [--model q28] [--max 60] [--jobs 6] [--opts skip_bos=True,alpha=0.0] [--out answers.json]

--opts: calibration options (mz_calib's cache key; default: the model's NET_OPTS)
"""
import argparse
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import mz_calib  # noqa: E402  (first)
import numpy as np  # noqa: E402
from model import FloatModel  # noqa: E402

sys.path.insert(0, os.path.join(os.path.dirname(HERE), "train"))
from questions import QUESTIONS, QUESTIONS_EXTRA  # noqa: E402

_ST = {}


def _init(net, opts, cal_len):
    cfg, w, tok, gm = mz_calib.calibrated(opts, cal_len, net=net)
    _ST.update(cfg=cfg, tok=tok, gm=gm, fm=FloatModel(cfg, w))


def _greedy(step, reset, ids, n, eos):
    reset()
    out = list(ids)
    for pos in range(len(ids) + n - 1):
        t = step(out[pos], pos)
        if pos + 1 >= len(out):
            if t == eos:
                break
            out.append(t)
    return out[len(ids):]


def _one(args):
    q, n = args
    tok, gm, fm = _ST["tok"], _ST["gm"], _ST["fm"]
    ids = tok.chat(q)
    a_f = _greedy(lambda t, p: int(fm.forward(t, p).argmax()), fm.reset, ids, n, tok.eos)
    def gstep(t, p):
        R = {}
        gm.forward(t, p, R)
        return R["argmax"]
    a_g = _greedy(gstep, gm.reset, ids, n, tok.eos)
    return q, tok.decode(a_f), tok.decode(a_g), a_f == a_g


def parse_opts(s):
    o = {}
    for kv in filter(None, (s or "").split(",")):
        k, v = kv.split("=")
        o[k] = {"True": True, "False": False}[v] if v in ("True", "False") else float(v)
    return o


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="q28")
    ap.add_argument("--max", type=int, default=60)
    ap.add_argument("--jobs", type=int, default=6)
    ap.add_argument("--cal-len", type=int, default=80)
    ap.add_argument("--opts", default="")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    opts = parse_opts(a.opts)
    _init(a.model, opts, a.cal_len)          # calibrate (or load the cache) once, before the workers
    qs = [(q, a.max) for q in QUESTIONS + QUESTIONS_EXTRA]
    with ProcessPoolExecutor(a.jobs, initializer=_init, initargs=(a.model, opts, a.cal_len)) as ex:
        res = list(ex.map(_one, qs))
    same = 0
    for i, (q, af, ag, eq) in enumerate(res):
        same += eq
        tag = "QUESTIONS" if i < len(QUESTIONS) else "EXTRA"
        print(f"[{tag} {i % len(QUESTIONS):2d}] {q}\n   float: {af!r}\n   8-bit: {ag!r}{'' if eq else '   (differs)'}")
    print(f"\n8-bit answer == float answer on {same}/{len(res)}; gm options {_ST['gm'].o}")
    if a.out:
        with open(a.out, "w") as f:
            json.dump(dict(model=a.model, opts=_ST["gm"].o, answers=[dict(q=q, float=af, gpu=ag, same=eq)
                                                                      for q, af, ag, eq in res]), f, indent=1,
                      default=str)
    return 0


if __name__ == "__main__":
    sys.exit(main())
