"""Calibrated Minueza-32M-Chat for the executor: the current simulator (gpu/sim/gpu_model.py, not the pinned
ref/ copy stories260K uses), plan D (every matrix 8-bit E8 in VRAM, the embedding row written by the host each
token), calibrated as minueza/chat_eval.py does it, cached as a pickle next to the model.

Import this module BEFORE compiler.py: it puts gpu/sim first on sys.path so `gpu_model`, `gpusim` and `model`
are the simulator's current versions (compiler.py only uses functions both versions share).

Options beyond gpu_model's defaults:
  alpha 0.5, clip 1e-3  the settings of the Minueza results in LLM_ON_NV11.md
  score_expand False    (as for stories260K: the per-key correction byte is not realisable bit-exactly)
  w4 ()                 plan D: nothing at 4 bits
  seq_len 256           the KV cache length (ctx 256)
"""
import os
import pickle
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
GPU = os.path.dirname(HERE)
for p in (os.path.join(GPU, "minueza"), os.path.join(GPU, "sim")):
    if p in sys.path:
        sys.path.remove(p)
    sys.path.insert(0, p)
for m in ("gpu_model", "gpusim", "model", "compare"):
    mod = sys.modules.get(m)
    if mod is not None and os.path.join("exec", "ref") in (getattr(mod, "__file__", "") or ""):
        raise ImportError("mz_calib must be imported before anything loads exec/ref's " + m)

import numpy as np  # noqa: E402
import gpusim as G  # noqa: E402
from model import load_net, FloatModel, MODEL_DIR  # noqa: E402
from gpu_model import GPUModel  # noqa: E402
from compare import site_stats  # noqa: E402
from chat_eval import CAL_QUESTIONS, answer_stream  # noqa: E402

SEQ_LEN = 256
DEFAULT_OPTS = dict(alpha=0.5, clip=1e-3, score_expand=False, w4=())


def calibrated(opts=None, cal_len=80, verbose=True):
    """-> (cfg, w, tok, gm) for Minueza, gm calibrated and reset"""
    o = dict(DEFAULT_OPTS)
    o.update(opts or {})
    key = "_".join(f"{k}={o[k]}" for k in sorted(o)).replace(" ", "") + f"_cal{cal_len}_ctx{SEQ_LEN}"
    cache = os.path.join(MODEL_DIR, f"minueza_exec_calib_{key}.pkl")
    cfg, w, tok = load_net("minueza", seq_len=SEQ_LEN)
    if os.path.exists(cache):
        with open(cache, "rb") as f:
            gm = pickle.load(f)
        gm.reset()
        return cfg, w, tok, gm
    t0 = time.time()
    fm = FloatModel(cfg, w)
    rng = np.random.default_rng(1)
    cal = [answer_stream(fm, tok, q, cal_len, 0, rng) for q in CAL_QUESTIONS]
    cal += [answer_stream(fm, tok, q, cal_len, 0.8, rng) for q in CAL_QUESTIONS[:4]]
    st = site_stats(fm, cal, cfg)
    gm = GPUModel(cfg, w, st, G.HW(), o)
    gm.calibrate(cal)
    gm.reset()
    gm.forward(1, 0, {})          # builds the lazily made palettes (rsqrt, SiLU) once
    gm.reset()
    gm.log.clear()
    with open(cache, "wb") as f:
        pickle.dump(gm, f)
    if verbose:
        print(f"calibrated {o} in {time.time() - t0:.0f} s -> {cache}", file=sys.stderr)
    return cfg, w, tok, gm


if __name__ == "__main__":
    cfg, w, tok, gm = calibrated()
    print(cfg, gm.o)
