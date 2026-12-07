"""Calibrated reference model: the pinned gpu_model.GPUModel (ref/, commit 81e0591), calibrated exactly the way
ref/compare.py does it, cached as a pickle in the model directory so the executor and its tests start in seconds.

The executor compiles its passes from this object's constants (units, weights, plans, palettes), so the two can
never drift apart.
"""
import os
import pickle
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "ref"))

import numpy as np  # noqa: E402
import gpusim as G  # noqa: E402
from model import load_checkpoint, Tokenizer, FloatModel, MODEL_DIR  # noqa: E402
from gpu_model import GPUModel  # noqa: E402
from compare import CAL_PROMPTS, sample_stream, site_stats  # noqa: E402

# score_expand=False: the default q.K EXPAND read needs a per-key correction byte that is the rounded exact sum
# of 8 key registers; no combiner stage sums 8 products with one rounding, so it is not realisable bit-exactly.
# Everything else is gpu_model's default.
DEFAULT_OPTS = dict(score_expand=False)


def calibrated(opts=None, cal_len=160, model_dir=None, verbose=True):
    """-> (cfg, w, tok, gm) with gm calibrated (finish_calibration done) and reset."""
    model_dir = model_dir or MODEL_DIR
    o = dict(DEFAULT_OPTS)
    o.update(opts or {})
    key = "_".join(f"{k}={o[k]}" for k in sorted(o)) + f"_cal{cal_len}"
    cache = os.path.join(model_dir, f"exec_calib_{key}.pkl")
    cfg, w = load_checkpoint(os.path.join(model_dir, "stories260K.bin"))
    tok = Tokenizer(os.path.join(model_dir, "tok512.bin"), vocab_size=cfg.vocab_size)
    if os.path.exists(cache):
        with open(cache, "rb") as f:
            gm = pickle.load(f)
        gm.reset()
        return cfg, w, tok, gm
    t0 = time.time()
    fm = FloatModel(cfg, w)
    rng = np.random.default_rng(1)
    cal = [sample_stream(fm, tok, p, cal_len, 0, rng) for p in CAL_PROMPTS]
    cal += [sample_stream(fm, tok, p, cal_len, 1.0, rng) for p in CAL_PROMPTS[:2]]
    amax = site_stats(fm, cal, cfg)
    gm = GPUModel(cfg, w, amax, G.HW(), o)
    gm.calib_mode = True
    for s in cal:
        gm.reset()
        for pos in range(len(s) - 1):
            gm.forward(s[pos], pos, {})
    gm.calib_mode = False
    gm.finish_calibration()
    gm.reset()
    gm.forward(1, 0, {})          # builds the lazily made palettes (rsqrt, SiLU) once
    gm.reset()
    gm.log.clear()
    with open(cache, "wb") as f:
        pickle.dump(gm, f)
    if verbose:
        print(f"calibrated {o} in {time.time() - t0:.0f} s -> {cache}", file=sys.stderr)
    return cfg, w, tok, gm
