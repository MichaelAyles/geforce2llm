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
# per-model KV cache length where it is not SEQ_LEN. q28: 128 -- its 28.1 MB of constants, a 1314-row working set
# (pitch 2048) and the resident command segments only fit in the 31 MB below RAMIN at ctx 128 (256: 3.2 MB of
# working set and 2.3 MB of segments, 1.5 MB over)
NET_CTX = {"q28": 128}
DEFAULT_OPTS = dict(alpha=0.5, clip=1e-3, score_expand=False, w4=())
# our 12M Q&A model (gpu/train): its own questions' style; ctx 256 (trained at 512; answers are short, and 256
# keeps the KV cache inside the 1600 x 1200 scanout window)
Q12_CAL = ["What is the capital of Spain?", "What colour is grass?", "How many legs does a cat have?",
           "What is 3 + 4?", "What is a computer?", "Why do birds fly south?", "Who are you?",
           "What is the sun?", "Tell me something about dogs.", "What is water made of?"]
NETS = {"minueza": "minueza", "q12": "q12", "q28": "q28"}
# per-model calibration options on top of DEFAULT_OPTS. q12: BOS left out of the activation ranges (its
# attention-sink residual would cost every other token ~3 bits: simulated greedy answers 2/10 -> 8+/10 equal to
# float) and no smoothing (the model was trained with 8-bit fake quantisation of the unsmoothed tensors)
NET_OPTS = {"q12": dict(skip_bos=True, alpha=0.0), "q28": dict(skip_bos=True, alpha=0.0, min_tp=32)}
# q28's min_tp 32: attention is never narrower than 32 positions (the extra ones masked like any position past
# pos), so only the Tp 32..128 attention pieces (and their lse palettes) are resident: 1 MB less of command segments
QA_NETS = ("q12", "q28")    # our Q&A models: their own calibration questions and sampled answers too


def site_stats_skip(fm, streams, cfg, skip):
    """compare.site_stats with the first `skip` positions left out of the activation ranges (they still feed the
    softmax windows): BOS is an attention sink whose residual stream is several times larger than any other
    token's (q12: 65 vs 9 at layer 2), and a static unit sized for it wastes ~3 bits on every other token; BOS's
    own values saturate instead"""
    amax, vec, win = {}, {}, {}
    for s in streams:
        fm.reset()
        for pos in range(len(s) - 1):
            R = {}
            fm.forward(s[pos], pos, R)
            for k, v in R.items():
                if pos < skip:
                    continue
                a = np.abs(v)
                amax[k] = max(amax.get(k, 0.0), float(a.max()))
                if k not in ("att_p", "scores") and not k.endswith(("att_p", "scores")):
                    vec[k] = a if k not in vec else np.maximum(vec[k], a)
            for l in range(cfg.n_layers):
                sc = R[f"L{l}.scores"].reshape(cfg.n_heads, pos + 1).max(axis=1)
                for h in range(cfg.n_heads):
                    hi, lo = win.get((l, h), (-1e9, 1e9))
                    win[(l, h)] = (max(hi, sc[h]), min(lo, sc[h]))
    return {"amax": amax, "vec": vec, "win": win}


def calibrated(opts=None, cal_len=80, verbose=True, net="minueza"):
    """-> (cfg, w, tok, gm) for Minueza (or net="q12" / "q28"), gm calibrated and reset"""
    o = dict(DEFAULT_OPTS)
    o.update(NET_OPTS.get(net, {}))
    o.update(opts or {})
    ctx = NET_CTX.get(net, SEQ_LEN)
    key = "_".join(f"{k}={o[k]}" for k in sorted(o)).replace(" ", "") + f"_cal{cal_len}_ctx{ctx}"
    cache = os.path.join(MODEL_DIR, f"{net}_exec_calib_{key}.pkl")
    cfg, w, tok = load_net(net, seq_len=ctx)
    if os.path.exists(cache):
        with open(cache, "rb") as f:
            gm = pickle.load(f)
        gm.reset()
        return cfg, w, tok, gm
    t0 = time.time()
    fm = FloatModel(cfg, w)
    rng = np.random.default_rng(1)
    qs = CAL_QUESTIONS + (Q12_CAL if net in QA_NETS else [])
    cal = [answer_stream(fm, tok, q, cal_len, 0, rng) for q in qs]
    cal += [answer_stream(fm, tok, q, cal_len, 0.8, rng) for q in qs[:4]]
    if net in QA_NETS:          # sampled answers too: the chat loop samples at a temperature
        cal += [answer_stream(fm, tok, q, cal_len, 0.8, rng) for q in Q12_CAL]
    st = site_stats(fm, cal, cfg) if not o.get("skip_bos") else site_stats_skip(fm, cal, cfg, 1)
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
    cfg, w, tok, gm = calibrated(net=sys.argv[1] if len(sys.argv) > 1 else "minueza")
    print(cfg, gm.o)
