#!/usr/bin/env python3
"""Float32 reference vs simulated NV11, side by side.

  python3 compare.py                      # default precision model
  python3 compare.py --texmap expand8 --prod-round floor --prescale
  python3 compare.py --gen 200 --eval 300 --passes

1. calibration: the float model generates text from a few prompts; every activation
   site's absmax sets that tensor's static unit; then the GPU model runs the same tokens in
   calibration mode to learn each dot product's gain and sum/avg reduction schedule.
2. evaluation (different prompts, sampled text so it isn't the model's own greedy path):
   both models are fed the same tokens (teacher forcing); report per-site relative error
   and how often the GPU's argmax equals the float argmax.
3. free-running greedy generation by each from the same prompt.
"""
import argparse
import sys
import time
import numpy as np

import gpusim as G
from model import load_net, FloatModel
from gpu_model import GPUModel

CAL_PROMPTS = ["Once upon a time", "Lily and Ben were", "The little dog", "One day, a girl named"]
EVAL_PROMPTS = ["Tom had a red ball", "There was a big tree", "Sara wanted to", "The sun was"]


def sample_stream(fm, tok, prompt, n, temp, rng):
    ids = tok.encode(prompt)
    fm.reset()
    out = list(ids)
    pos = 0
    while len(out) < n:
        lg = fm.forward(out[pos], pos)
        if pos + 1 >= len(out):
            if temp == 0:
                nxt = int(lg.argmax())
            else:
                p = np.exp((lg - lg.max()) / temp); p /= p.sum()
                nxt = int(rng.choice(len(p), p=p))
            out.append(nxt)
        pos += 1
    return out


def site_stats(fm, streams, cfg):
    """absmax of every recorded site (scalar and per element) and, per attention head, the
    range of the per-token maximum score (for the softmax window)."""
    amax, vec, win = {}, {}, {}
    for s in streams:
        fm.reset()
        for pos in range(len(s) - 1):
            R = {}
            fm.forward(s[pos], pos, R)
            for k, v in R.items():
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


def generate(model, tok, prompt, n, rec_argmax=False):
    ids = tok.encode(prompt)
    model.reset()
    out = list(ids)
    for pos in range(n):
        R = {}
        lg = model.forward(out[pos], pos, R)
        if pos + 1 >= len(out):
            out.append(R["argmax"] if rec_argmax else int(lg.argmax()))
    return out


def rel(a, b):
    return float(np.linalg.norm(a - b) / max(np.linalg.norm(b), 1e-12))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--net", default="260K", help="260K, 15M, 42M (model.NETS)")
    ap.add_argument("--model", default="measured", choices=["measured", "plain256"])
    ap.add_argument("--prod-round", default="nearest", choices=["nearest", "floor", "trunc"])
    ap.add_argument("--half-round", default="nearest", choices=["nearest", "floor", "trunc"])
    ap.add_argument("--prescale", action="store_true", help="x2/x4/x1/2 after the rounding")
    ap.add_argument("--no-dot4", action="store_true")
    ap.add_argument("--alpha", type=float, default=0.75, help="smoothing strength, 0 = off")
    ap.add_argument("--win", type=float, default=12.0)
    ap.add_argument("--clip", type=float, default=1e-4)
    ap.add_argument("--exact-scores", action="store_true", help="experiment: q.K without rounding")
    ap.add_argument("--per-tensor", action="store_true", help="weights: one scale per matrix")
    ap.add_argument("--margin", type=float, default=1.0)
    ap.add_argument("--cal-len", type=int, default=160)
    ap.add_argument("--eval", type=int, default=100, help="tokens per eval prompt")
    ap.add_argument("--gen", type=int, default=150)
    ap.add_argument("--passes", action="store_true", help="print the pass list of one token")
    ap.add_argument("--quiet", action="store_true")
    ap.add_argument("--opt", action="append", default=[], help="GPUModel option k=v (python literal)")
    a = ap.parse_args()

    cfg, w, tok = load_net(a.net)
    print(f"{a.net}: {cfg}")
    fm = FloatModel(cfg, w)
    rng = np.random.default_rng(1)
    t0 = time.time()
    cal = [sample_stream(fm, tok, p, a.cal_len, 0, rng) for p in CAL_PROMPTS]
    cal += [sample_stream(fm, tok, p, a.cal_len, 1.0, rng) for p in CAL_PROMPTS[:2]]
    amax = site_stats(fm, cal, cfg)

    hw = G.HW(model=a.model, prod_round=a.prod_round, prescale=a.prescale, half_round=a.half_round)
    gm = GPUModel(cfg, w, amax, hw, dict(per_row=not a.per_tensor, margin=a.margin, dot4=not a.no_dot4,
                                         alpha=a.alpha, win=a.win, clip=a.clip,
                                         exact_scores=a.exact_scores,
                                         **{kv.split("=", 1)[0]: __import__("ast").literal_eval(kv.split("=", 1)[1])
                                            for kv in a.opt}))
    gm.calibrate(cal)
    print(f"{hw}  {gm.o}   (calibrated in {time.time()-t0:.0f} s)")

    # ---- teacher-forced evaluation
    errs, agree, total, top5 = {}, 0, 0, 0
    worst_tied = 0
    for p in EVAL_PROMPTS:
        s = sample_stream(fm, tok, p, a.eval, 0.8, rng)
        fm.reset(); gm.reset()
        for pos in range(len(s) - 1):
            Rf, Rg = {}, {}
            lf = fm.forward(s[pos], pos, Rf)
            gm.forward(s[pos], pos, Rg)
            for k in Rf:
                if k in Rg and k not in ("logit_bytes", "argmax"):
                    errs.setdefault(k, []).append(rel(Rg[k], Rf[k]))
            ga = Rg["argmax"]
            agree += int(ga == int(lf.argmax()))
            top5 += int(ga in np.argsort(lf)[-5:])
            worst_tied += int((Rg["logit_bytes"] == Rg["logit_bytes"].max()).sum() > 1)
            total += 1
    if not a.quiet:
        print("\nper-site relative RMS error |gpu - float| / |float|, mean over eval tokens:")
        order = ["emb"] + [k for l in range(cfg.n_layers) for k in
                           (f"L{l}.attn_norm", f"L{l}.q", f"L{l}.k", f"L{l}.v", f"L{l}.q_rope", f"L{l}.k_rope",
                            f"L{l}.att_p", f"L{l}.att_out", f"L{l}.wo", f"L{l}.x_mid", f"L{l}.ffn_norm",
                            f"L{l}.h1", f"L{l}.h3", f"L{l}.swiglu", f"L{l}.w2", f"L{l}.x_out")] + ["final_norm", "logits"]
        line = []
        for k in order:
            if k in errs:
                line.append(f"{k:>14s} {np.mean(errs[k]):6.3f}")
        for i in range(0, len(line), 4):
            print("  ".join(line[i:i + 4]))
    print(f"\nteacher-forced next-token agreement: {agree}/{total} = {agree/total:.1%}   "
          f"GPU pick in float top-5: {top5/total:.1%}   top byte tied: {worst_tied/total:.1%}")

    # ---- free-running greedy text
    if a.gen:
        prompt = "Once upon a time"
        tf = generate(fm, tok, prompt, a.gen)
        tg = generate(gm, tok, prompt, a.gen, rec_argmax=True)
        div = next((i for i, (x, y) in enumerate(zip(tf, tg)) if x != y), None)
        print(f"\ngreedy, prompt {prompt!r}: first difference at token {div} of {len(tf)}")
        print("float32:  ", tok.decode(tf[1:]).replace("\n", "\\n "))
        print("NV11 sim: ", tok.decode(tg[1:]).replace("\n", "\\n "))

    if a.passes:
        gm.reset()
        s = cal[0]
        for pos in range(min(64, len(s) - 1)):
            gm.log.clear()
            gm.forward(s[pos], pos, {})
        n, px = gm.log.totals()
        att = sum(1 for p in gm.log.passes if any(t in p[0] for t in ("scores", "softmax", "pv")))
        print(f"\npass list for one token at position {pos}: {n} passes, {px} pixels "
              f"({att} of the passes are per-head attention: {n - att + att // cfg.n_heads} "
              f"if the {cfg.n_heads} heads share each draw)")
        by = {}
        for op, kind, pxl, tex, bl, bpp in gm.log.passes:
            key = op.split(".")[-1] if op.startswith("L") else op
            k2 = (key, kind)
            c0, p0 = by.get(k2, (0, 0))
            by[k2] = (c0 + 1, p0 + pxl)
        for (op, kind), (c0, p0) in sorted(by.items(), key=lambda t: -t[1][1]):
            print(f"  {op:>14s} {kind:>20s}  passes {c0:5d}  pixels {p0:8d}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
