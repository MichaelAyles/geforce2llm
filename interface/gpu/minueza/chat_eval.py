#!/usr/bin/env python3
"""Felladrin/Minueza-32M-Chat: float32 reference vs the simulated NV11, in its chat template.

  LLM_MODEL_DIR=... python3 chat_eval.py [--w4 emb] [--w4 emb,cls] [--w4 emb,cls,layers]
                                         [--floor] [--eval 60] [--cal-len 80] [--answer 60]

Needs the `tokenizers` package (tokenizer.json).  Model files: MODEL_DIR/minueza = the Hugging
Face repo's config.json, model.safetensors, tokenizer.json, tokenizer_config.json.

1. calibration: the float model answers CAL_QUESTIONS (greedy and sampled); unit and
   reduction-plan calibration as in sim/compare.py.
2. teacher-forced next-token agreement on sampled answers to EVAL_QUESTIONS (different
   questions), top-1 and GPU-pick-in-float-top-5, per-site errors.
3. greedy answers to ASK, float and GPU, stopping at <|im_end|>.
--floor: instead of the GPU, the storage floor (sim/fakequant.py: float arithmetic, every
stored tensor rounded to 8 bits, weights as stored by the chosen --w4 plan).
"""
import argparse
import os
import sys
import time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "sim"))
import gpusim as G                                     # noqa: E402
import codebook as CB                                  # noqa: E402
from model import load_net, FloatModel                 # noqa: E402
from compare import site_stats, rel                    # noqa: E402
from gpu_model import GPUModel                         # noqa: E402

CAL_QUESTIONS = ["What is the capital of Italy?", "Tell me a short story about a cat.",
                 "Why is the sea salty?", "What is the largest planet?",
                 "How do plants grow?", "Write a poem about the moon.",
                 "What is a computer?", "Give me three tips for good sleep."]
EVAL_QUESTIONS = ["What is the tallest mountain in the world?", "How do birds fly?",
                  "What is the boiling point of water?", "Describe a rainy day."]
ASK = ["What is the capital of France?", "What colour is the sky?",
       "How many legs does a dog have?", "What is 2 + 2?",
       "Who wrote Romeo and Juliet?", "What is a GPU?"]


def answer_stream(fm, tok, q, n, temp, rng):
    """the chat prompt for q plus up to n answer tokens (stops after <|im_end|>)"""
    ids = tok.chat(q)
    fm.reset()
    out = list(ids)
    for pos in range(len(ids) + n - 1):
        lg = fm.forward(out[pos], pos)
        if pos + 1 >= len(out):
            if temp == 0:
                nxt = int(lg.argmax())
            else:
                p = np.exp((lg - lg.max()) / temp); p /= p.sum()
                nxt = int(rng.choice(len(p), p=p))
            out.append(nxt)
            if nxt == tok.eos:
                break
    return out


def chat(model, tok, q, n, gpu):
    ids = tok.chat(q)
    model.reset()
    out = list(ids)
    pos = 0
    while len(out) < len(ids) + n:
        R = {}
        lg = model.forward(out[pos], pos, R)
        if pos + 1 >= len(out):
            out.append(R["argmax"] if gpu else int(lg.argmax()))
            if out[-1] == tok.eos:
                break
        pos += 1
    return out[len(ids):]


class Floor(FloatModel):
    """storage floor with the plan's 4-bit codebook matrices"""

    def __init__(self, cfg, w, cal, w4):
        from fakequant import FQ
        self.fq = FQ(cfg, w, cal)
        if w4:
            ww = dict(self.fq.w)
            for k in ("wq", "wk", "wv", "wo", "w1", "w2", "w3"):
                if "layers" in w4:
                    ww[k] = np.stack([self._cb(w[k][l]) for l in range(cfg.n_layers)])
            if "cls" in w4:
                ww["wcls"] = self._cb(w["wcls"])
            if "emb" in w4:
                ww["emb"] = self._cb(w["emb"])
            self.fq.w = ww

    @staticmethod
    def _cb(M):
        u8, un, _, _ = CB.quantise(M, 16)
        return ((2.0 * u8 - 255) * un[:, None]).astype(np.float32)

    def reset(self):
        self.fq.reset()

    def forward(self, token, pos, rec=None):
        lg = self.fq.forward(token, pos)
        if rec is not None:
            rec["argmax"] = int(lg.argmax())
        return lg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--w4", default="", help="groups at 4 bits: emb, cls, layers")
    ap.add_argument("--floor", action="store_true")
    ap.add_argument("--alpha", type=float, default=0.75)
    ap.add_argument("--cal-len", type=int, default=80)
    ap.add_argument("--eval", type=int, default=60)
    ap.add_argument("--answer", type=int, default=60)
    ap.add_argument("--opt", action="append", default=[], help="GPUModel option k=v (python literal)")
    ap.add_argument("--quiet", action="store_true")
    a = ap.parse_args()
    w4 = tuple(x for x in a.w4.split(",") if x)

    cfg, w, tok = load_net("minueza")
    print(f"minueza: {cfg}  w4={w4 or '-'}  {'floor' if a.floor else 'GPU sim'}", flush=True)
    fm = FloatModel(cfg, w)
    rng = np.random.default_rng(1)
    t0 = time.time()
    cal = [answer_stream(fm, tok, q, a.cal_len, 0, rng) for q in CAL_QUESTIONS]
    cal += [answer_stream(fm, tok, q, a.cal_len, 0.8, rng) for q in CAL_QUESTIONS[:4]]
    st = site_stats(fm, cal, cfg)
    if a.floor:
        gm = Floor(cfg, w, st, w4)
    else:
        import ast
        opts = dict(alpha=a.alpha, w4=w4)
        for kv in a.opt:
            k, v = kv.split("=", 1)
            opts[k] = ast.literal_eval(v)
        gm = GPUModel(cfg, w, st, G.HW(), opts)
        gm.calibrate(cal)
        print(f"{gm.o}  (calibrated in {time.time() - t0:.0f} s)", flush=True)

    errs, agree, top5, total = {}, 0, 0, 0
    for q in EVAL_QUESTIONS:
        s = answer_stream(fm, tok, q, a.eval, 0.8, rng)
        fm.reset(); gm.reset()
        n0 = len(tok.chat(q)) - 1            # score the answer tokens only
        for pos in range(len(s) - 1):
            Rf, Rg = {}, {}
            lf = fm.forward(s[pos], pos, Rf)
            gm.forward(s[pos], pos, Rg)
            if pos < n0:
                continue
            for k in Rf:
                if k in Rg and k not in ("logit_bytes", "argmax"):
                    errs.setdefault(k, []).append(rel(Rg[k], Rf[k]))
            ga = Rg["argmax"]
            agree += int(ga == int(lf.argmax()))
            top5 += int(ga in np.argsort(lf)[-5:])
            total += 1
    if errs and not a.quiet:
        print("per-site relative RMS error, mean over eval tokens (L0 / mid / last layer):")
        for site in ("attn_norm", "q_rope", "k_rope", "v", "att_p", "att_out", "x_mid", "h1", "h3", "w2", "x_out"):
            vals = [np.mean(errs.get(f"L{l}.{site}", [np.nan])) for l in range(cfg.n_layers)]
            print(f"  {site:>10s} " + " ".join(f"{v:6.3f}" for v in vals))
        print(f"  emb {np.mean(errs['emb']):.3f}  final_norm {np.mean(errs['final_norm']):.3f}  "
              f"logits {np.mean(errs['logits']):.3f}")
    print(f"teacher-forced agreement (answer tokens): {agree}/{total} = {agree / total:.1%}   "
          f"top-5: {top5 / total:.1%}", flush=True)

    match = []
    for q in ASK:
        af = chat(fm, tok, q, a.answer, False)
        ag = chat(gm, tok, q, a.answer, True)
        div = next((i for i, (x, y) in enumerate(zip(af, ag)) if x != y), min(len(af), len(ag)))
        match.append(div)
        print(f"\nQ: {q}   (identical for {div} tokens)")
        print("  float32:  " + tok.decode(af).replace("\n", "\\n "))
        print("  NV11 sim: " + tok.decode(ag).replace("\n", "\\n "), flush=True)
    print(f"\ngreedy answers identical for {match} tokens")

    if not a.floor:
        gm.reset()
        s = cal[0]
        for pos in range(min(len(s) - 1, 64)):
            gm.log.clear()
            gm.forward(s[pos], pos, {})
        n, px = gm.log.totals()
        att = sum(1 for p in gm.log.passes if any(t in p[0] for t in ("scores", "softmax", "pv")))
        print(f"\npasses for one token at position {pos}: {n}, pixels {px} "
              f"({att} per-head attention passes: {n - att + att // cfg.n_heads} with heads batched)")
        by = {}
        for op, kind, pxl, *_ in gm.log.passes:
            key = (op.split(".")[-1] if op.startswith("L") else op, kind)
            c0, p0 = by.get(key, (0, 0))
            by[key] = (c0 + 1, p0 + pxl)
        for (op, kind), (c0, p0) in sorted(by.items(), key=lambda t: -t[1][1])[:14]:
            print(f"  {op:>16s} {kind:>22s}  passes {c0:5d}  pixels {p0:9d}")


if __name__ == "__main__":
    main()
