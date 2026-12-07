#!/usr/bin/env python3
"""Each GPU op in isolation: feed it the float model's (quantised) inputs at one position
and compare its output with the float op.  Separates "this op is wrong" from "errors
accumulated upstream".   python3 optest.py [--layer 0] [--pos 20]"""
import argparse
import numpy as np
import gpusim as G
from model import load_checkpoint, Tokenizer, FloatModel
from gpu_model import GPUModel, Q, quant
from compare import sample_stream, site_stats


def rel(a, b):
    return float(np.linalg.norm(a - b) / max(np.linalg.norm(b), 1e-12))


def build(cal_len=80, opts=None, hw=None):
    cfg, w = load_checkpoint()
    tok = Tokenizer(vocab_size=cfg.vocab_size)
    fm = FloatModel(cfg, w)
    rng = np.random.default_rng(1)
    streams = [sample_stream(fm, tok, p, cal_len, 0, rng) for p in ["Once upon a time", "The little dog"]]
    cal = site_stats(fm, streams, cfg)
    gm = GPUModel(cfg, w, cal, hw, opts)
    gm.calib_mode = True
    for s in streams:
        gm.reset()
        for pos in range(len(s) - 1):
            gm.forward(s[pos], pos, {})
    gm.calib_mode = False
    gm.finish_calibration()
    return cfg, w, tok, fm, gm, streams


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--layer", type=int, default=0)
    ap.add_argument("--pos", type=int, default=20)
    ap.add_argument("--exact-scores", action="store_true")
    a = ap.parse_args()
    cfg, w, tok, fm, gm, streams = build()
    gm.o["exact_scores"] = a.exact_scores
    hw, l, P = gm.hw, a.layer, f"L{a.layer}."
    f = gm.fac
    s = streams[0]
    fm.reset()
    recs = []
    for pos in range(a.pos + 1):
        R = {}
        fm.forward(s[pos], pos, R)
        recs.append(R)
    R = recs[-1]
    resid_in = R["emb"] if l == 0 else R[f"L{l-1}.x_out"]
    x = Q(quant(resid_in, gm.unit("emb" if l == 0 else f"L{l-1}.x_out")),
          gm.unit("emb" if l == 0 else f"L{l-1}.x_out"))
    h = gm.norm_block(P + "attn_norm", x, P + "attn_s", P + "attn_x", P + "attn_norm_n")
    print(f"{'attn rmsnorm':>16s} {rel(h.value(hw) * f[P + 'attn_norm'], R[P + 'attn_norm']):.4f}")
    # matvecs on the exactly-quantised float input
    hn = R[P + "attn_norm_n"] / f[P + "attn_s"] ** -1 if False else R[P + "attn_norm_n"] * f[P + "attn_s"]
    hq = Q(quant(hn, gm.unit(P + "attn_norm_n")), gm.unit(P + "attn_norm_n"))
    for nm, site, ref, fac in ((P + "q", P + "q_both", R[P + "q"], f[P + "q"]),
                               (P + "k", P + "k_both", R[P + "k"], f[P + "k"]),
                               (P + "v", P + "v", R[P + "v"], f[P + "v"])):
        o = gm.matvec(nm, hq, site)
        n = len(ref)
        g, ops = gm.plans[nm].get(max(len(hq.u) // 4, 1))
        print(f"{nm:>16s} {rel(o.value(hw)[:n] * fac, ref):.4f}   gain {g} ops {ops}")
    hf = R[P + "ffn_norm_n"] * f[P + "ffn_s"]
    hq = Q(quant(hf, gm.unit(P + "ffn_norm_n")), gm.unit(P + "ffn_norm_n"))
    for nm, ref, fac in ((P + "h1", R[P + "h1"], 1.0), (P + "h3", R[P + "h3"], f[P + "h3"])):
        o = gm.matvec(nm, hq)
        print(f"{nm:>16s} {rel(o.value(hw) * fac, ref):.4f}   {gm.plans[nm].plan}")
    sw = R[P + "swiglu"] / f[P + "swiglu"]
    sq = Q(quant(sw, gm.unit(P + "swiglu")), gm.unit(P + "swiglu"))
    o = gm.matvec(P + "w2", sq)
    print(f"{P + 'w2':>16s} {rel(o.value(hw), R[P + 'w2']):.4f}   {gm.plans[P + 'w2'].plan}")
    # attention alone, on the float q / K / V of this layer (quantised)
    gm.reset()
    for t, Rt in enumerate(recs):
        gm.kc[l, t] = quant(Rt[P + "k_rope"] / f[P + "k"], gm.unit(P + "k_rope"))
        gm.vc[l, t] = quant(Rt[P + "v"] / f[P + "v"], gm.unit(P + "v"))
    qv = R[P + "q_rope"] / f[P + "q"]
    qq = Q(quant(qv, gm.unit(P + "q_rope_s")), gm.unit(P + "q_rope_s"))
    Ra = {}
    att = gm.attention(l, qq, a.pos, Ra)
    print(f"{'att_p':>16s} {rel(Ra[P + 'att_p'], R[P + 'att_p']):.4f}")
    print(f"{'att_out':>16s} {rel(att.value(hw) * f[P + 'att_out'], R[P + 'att_out']):.4f}")
    # the same with float scores from the quantised q, K (score quantisation only)
    T = a.pos + 1
    hs = cfg.head_size
    for h in range(2):
        g_ = h // cfg.kv_mul
        Kf = gm.kc[l, :T, g_ * hs:(g_ + 1) * hs].astype(float) - 128
        sc = Kf @ (qq.u[h * hs:(h + 1) * hs].astype(float) - 128) * gm.unit(P + "k_rope")[g_ * hs] * qq.unit[h * hs]
        print(f"  head {h}: float p {np.round(R[P + 'att_p'][h*T:(h+1)*T], 3)[-8:]}")
        print(f"           gpu   p {np.round(Ra[P + 'att_p'][h*T:(h+1)*T], 3)[-8:]}")
        e = np.exp(sc - sc.max()); print(f"   p from 8-bit q,k {np.round(e / e.sum(), 3)[-8:]}")
    # quantisation floor: the same matvec in float on the quantised input / weights
    Wq = (2.0 * gm.Wu[P + "w2"].astype(np.float64) - 255) * gm.Wunit[P + "w2"][:, None]
    print(f"{'w2 W8A8 float':>16s} {rel(Wq @ sq.value(hw), R[P + 'w2']):.4f}   (int8 weights/acts, exact sums)")


if __name__ == "__main__":
    main()
