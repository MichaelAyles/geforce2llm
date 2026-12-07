#!/usr/bin/env python3
"""Storage floor: the float model with every tensor the GPU stores rounded to 8 bits (static
per-tensor units from calibration, int8 per-row weights), but exact arithmetic in between.
Whatever the GPU scheme does, it can't beat this; the gap between this and compare.py is
what the combiner/blend arithmetic itself costs.

  python3 fakequant.py [--keep resid,att] [--bits 8]
  --keep: sites left in float (resid = the residual stream, att = scores and probabilities,
          act = everything else) to see which ones the 8 bits hurt"""
import argparse
import numpy as np
from model import load_net, FloatModel
from compare import sample_stream, site_stats, CAL_PROMPTS, EVAL_PROMPTS


class FQ(FloatModel):
    def __init__(self, cfg, w, cal, keep=(), bits=8, wbits=8, wide=(), w4=()):
        super().__init__(cfg, w)
        self.cal, self.keep, self.lv = cal, set(keep), 2 ** (bits - 1) - 1
        self.wide = set(wide)           # groups stored at 16 bits
        wl = 2 ** (wbits - 1) - 1
        self.w = dict(w)
        for k in ("wq", "wk", "wv", "wo", "w1", "w2", "w3"):
            M = w[k]
            s = np.abs(M).max(axis=2, keepdims=True) / wl
            self.w[k] = (np.round(M / s) * s).astype(np.float32)
        s = np.abs(w["wcls"]).max(axis=1, keepdims=True) / wl
        self.w["wcls"] = (np.round(w["wcls"] / s) * s).astype(np.float32)
        # 4-bit codebook groups (codebook.py: 16 k-means levels per matrix, per-row scale)
        import codebook as CB

        def cb(M):
            u8, un, _, _ = CB.quantise(M, 16)
            return ((2.0 * u8 - 255) * un[:, None]).astype(np.float32)
        if "layers" in w4:
            for k in ("wq", "wk", "wv", "wo", "w1", "w2", "w3"):
                self.w[k] = np.stack([cb(w[k][l]) for l in range(cfg.n_layers)])
        shared = w["wcls"] is w["emb"]
        if "cls" in w4:
            self.w["wcls"] = cb(w["wcls"])
        if "emb" in w4:
            self.w["emb"] = self.w["wcls"] if shared and "cls" in w4 else cb(w["emb"])

    def q(self, x, site, group="act"):
        if group in self.keep:
            return x
        lv = 32767 if group in self.wide else self.lv
        un = self.cal["amax"][site] / lv
        return (np.clip(np.round(x / un), -lv - 1, lv) * un).astype(np.float32)

    def forward(self, token, pos, rec=None):
        c, w, q = self.cfg, self.w, self.q
        hs = c.head_size
        x = q(w["emb"][token].copy(), "emb", "resid")
        for l in range(c.n_layers):
            P = f"L{l}."
            xb = q(self.rmsnorm(x, w["rms_att"][l]), P + "attn_norm")
            qv = q(w["wq"][l] @ xb, P + "q"); kv = q(w["wk"][l] @ xb, P + "k"); vv = q(w["wv"][l] @ xb, P + "v")
            qv = q(self.rope(qv, pos, c.dim), P + "q_rope"); kv = q(self.rope(kv, pos, c.kv_dim), P + "k_rope")
            self.kc[l, pos], self.vc[l, pos] = kv, vv
            att = np.zeros(c.dim, np.float32)
            for h in range(c.n_heads):
                g = h // c.kv_mul
                K = self.kc[l, :pos + 1, g * hs:(g + 1) * hs]
                V = self.vc[l, :pos + 1, g * hs:(g + 1) * hs]
                sc = (K @ qv[h * hs:(h + 1) * hs]) / np.float32(np.sqrt(hs))
                if "att" not in self.keep:
                    sc = np.round(sc / 0.09) * 0.09            # ~ the GPU's score step
                e = np.exp(sc - sc.max()); p = e / e.sum()
                if "att" not in self.keep:
                    p = np.round(p * 255) / 255
                att[h * hs:(h + 1) * hs] = p @ V
            att = q(att, P + "att_out")
            x = q(x + q(w["wo"][l] @ att, P + "wo"), P + "x_mid", "resid")
            xb = q(self.rmsnorm(x, w["rms_ffn"][l]), P + "ffn_norm")
            h1 = q(w["w1"][l] @ xb, P + "h1"); h3 = q(w["w3"][l] @ xb, P + "h3")
            hg = q(h1 / (1 + np.exp(-h1)) * h3, P + "swiglu")
            x = q(x + q(w["w2"][l] @ hg, P + "w2"), P + "x_out", "resid")
        xf = q(self.rmsnorm(x, w["rms_final"]), "final_norm")
        return w["wcls"] @ xf


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--net", default="260K")
    ap.add_argument("--keep", default="")
    ap.add_argument("--bits", type=int, default=8)
    ap.add_argument("--wide", default="", help="groups (resid, act) kept at 16 bits")
    ap.add_argument("--w4", default="", help="4-bit codebook groups: layers, cls, emb")
    ap.add_argument("--wbits", type=int, default=8)
    ap.add_argument("--eval", type=int, default=60)
    a = ap.parse_args()
    cfg, w, tok = load_net(a.net)
    fm = FloatModel(cfg, w)
    rng = np.random.default_rng(1)
    cal = [sample_stream(fm, tok, p, 100, 0, rng) for p in CAL_PROMPTS]
    cal += [sample_stream(fm, tok, p, 100, 1.0, rng) for p in CAL_PROMPTS[:2]]
    st = site_stats(fm, cal, cfg)
    qm = FQ(cfg, w, st, [k for k in a.keep.split(",") if k], a.bits, a.wbits,
            [k for k in a.wide.split(",") if k], [k for k in a.w4.split(",") if k])
    agree = total = 0
    for p in EVAL_PROMPTS:
        s = sample_stream(fm, tok, p, a.eval, 0.8, rng)
        fm.reset(); qm.reset()
        for pos in range(len(s) - 1):
            lf = fm.forward(s[pos], pos)
            lq = qm.forward(s[pos], pos)
            agree += int(lf.argmax() == lq.argmax()); total += 1
    print(f"fake-quant bits={a.bits} wbits={a.wbits} keep={a.keep or '-'}: "
          f"wide={a.wide or '-'} w4={a.w4 or '-'}: teacher-forced agreement {agree}/{total} = {agree/total:.1%}")


if __name__ == "__main__":
    main()
