"""The transformer forward pass done the way the NV11 would do it: every number the GPU
holds is an 8-bit channel, every arithmetic step is a register-combiner stage, a blend or
a palette lookup from gpusim.py (whose combiner model reproduces the card's measured
tables bit for bit), and each pass is logged with its pixel count.

Number formats (u = the 8-bit channel; register = what a combiner input sees; `unit` = the
real value of one register step)
  S8  activations: register = HALF_BIAS_NORMAL(u) = u - 128 (exact zero, exact re-bias
      on write: r + 128 with the HALF constant, which the card stores as exactly 128)
  E8  weights and constant tables: register = EXPAND_NORMAL(u) = 2u - 255 (odd codes,
      +-255 = +-1.0 exactly: twice the resolution of S8, but no zero, so only for data
      written once by the host)
  U8  non-negative: register = u
A stage's products are summed exactly and rounded once (measured): r = round(sum ra*rb/255
* gain), so a product's unit is 255 * unit_a * unit_b / gain; an exact sum keeps the unit,
an average doubles it.  Units are static per tensor, from float calibration, so the host
only computes constants (weights, tables, palettes, constant colours) before the first
token.

Dot products (matvec, attention scores, attention x V), the bulk of the work:
  pass P   product image: 4 MACs a pixel.  "dot4" (default): tex0 = 4 consecutive weights
           of a row (RGBA), tex1 = the 4 matching x values; stage 0 RGB = DOT3, stage 0
           alpha = 4th product + the re-bias constant, stage 1 = RGB + alpha.  One output
           per pixel (colour-masked into one channel; four passes fill RGBA)
  pass R_l log2(n/4) reduction levels: out(k) = in(k) + in(k + w/2) ("sum": exact, can
           saturate) or their mean ("avg": one rounding); gain and schedule are fixed
           offline from calibration so (almost) nothing saturates
  pass S   rescale: y * rowscale (tex1 = a byte per row) into the output unit
"""
import numpy as np
import gpusim as G
from gpusim import (EXPAND_NORMAL, HALF_BIAS_NORMAL, UNSIGNED_IDENTITY, stage, final,
                    blend, palette)
from model import rope_tables

GAINS = [0.25, 0.5, 1, 2, 4, 8, 16]


def gain_stages(g):
    """(stage-0 scale, stage-1 scale) for a gain.  Stage 0 scales before its one rounding;
    stage 1 only scales up (exact).  0.25 needs a x1/2 in stage 1: a second rounding."""
    if g >= 1:
        s0 = min(g, 4)
        return s0, g / s0
    if g == 0.5:
        return 0.5, 1
    return 0.5, 0.5


def pow2(n):
    p = 1
    while p < n:
        p *= 2
    return p


class Q:
    """A quantised tensor on the card."""

    def __init__(self, u, unit, fmt="S8", off=0.0):
        self.u = np.asarray(u, np.uint8)
        self.unit = np.asarray(unit, np.float64) if np.ndim(unit) else float(unit)
        self.fmt = fmt
        self.off = float(off)          # real value of register 0 (only score windows)

    def reg(self, hw):
        if self.fmt == "S8":
            return hw.hb_of(self.u)
        if self.fmt == "E8":
            return hw.ex_of(self.u)
        return hw.tex(self.u)

    def value(self, hw):
        un = self.unit if np.ndim(self.unit) == 0 else self.unit[..., None] if self.u.ndim > 1 else self.unit
        return self.off + self.reg(hw).astype(np.float64) * un


def quant(x, unit, fmt="S8"):
    x = np.asarray(x, np.float64) / unit
    if fmt == "S8":
        return np.clip(np.round(x) + 128, 0, 255).astype(np.uint8)
    if fmt == "E8":
        return np.clip(np.round((x + 255.0) / 2.0), 0, 255).astype(np.uint8)
    return np.clip(np.round(x), 0, 255).astype(np.uint8)


def s8_unit(absmax):
    return max(float(absmax), 1e-12) / 127.0


# ---------------------------------------------------------------------------------------
# single passes

def rebias(hw, r, s1, off=0):
    """stage 1: (r*1 + c*1) * s1 with c = (128 - off)/s1 -> S8 bytes."""
    c = np.round((hw.half - np.asarray(off, np.float64)) / s1).astype(np.int64)
    return final(hw, stage(hw, r, hw.one, c, hw.one, scale=s1))


def pass_mul(hw, ra, rb, g, out="S8", off=0):
    s0, s1 = gain_stages(g)
    r = stage(hw, ra, rb, scale=s0)
    if out == "S8":
        return rebias(hw, r, s1, off)
    if s1 != 1:
        r = stage(hw, r, hw.one, scale=s1)
    return final(hw, r)


def pass_dot4(hw, ra, rb, g):
    """4 products summed in the combiners -> S8.  Stage 0 RGB: DOT3 of channels 0-2 (one
    rounding, measured); stage 0 alpha: product 3 + C*D, C*D = the re-bias constant;
    stage 1: spare0.rgb + spare0.alpha, scale s1 (exact).  ra, rb: [..., 4]."""
    ra = np.asarray(ra, np.int64); rb = np.asarray(rb, np.int64)
    s0, s1 = gain_stages(g)
    # (a gain below 1 can't be done here: after a x1/2 the +128 re-bias would need a
    # 256 constant, and DOT3 can't share a stage with a sum.  Such matrices are stored
    # with half the code range instead, see GPUModel.finish_calibration)
    assert s0 >= 1, "dot4 gain must be >= 1"
    cd = int(round(hw.half / (s0 * s1)))            # constant colour byte, times ONE
    rgb = stage(hw, ra[..., 0], rb[..., 0], scale=s0,
                extra=ra[..., 1] * rb[..., 1] + ra[..., 2] * rb[..., 2])
    al = stage(hw, ra[..., 3], rb[..., 3], cd, hw.one, scale=s0)
    r = stage(hw, rgb, hw.one, al, hw.one, scale=s1)
    return final(hw, r)


def round_bias(hw):
    """mean error of rounding a value that is exactly half-way half of the time"""
    return {"nearest": 0.25, "floor": -0.25, "trunc": 0.0}[hw.half_round]


def tree_bias(hw, ops, b0):
    """expected offset (in output steps) a reduction tree leaves, from b0 per input"""
    b = b0
    for op in ops:
        b = 2 * b if op == "sum" else b + round_bias(hw)
    return b


def pass_pair(hw, a, b, op, fmt):
    """one reduction step on bytes: sum / avg (S8 or U8) or MAX blend."""
    if op == "max":
        return blend(a, b, "MAX")
    sc = 0.5 if op == "avg" else 1
    O = hw.one
    if fmt == "S8":
        r = stage(hw, hw.hb_of(a), O, hw.hb_of(b), O, scale=sc)
        return final(hw, stage(hw, r, O, hw.half, O))
    return final(hw, stage(hw, hw.tex(a), O, hw.tex(b), O, scale=sc))


def tree(hw, img, ops, fmt, log, name, rows_px):
    w = img.shape[-1]
    for op in ops:
        h = w // 2
        img = pass_pair(hw, img[..., :h], img[..., h:w], op, fmt)
        log.add(name, "reduce" if op != "max" else "max", rows_px * h,
                tex=2 if op != "max" else 1, blend="MAX" if op == "max" else None)
        w = h
    assert w == 1, (name, img.shape)
    return img[..., 0]


def const_for(hw, u_reg, target_unit):
    """multiply registers (real u_reg per step) by a constant byte c (U8) with gain Gn so
    one output step = target_unit: out = reg*c*Gn/255 -> c = 255*u_reg/(Gn*target)."""
    for Gn in GAINS[1:]:
        c = hw.one * u_reg / (Gn * target_unit)
        if np.max(c) <= 255.0:
            return c, Gn
    return np.minimum(c, 255.0), GAINS[-1]


def byte_near(c):
    return np.clip(np.round(np.atleast_1d(c)), 0, 255).astype(np.uint8)


# ---------------------------------------------------------------------------------------

class DotPlan:
    """Gain and sum/avg schedule for one dot-product site (per input width), learnt in
    calibration mode.  Every "avg" level rounds each of its outputs once, so the planner
    tries every gain, builds the schedule that never saturates on the calibration data
    (to the clip quantile), and keeps the one with the least predicted error: product
    rounding (N/12) plus, per avg level, (N/2^l)(1/12 + 1/16) in that level's step, all
    scaled by 1/gain."""

    def __init__(self, name, clip=1e-4, min_gain=0.25):
        self.name, self.clip, self.min_gain = name, clip, min_gain
        self.qprod, self.qlev, self.plan = {}, {}, {}

    def observe(self, P, levels):
        w = P.shape[-1]
        self.qprod[w] = max(self.qprod.get(w, 0.0), float(np.quantile(np.abs(P), 1 - self.clip)))
        q = [float(np.quantile(np.abs(s), 1 - self.clip)) for s in levels]
        old = self.qlev.get(w)
        self.qlev[w] = q if old is None else [max(a, b) for a, b in zip(old, q)]

    def finish(self, limit=127.0):
        for w, q in self.qlev.items():
            best = None
            for g in GAINS:
                if g < self.min_gain or self.qprod[w] * g > limit:
                    continue
                ops, div, var, n = [], 1.0, w / 12.0, w
                for m in q:
                    n //= 2
                    if m * g / div <= limit:
                        ops.append("sum")
                    else:
                        ops.append("avg"); div *= 2
                        var += n * (1 / 12 + 1 / 16) * div * div
                if g < 1 and self.min_gain >= 1:
                    continue
                cost = np.sqrt(var) / g
                if best is None or cost < best[0]:
                    best = (cost, g, ops)
            if best is None:
                g = max(self.min_gain, GAINS[0])
                best = (0, g, ["avg"] * len(q))
            self.plan[w] = (best[1], best[2])

    def get(self, w):
        if w in self.plan:
            return self.plan[w]
        ws = sorted(self.plan)
        big = [x for x in ws if x >= w]
        n = int(np.log2(w))
        if big:
            g, o = self.plan[big[0]]
            return g, o[len(o) - n:]
        g, o = self.plan[ws[-1]]                 # wider than calibrated: exact sums first
        return g, ["sum"] * (n - len(o)) + o


class GPUModel:
    """Same interface as model.FloatModel; records de-quantised intermediates under the
    same names (converted back to the float model's conventions), so the two can be
    compared op by op.

    cal: {"amax": site -> float, "vec": site -> per-element absmax, "win": (l, h) ->
    (largest per-token max score, smallest per-token max score)}, from float runs.

    Options
      alpha   per-channel smoothing strength (SmoothQuant): activations are divided and
              weight columns multiplied by s_k = amax_x_k^a / amax_w_k^(1-a).  Where the
              producer of the activation has per-row output scales (v, h3, q, k) this is
              free; in front of an RMSNorm it costs one elementwise pass.  0 = off.
      dot4    4 products per pixel summed in the combiners (DOT3 + alpha) instead of one
      win     softmax window: scores further than this below the token's max are clamped
      clip    fraction of calibration products / partial sums allowed to saturate
    """

    def __init__(self, cfg, w, cal, hw=None, opts=None):
        self.cfg, self.hw, self.cal = cfg, hw or G.HW(), cal
        self.o = dict(margin=1.0, per_row=True, clip=1e-4, alpha=0.75, dot4=True, win=12.0,
                      head_units=True, score_expand=True)
        self.o.update(opts or {})
        self.log = G.PassLog()
        self.plans, self.luts = {}, {}
        self.calib_mode = False
        c = cfg
        hs, L, n = c.head_size, c.n_layers, c.dim
        isq = 1.0 / np.sqrt(hs)
        A, V = cal["amax"], cal["vec"]
        al = self.o["alpha"]
        eps = 1e-8

        def smooth(xv, Wcol):
            if al == 0:
                return np.ones_like(xv)
            s = np.maximum(xv, eps) ** al / np.maximum(Wcol, eps) ** (1 - al)
            return s / np.exp(np.mean(np.log(s)))

        def colmax(*Ms):
            return np.max(np.concatenate([np.abs(M) for M in Ms], axis=0), axis=0)

        def swap_rows(Wm):            # rows giving q_sw: q_sw[2i] = -q[2i+1], q_sw[2i+1] = q[2i]
            S = np.empty_like(Wm)
            S[0::2] = -Wm[1::2]
            S[1::2] = Wm[0::2]
            return S

        W, self.fac, U = {}, {}, {}    # matrices, recovery factors, units
        m = self.o["margin"]

        def unit_of(v):
            return s8_unit(np.max(v) * m)

        prev = "emb"
        for l in range(L):
            P = f"L{l}."
            ga, gf = w["rms_att"][l], w["rms_ffn"][l]
            Wq = w["wq"][l] * ga[None, :] * isq
            Wk = w["wk"][l] * ga[None, :]
            Wv = w["wv"][l] * ga[None, :]
            Wo = w["wo"][l].astype(np.float64)
            # q/k balance: per kv channel c (pair-tied for RoPE), q*c, k/c: scores unchanged
            grp = np.arange(n) // hs // c.kv_mul * hs + np.arange(n) % hs   # q ch -> kv ch
            qa = np.zeros(c.kv_dim)
            np.maximum.at(qa, grp, V[P + "q_rope"] * isq)
            ka = V[P + "k_rope"].astype(np.float64)
            # RoPE mixes each (2i, 2i+1) pair, so balance pair maxima
            qp = np.repeat(np.maximum(qa[0::2], qa[1::2]), 2)
            kp = np.repeat(np.maximum(ka[0::2], ka[1::2]), 2)
            cc = np.sqrt(np.maximum(kp, eps) / np.maximum(qp, eps)) if al else np.ones(c.kv_dim)
            cq = cc[grp]
            Wq, Wk = Wq * cq[:, None], Wk / cc[:, None]
            # v rows / s_v, wo columns * s_v (per kv channel, shared by its q heads)
            xa = np.zeros(c.kv_dim); np.maximum.at(xa, grp, V[P + "att_out"])
            wa = np.zeros(c.kv_dim); np.maximum.at(wa, grp, np.abs(Wo).max(axis=0))
            sv = smooth(xa, wa)
            Wv, Wo = Wv / sv[:, None], Wo * sv[grp][None, :]
            # attention-input smoothing (an extra pass x/s before the RMSNorm normalise)
            sa = smooth(V[P + "attn_norm_n"], colmax(Wq, Wk, Wv))
            Wq, Wk, Wv = Wq * sa, Wk * sa, Wv * sa
            W[P + "q"] = np.concatenate([Wq, swap_rows(Wq)])
            W[P + "k"] = np.concatenate([Wk, swap_rows(Wk)])
            W[P + "v"], W[P + "wo"] = Wv, Wo
            self.fac[P + "attn_s"] = 1.0 / sa
            U[P + "attn_x"] = unit_of(V[prev] / sa)
            U[P + "attn_norm_n"] = unit_of(V[P + "attn_norm_n"] / sa)
            # q / k: one unit per head (per kv head for k), free: the rescale pass has a
            # constant per row anyway
            def per_head(v, nh):
                hm = np.abs(v).reshape(nh, hs).max(axis=1) if self.o["head_units"] else np.full(nh, np.abs(v).max())
                return np.repeat(np.maximum(hm * m, 1e-12) / 127.0, hs)
            U[P + "q_both"] = np.tile(per_head(V[P + "q"] * isq * cq, c.n_heads), 2)
            U[P + "k_both"] = np.tile(per_head(V[P + "k"] / cc, c.n_kv_heads), 2)
            U[P + "v"] = unit_of(V[P + "v"] / sv)
            U[P + "q_rope_s"] = per_head(V[P + "q_rope"] * isq * cq, c.n_heads)
            U[P + "k_rope"] = per_head(V[P + "k_rope"] / cc, c.n_kv_heads)
            U[P + "att_out"] = unit_of(V[P + "att_out"] / sv[grp])
            U[P + "wo"] = unit_of(V[P + "wo"])
            U[P + "x_mid"] = unit_of(V[P + "x_mid"])
            self.fac[P + "attn_norm"] = sa * ga
            self.fac[P + "q"] = 1.0 / (isq * cq)
            self.fac[P + "k"] = cc
            self.fac[P + "v"] = sv
            self.fac[P + "att_out"] = sv[grp]
            # FFN: h3 rows / s_sw, w2 columns * s_sw; input smoothing before the norm
            W1 = w["w1"][l] * gf[None, :]
            W3 = w["w3"][l] * gf[None, :]
            W2 = w["w2"][l].astype(np.float64)
            ssw = smooth(V[P + "swiglu"], np.abs(W2).max(axis=0))
            W3, W2 = W3 / ssw[:, None], W2 * ssw[None, :]
            sf = smooth(V[P + "ffn_norm_n"], colmax(W1, W3))
            W1, W3 = W1 * sf, W3 * sf
            W[P + "h1"], W[P + "h3"], W[P + "w2"] = W1, W3, W2
            self.fac[P + "ffn_s"] = 1.0 / sf
            U[P + "ffn_x"] = unit_of(V[P + "x_mid"] / sf)
            U[P + "ffn_norm_n"] = unit_of(V[P + "ffn_norm_n"] / sf)
            U[P + "h1"] = unit_of(V[P + "h1"])
            U[P + "h3"] = unit_of(V[P + "h3"] / ssw)
            U[P + "swiglu"] = unit_of(V[P + "swiglu"] / ssw)
            U[P + "w2"] = unit_of(V[P + "w2"])
            U[P + "x_out"] = unit_of(V[P + "x_out"])
            self.fac[P + "ffn_norm"] = sf * gf
            self.fac[P + "h3"] = ssw
            self.fac[P + "swiglu"] = ssw
            prev = P + "x_out"
        Wc = w["wcls"] * w["rms_final"][None, :]
        scl = smooth(V["final_norm_n"], np.abs(Wc).max(axis=0))
        W["cls"] = Wc * scl
        self.fac["final_s"] = 1.0 / scl
        self.fac["final_norm"] = scl * w["rms_final"]
        U["final_x"] = unit_of(V[prev] / scl)
        U["final_norm_n"] = unit_of(V["final_norm_n"] / scl)
        U["logits"] = unit_of(V["logits"])
        U["emb"] = s8_unit(np.abs(w["emb"]).max())
        self.U = U
        # weights as E8 textures (odd codes 2u-255) with a per-row unit
        self.Wu, self.Wunit, self.Wf = {}, {}, {}
        for k, M in W.items():
            M = np.asarray(M, np.float64)
            if self.o["per_row"]:
                un = np.maximum(np.abs(M).max(axis=1), 1e-12) / 255.0
            else:
                un = np.full(M.shape[0], np.abs(M).max() / 255.0)
            self.Wu[k] = quant(M / un[:, None], 1.0, "E8")
            self.Wunit[k] = un
            self.Wf[k] = M
        self.half_range = set()
        self.emb_u = quant(w["emb"], U["emb"])
        cos, sin = rope_tables(c)
        self.trig_unit = 1.0 / 255.0                                     # E8: +-1 exact
        self.cos_u = quant(np.repeat(cos, 2, axis=1), self.trig_unit, "E8")
        self.sin_u = quant(np.repeat(sin, 2, axis=1), self.trig_unit, "E8")
        self.reset()

    def reset(self):
        c = self.cfg
        self.kc = np.full((c.n_layers, c.seq_len, c.kv_dim), 128, np.uint8)
        self.vc = np.full((c.n_layers, c.seq_len, c.kv_dim), 128, np.uint8)

    def unit(self, site):
        return self.U[site]

    def plan(self, name):
        if name not in self.plans:
            self.plans[name] = DotPlan(name, self.o["clip"], 0.5 if name in self.Wu else 0.25)
        return self.plans[name]

    def finish_calibration(self):
        for p in self.plans.values():
            p.finish()
        # dot4 matrices whose best gain is 1/2: store the weights with codes in +-127 (one
        # bit less) and run at gain 1 -- the same products, one rounding, exact re-bias
        if self.o["dot4"]:
            for name in self.Wu:
                p = self.plans.get(name)
                if p is None:
                    continue
                for w_, (g, ops) in list(p.plan.items()):
                    if g < 1:
                        un = self.Wunit[name] * 2.0
                        Wf = self.Wf[name]
                        self.Wu[name] = quant(Wf / un[:, None], 1.0, "E8")
                        self.Wunit[name] = un
                        p.plan[w_] = (1, ops)
                        self.half_range.add(name)

    # ------------------------------------------------------------------------------------
    def dot(self, name, M, x, out_unit, out_off=0.0, mask_fn=None, k4=None, expand=False):
        """rows of M (Q, E8 weights or S8 cache, unit per row) . x (Q) -> Q S8 [rows].
        Passes: product (dot4: 4 MACs a pixel), log2 reductions, rescale."""
        hw, log, O = self.hw, self.log, self.hw.one
        rows, n = M.u.shape
        if k4 is None:
            k4 = 4 if self.o["dot4"] else 1
        npad = max(pow2(n), k4)
        p = self.plan(name)
        if expand:
            # S8 operands read with EXPAND_NORMAL: register 2y+1 (4x finer products than
            # HALF_BIAS).  sum (2a+1)(2b+1) = 4 sum ab + 2 sum a + 2 sum b + n: the sum-b
            # (per row of M) term is removed below, the sum-a term is the same for every row
            rm, rx = hw.ex_of(M.u), hw.ex_of(x.u)
            u_m, u_x = M.unit / 2.0, x.unit / 2.0
            rowcorr = -(rm.sum(1) - 0)                  # -(sum of row registers)
        else:
            rm, rx = M.reg(hw), x.reg(hw)
            u_m, u_x = M.unit, x.unit
        if npad != n:                                    # zero registers: the padding texels
            rm = np.concatenate([rm, np.zeros((rows, npad - n), np.int64)], axis=1)
            rx = np.concatenate([rx, np.zeros(npad - n, np.int64)])
        rows_px = (rows + 3) // 4
        W = npad // k4
        if k4 == 4:      # one row per pixel: four colour-masked passes fill R, G, B, A
            for _ in range(4):
                log.add(name, "product(dot4)", rows_px * W)
        else:            # four rows per pixel (one per channel), one MAC each
            log.add(name, "product", rows_px * W)
        um = np.broadcast_to(np.asarray(u_m, np.float64), (rows,))
        if self.calib_mode:
            P = (rm * rx[None, :]).reshape(rows, W, k4).sum(-1) / O
            real = P.sum(1) * O * um * u_x
            if expand:
                real = (P.sum(1) * O + rowcorr) * um * u_x
            keep = mask_fn(real) if mask_fn is not None else np.ones(rows, bool)
            if keep.any():
                lev, cur, w_ = [], P[keep], W
                while w_ > 1:
                    cur = cur[:, :w_ // 2] + cur[:, w_ // 2:w_]; w_ //= 2
                    lev.append(cur)
                p.observe(P[keep], lev)
            for _ in range(int(np.log2(W))):
                log.add(name, "reduce", rows_px * W)
            log.add(name, "rescale", rows_px)
            return Q(quant(real - out_off, out_unit), out_unit, "S8", out_off)
        g, ops = p.get(W)
        if k4 == 4:
            g = max(g, 1)                # (gain 1/2 matrices were re-stored at half range)
            img = pass_dot4(hw, rm.reshape(rows, W, 4), rx.reshape(1, W, 4), g)
        else:
            img = pass_mul(hw, rm, rx[None, :], g, "S8")
        yf = tree(hw, img, ops, "S8", log, name, rows_px)
        unit_y = O * um * u_x / g * 2 ** ops.count("avg")       # real per step of yf
        bias = tree_bias(hw, ops, 0.0)                             # expected offset of yf
        cfl, Gn = const_for(hw, unit_y, out_unit)                # rescale constant per row
        cb = byte_near(cfl)
        corr = bias * np.mean(cb.astype(np.float64) * Gn / O)    # in output steps
        ry = hw.hb_of(yf)
        if expand:
            # per-row correction: a byte per key written with the key (exact sum of its
            # registers, in yf steps, rounded), added in this same stage as C*D
            ry = ry + np.round(rowcorr * g / (O * 2 ** ops.count("avg"))).astype(np.int64)
        out = pass_mul(hw, ry, hw.tex(cb), Gn, "S8",
                       np.round(out_off / np.asarray(out_unit) + corr))
        log.add(name, "rescale", rows_px)
        return Q(out, out_unit, "S8", out_off)

    def matvec(self, name, x, site_out=None):
        M = Q(self.Wu[name], self.Wunit[name], "E8")
        return self.dot(name, M, x, self.unit(site_out or name), k4=4 if self.o["dot4"] else 1)

    def scale_vec(self, name, x, vec, out_unit):
        """x * vec (constant per-element texture, positive, U8) -> S8 at out_unit:
        out = y*c*g/255 -> c = vec * 255 * x.unit / (g * out_unit)."""
        hw = self.hw
        for g in GAINS[1:]:
            c = vec * hw.one * x.unit / (g * out_unit)
            if np.max(c) <= 255.0:
                break
        out = pass_mul(hw, x.reg(hw), hw.tex(byte_near(c)), g, "S8")
        self.log.add(name, "x*const", (len(out) + 3) // 4)
        return Q(out, out_unit)

    def mul(self, name, a, b, target_unit):
        """a*b (Q) -> S8, power-of-two gain giving the finest unit >= target."""
        base = self.hw.one * np.asarray(a.unit) * np.asarray(b.unit)
        ratio = float(np.min(base / np.asarray(target_unit)))
        g = GAINS[1]
        for gg in GAINS[1:]:
            if ratio / gg >= 0.999:
                g = gg
        out = pass_mul(self.hw, a.reg(self.hw), b.reg(self.hw), g, "S8")
        self.log.add(name, "mul", (len(out) + 3) // 4)
        return Q(out, base / g)

    def add(self, name, a, b, target_unit):
        """a + b (S8) -> S8 at target unit: (ya*ca + yb*cb)*Gn/255, ca/cb constant colours."""
        hw = self.hw
        for Gn in GAINS[1:]:
            ca = hw.one * np.asarray(a.unit) / (Gn * np.asarray(target_unit))
            cb = hw.one * np.asarray(b.unit) / (Gn * np.asarray(target_unit))
            if max(np.max(ca), np.max(cb)) <= 255.0:
                break
        # (with per-head units the constants differ per head: one draw per head)
        ca, cb = byte_near(ca), byte_near(cb)
        if ca.size == 1:
            ca, cb = ca[0], cb[0]
        s0, s1 = gain_stages(Gn)
        r = stage(hw, hw.hb_of(a.u), hw.tex(ca), hw.hb_of(b.u), hw.tex(cb), scale=s0)
        out = rebias(hw, r, s1)
        self.log.add(name, "add", (len(out) + 3) // 4)
        return Q(out, target_unit)

    # ------------------------------------------------------------------------------------
    def rmsnorm(self, name, x, xs, out_unit):
        """x (S8 residual) -> xs * rsqrt(mean(x^2) + eps), xs = x/s (smoothed copy).
        Passes: square (U8), log2(n) reductions, normalise: tex0 = xs, tex1 = the sum byte
        read as INDEX8 through an rsqrt palette."""
        hw, log, O = self.hw, self.log, self.hw.one
        n = len(x.u)
        r = x.reg(hw)
        p = self.plan(name + ".sumsq")
        npad = pow2(n)
        if self.calib_mode:
            Pp = np.concatenate([r * r / O, np.zeros(npad - n)])[None, :]
            lev, cur, w_ = [], Pp, npad
            while w_ > 1:
                cur = cur[:, :w_ // 2] + cur[:, w_ // 2:w_]; w_ //= 2
                lev.append(cur)
            p.observe(Pp, lev)
            ms = float(np.sum(x.value(hw) ** 2) / n)
            self.luts[name + ".msmin"] = min(self.luts.get(name + ".msmin", 1e30), ms)
            for _ in range(int(np.log2(npad)) + 2):
                log.add(name, "rms", 1)
            return Q(quant(xs.value(hw) / np.sqrt(ms + 1e-5), out_unit), out_unit)
        g, ops = p.get(npad)
        sq = np.zeros(npad, np.uint8)
        sq[:n] = pass_mul(hw, r, r, g, "U8")
        log.add(name, "square", (n + 3) // 4)
        s = tree(hw, sq[None, :], ops, "U8", log, name, 1)[0]
        unit_s = O * x.unit ** 2 / g * 2 ** ops.count("avg")   # sum of x^2 per step of s
        key = name + ".lut"
        if key not in self.luts:
            # palette (host, once): entry i -> rb with out = y_xs * rb * Gn / 255 = y_out
            # rb = rsqrt(i*unit_s/n + eps) * xs.unit * 255 / (Gn * out_unit)
            idx = np.arange(256)
            rs = 1.0 / np.sqrt(idx * unit_s / n + 1e-5)
            msmin = self.luts.get(name + ".msmin", 0.0) * 0.5
            imin = int(np.clip(np.floor(msmin * n / unit_s), 1, 255))
            for Gn in GAINS[1:]:
                rb = rs * xs.unit * O / (Gn * out_unit)
                if rb[imin:].max() <= 255.0:
                    break
            self.luts[key] = (byte_near(np.clip(rb, 0, 255)), Gn)
        lut, Gn = self.luts[key]
        rbyte = palette(np.array([s]), lut)[0]
        out = pass_mul(hw, xs.reg(hw), np.full(n, hw.tex(rbyte)), Gn, "S8")
        log.add(name, "normalise(palette)", (n + 3) // 4)
        return Q(out, out_unit)

    def norm_block(self, name, x, s_key, x_site, out_site):
        xs = self.scale_vec(name + ".smooth", x, self.fac[s_key], self.unit(x_site))
        return self.rmsnorm(name, x, xs, self.unit(out_site))

    # ------------------------------------------------------------------------------------
    def attention(self, l, q, pos, R):
        hw, log, c, O = self.hw, self.log, self.cfg, self.hw.one
        hs, T = c.head_size, pos + 1
        Tp = pow2(T)
        ku, vu = self.unit(f"L{l}.k_rope"), self.unit(f"L{l}.v")
        win = self.o["win"]
        outs, probs = [], []
        nl = int(np.log2(Tp))
        for h in range(c.n_heads):
            g = h // c.kv_mul
            hi, lo = self.cal["win"][(l, h)]
            lo = lo - win
            su = (hi - lo) / 255.0 * self.o["margin"]          # per-head score window
            off = (hi + lo) / 2.0
            qh = Q(q.u[h * hs:(h + 1) * hs], q.unit[h * hs])
            K = Q(self.kc[l, :T, g * hs:(g + 1) * hs], ku[g * hs])
            if self.o.get("exact_scores"):    # experiment: no combiner rounding in q.K
                real = (K.reg(hw) * qh.reg(hw)[None, :]).sum(1) * K.unit * qh.unit
                sc = Q(quant(real - off, su), su, "S8", off)
            else:
                sc = self.dot(f"L{l}.scores", K, qh, su, off,
                              mask_fn=lambda s: s >= s.max() - win, k4=1,
                              expand=self.o["score_expand"])
            sb = np.zeros(Tp, np.uint8); sb[:T] = sc.u
            m = tree(hw, sb[None, :], ["max"] * nl, "S8", log, f"L{l}.softmax", 1)[0]
            # d = m - s >= 0 as U8, exact: HALF_BIAS(m)*ONE + HALF_BIAS(s)*(-ONE)
            d = final(hw, stage(hw, hw.hb_of(np.full(T, m)), O, hw.hb_of(sc.u), -O))
            log.add(f"L{l}.softmax", "sub", (T + 3) // 4)
            dpad = np.full(Tp, 255, np.uint8); dpad[:T] = d
            lut_e = self._lut_exp(su)
            e0 = palette(dpad, lut_e)
            ex = tree(hw, e0[None, :], ["sum"] * nl, "U8", log, f"L{l}.softmax", 1)[0]
            av = tree(hw, e0[None, :], ["avg"] * nl, "U8", log, f"L{l}.softmax", 1)[0]
            lse = blend(np.array([self._lut_lse(su, 0)[ex]]),
                        np.array([self._lut_lse(su, nl)[av]]), "MAX")[0]
            d2 = pass_pair(hw, dpad, np.full(Tp, lse, np.uint8), "sum", "U8")
            log.add(f"L{l}.softmax", "add_lse", (Tp + 3) // 4)
            pq = Q(palette(d2, lut_e), 1.0 / 255.0, "U8")      # p = e^(s - m - lse)
            probs.append(pq.value(hw)[:T])
            Vt = np.full((hs, Tp), 128, np.uint8)
            Vt[:, :T] = self.vc[l, :T, g * hs:(g + 1) * hs].T
            o = self.dot(f"L{l}.pv", Q(Vt, vu), pq, self.unit(f"L{l}.att_out"), k4=1)
            outs.append(o.u)
        R[f"L{l}.att_p"] = np.concatenate(probs)
        return Q(np.concatenate(outs), self.unit(f"L{l}.att_out"))

    def _lut_exp(self, su):
        key = ("exp", su)
        if key not in self.luts:
            d = np.arange(256)
            e = np.clip(np.round(255.0 * np.exp(-d * su)), 0, 255).astype(np.uint8)
            e[255] = 0                      # padding / clamped-low scores
            self.luts[key] = e
        return self.luts[key]

    def _lut_lse(self, su, A):
        """sum byte -> log(sum e) in score steps.  A = 0: the exact (saturating) tree;
        A > 0: the all-average tree, made a lower bound (it rounds by up to A/2 steps).
        A MAX blend of the two is right whether or not the exact one saturated."""
        key = ("lse", su, A)
        if key not in self.luts:
            i = np.arange(256, dtype=np.float64)
            s = np.maximum(i - 0.5 * A, 0.5) * 2 ** A / 255.0
            v = np.log(np.maximum(s, 1e-9)) / su
            self.luts[key] = np.clip(np.round(v), 0, 255).astype(np.uint8)
        return self.luts[key]

    # ------------------------------------------------------------------------------------
    def rope(self, name, a, a_sw, pos, out_unit):
        n = len(a.u)
        cq = Q(self.cos_u[pos, :n], self.trig_unit, "E8")
        sq = Q(self.sin_u[pos, :n], self.trig_unit, "E8")
        m1 = self.mul(name + ".rope", a, cq, out_unit)
        m2 = self.mul(name + ".rope", a_sw, sq, out_unit)
        return self.add(name + ".rope", m1, m2, out_unit)

    def swiglu(self, name, h1, h3, out_unit):
        """silu(h1) through a palette (E8 codes, unit chosen so the product lands on
        out_unit with a power-of-two gain) times h3."""
        hw = self.hw
        key = (name, "silu")
        if key not in self.luts:
            yv = hw.hb_of(np.arange(256)).astype(np.float64) * h1.unit
            sv = yv / (1.0 + np.exp(-yv))
            for g in GAINS[1:]:
                unit_s = out_unit * g / (hw.one * h3.unit)
                if np.abs(sv).max() / unit_s <= 255.0:
                    break
            self.luts[key] = (quant(sv, unit_s, "E8"), g)
        lut, g = self.luts[key]
        s = palette(h1.u, lut)
        out = pass_mul(hw, hw.ex_of(s), h3.reg(hw), g, "S8")
        self.log.add(name, "silu(palette)*h3", (len(out) + 3) // 4)
        return Q(out, out_unit)

    # ------------------------------------------------------------------------------------
    def forward(self, token, pos, rec=None):
        hw, c = self.hw, self.cfg
        R = rec if rec is not None else {}
        f = self.fac
        hs, L, n = c.head_size, c.n_layers, c.dim
        x = Q(self.emb_u[token], self.unit("emb"))      # texcoords set to the token's row
        R["emb"] = x.value(hw)
        for l in range(L):
            P = f"L{l}."
            h = self.norm_block(P + "attn_norm", x, P + "attn_s", P + "attn_x", P + "attn_norm_n")
            R[P + "attn_norm"] = h.value(hw) * f[P + "attn_norm"]
            qq = self.matvec(P + "q", h, P + "q_both")
            kk = self.matvec(P + "k", h, P + "k_both")
            v = self.matvec(P + "v", h)
            q, qs = Q(qq.u[:n], qq.unit[:n]), Q(qq.u[n:], qq.unit[n:])
            k, ks = Q(kk.u[:c.kv_dim], kk.unit[:c.kv_dim]), Q(kk.u[c.kv_dim:], kk.unit[c.kv_dim:])
            R[P + "q"], R[P + "k"] = q.value(hw) * f[P + "q"], k.value(hw) * f[P + "k"]
            R[P + "v"] = v.value(hw) * f[P + "v"]
            q = self.rope(P + "q", q, qs, pos, self.unit(P + "q_rope_s"))
            k = self.rope(P + "k", k, ks, pos, self.unit(P + "k_rope"))
            R[P + "q_rope"], R[P + "k_rope"] = q.value(hw) * f[P + "q"], k.value(hw) * f[P + "k"]
            self.kc[l, pos], self.vc[l, pos] = k.u, v.u
            self.log.add(P + "kv", "cache write", 2 * ((c.kv_dim + 3) // 4))
            att = self.attention(l, q, pos, R)
            R[P + "att_out"] = att.value(hw) * f[P + "att_out"]
            o = self.matvec(P + "wo", att)
            R[P + "wo"] = o.value(hw)
            x = self.add(P + "resid1", x, o, self.unit(P + "x_mid"))
            R[P + "x_mid"] = x.value(hw)
            h = self.norm_block(P + "ffn_norm", x, P + "ffn_s", P + "ffn_x", P + "ffn_norm_n")
            R[P + "ffn_norm"] = h.value(hw) * f[P + "ffn_norm"]
            h1 = self.matvec(P + "h1", h)
            h3 = self.matvec(P + "h3", h)
            R[P + "h1"], R[P + "h3"] = h1.value(hw), h3.value(hw) * f[P + "h3"]
            sw = self.swiglu(P + "swiglu", h1, h3, self.unit(P + "swiglu"))
            R[P + "swiglu"] = sw.value(hw) * f[P + "swiglu"]
            d = self.matvec(P + "w2", sw)
            R[P + "w2"] = d.value(hw)
            x = self.add(P + "resid2", x, d, self.unit(P + "x_out"))
            R[P + "x_out"] = x.value(hw)
        h = self.norm_block("final_norm", x, "final_s", "final_x", "final_norm_n")
        R["final_norm"] = h.value(hw) * f["final_norm"]
        lg = self.matvec("cls", h, "logits")
        R["logits"] = lg.value(hw)
        R["logit_bytes"] = lg.u
        nv = len(lg.u)
        top = tree(hw, np.pad(lg.u, (0, pow2(nv) - nv))[None, :],
                   ["max"] * int(np.log2(pow2(nv))), "U8", self.log, "argmax", 1)[0]
        self.log.add("argmax", "equal->index", (nv + 3) // 4)
        R["argmax"] = int(np.nonzero(lg.u == top)[0][0])
        return R["logits"]
