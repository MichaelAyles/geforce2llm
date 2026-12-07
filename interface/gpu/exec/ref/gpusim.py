"""Bit-level model of the NV11 (Celsius) pixel pipeline pieces the LLM uses.

Everything is integer.  Register-combiner values are integers in units of 1/255 with
1.0 = 255, clamped to [-255, +255] (the NV_register_combiners spec, issue "precision":
"NV10 does the computations as 9-bit signed fixed point"; the unit and the rounding were
MEASURED on the card, see HW).  What is not yet measured (the x2/x4/x1/2 output scale,
general-stage sums beyond +-1) is a parameter of `HW`, and compare.py runs the
alternatives; LLM_ON_NV11.md lists the tables that settle them.

Pieces modelled
  texel -> register         HW.tex(u)
  input mappings            map_in(): the 8 mappings of NV_register_combiners table 4
  general combiner stage    stage(): AB, CD, AB+CD, AB.CD dot (RGB), bias -0.5, scale
                            1/2, 1, 2, 4, clamp [-1, 1]
  final combiner            final(): clamp to [0, 1] and convert to an 8-bit channel
  blending                  blend(): ADD (saturating), REVERSE_SUBTRACT, MIN, MAX
  palette textures          palette(): INDEX8 texel -> 256-entry table (a LUT)
  pass accounting           every pass is logged with its pixel count, for timing

Arrays carry channels in the last axis where it matters (RGBA = 4 parallel values); for
elementwise use the channel axis is just folded into the element axis, since every
channel goes through the same arithmetic (only DOT3 mixes channels: the dot4 matvec uses it).
"""
import numpy as np

# input mappings (NV_register_combiners table 4)
UNSIGNED_IDENTITY, UNSIGNED_INVERT, EXPAND_NORMAL, EXPAND_NEGATE, \
    HALF_BIAS_NORMAL, HALF_BIAS_NEGATE, SIGNED_IDENTITY, SIGNED_NEGATE = range(8)


class HW:
    """Precision model of the register combiners.

    Default = what was MEASURED on the card (interface/gpu/measurements/, fitted bit-exactly
    on all 65536 entries of modulate_r.npy and dot3_r.npy; `python3 gpusim.py` re-checks):
      registers are integers in units of 1/255, clamped to [-255, 255] (9-bit signed);
      a texel u is the register u; EXPAND_NORMAL(u) = 2u - 255; HALF_BIAS_NEGATE(0) = +128
      (0.5 rounds up); ONE = 255;
      the sum of a stage's products (AB, AB+CD, DOT3) is formed exactly and rounded ONCE
      to nearest: r = floor((2*sum + 255) / 510);
      the output byte is the register clamped to [0, 255].
    Not yet measured (parameters, see LLM_ON_NV11.md "measure next"):
      prescale   True: the x2/x4/x1/2 output scale is applied after the rounding (worst
                 case); False (default): before it, rounded once (as the spec's formula)
      half_round rounding of x1/2 (default: to nearest, half up)
      HALF_BIAS_NORMAL(u) = u - 128 (assumed: consistent with HALF_BIAS_NEGATE(0) = 128)

    model='plain256' keeps the earlier guess (units 1/256, 1.0 = 256) for comparison.
    """

    def __init__(self, model="measured", prescale=False, half_round="nearest", prod_round="nearest"):
        self.model, self.prescale, self.half_round, self.prod_round = model, prescale, half_round, prod_round
        self.one = 255 if model == "measured" else 256
        self.half = 128

    def __repr__(self):
        return f"HW(model={self.model}, prescale={self.prescale}, half_round={self.half_round}, prod_round={self.prod_round})"

    def tex(self, u):
        return np.asarray(u, dtype=np.int64)

    def to8(self, r):
        return np.clip(np.asarray(r, dtype=np.int64), 0, 255).astype(np.uint8)

    def hb_of(self, u):          # HALF_BIAS_NORMAL of a texel
        return self.tex(u) - self.half

    def ex_of(self, u):          # EXPAND_NORMAL of a texel
        return 2 * self.tex(u) - self.one


def _div(num, den, mode):
    """num/den rounded per mode (den > 0)."""
    num = np.asarray(num, dtype=np.int64)
    if mode == "nearest":
        return np.floor_divide(2 * num + den, 2 * den)
    if mode == "floor":
        return np.floor_divide(num, den)
    q = np.abs(num) // den
    return np.sign(num) * q


def map_in(hw, r, m):
    """Register combiner input mapping on register values r."""
    r = np.asarray(r, dtype=np.int64)
    p = np.maximum(r, 0)
    O, H = hw.one, hw.half
    if m == UNSIGNED_IDENTITY: return p
    if m == UNSIGNED_INVERT:   return O - np.minimum(p, O)
    if m == EXPAND_NORMAL:     return 2 * p - O
    if m == EXPAND_NEGATE:     return O - 2 * p
    if m == HALF_BIAS_NORMAL:  return p - H
    if m == HALF_BIAS_NEGATE:  return H - p
    if m == SIGNED_IDENTITY:   return r
    if m == SIGNED_NEGATE:     return -r
    raise ValueError(m)


SCALES = {0.5: (1, 2), 1: (1, 1), 2: (2, 1), 4: (4, 1)}


def stage(hw, A, B, C=None, D=None, scale=1, bias=False, extra=None):
    """One general-combiner portion: (A*B [+ C*D] [+ extra products] [- 1/2]) * scale,
    rounded once, clamped to [-1, 1].  extra: exact sum of further products (DOT3 terms).
    Inputs are mapped register values; returns register values."""
    O = hw.one
    sn, sd = SCALES[scale]
    s = np.asarray(A, np.int64) * B
    if C is not None:
        s = s + np.asarray(C, np.int64) * D
    if extra is not None:
        s = s + extra
    if bias:
        s = s - hw.half * O
    if hw.prescale:
        s = _div(s, O, hw.prod_round)
        s = _div(s * sn, sd, hw.half_round) if sd > 1 else s * sn
    else:
        s = _div(s * sn, O * sd, hw.prod_round if sd == 1 else hw.half_round)
    return np.clip(s, -O, O)


def final(hw, r):
    """Final combiner passing spare0 through: unsigned clamp, then the 8-bit channel."""
    return hw.to8(np.maximum(r, 0))


def blend(dst, src, eq):
    """8-bit per channel blending, src/dst factors ONE, ONE."""
    d = dst.astype(np.int64); s = src.astype(np.int64)
    if eq == "ADD":    o = np.minimum(d + s, 255)
    elif eq == "REVSUB": o = np.maximum(d - s, 0)
    elif eq == "MIN":  o = np.minimum(d, s)
    elif eq == "MAX":  o = np.maximum(d, s)
    else: raise ValueError(eq)
    return o.astype(np.uint8)


def palette(u, lut):
    """INDEX8 texture: the texture unit returns lut[u]."""
    return np.asarray(lut, np.uint8)[np.asarray(u, np.int64)]


class PassLog:
    """Records every pass: what it is, how many pixels it covers, textures, blend."""

    def __init__(self):
        self.passes = []

    def add(self, op, kind, pixels, tex=2, blend=None, bpp=4):
        self.passes.append((op, kind, int(pixels), tex, blend, bpp))

    def clear(self):
        self.passes = []

    def totals(self):
        return len(self.passes), sum(p[2] for p in self.passes)


def check_measurements(path):
    """Reproduce the hardware tables (interface/gpu/measurements) with this model."""
    import os
    hw = HW()
    u = np.arange(256)
    X, Y = np.meshgrid(u, u)
    out = {}
    f = os.path.join(path, "modulate_r.npy")
    if os.path.exists(f):
        got = np.load(f)
        sim = final(hw, stage(hw, map_in(hw, X, UNSIGNED_IDENTITY), map_in(hw, Y, UNSIGNED_IDENTITY)))
        out["modulate"] = int((sim == got).sum())
    f = os.path.join(path, "dot3_r.npy")
    if os.path.exists(f):
        got = np.load(f)
        ex, ey = map_in(hw, X, EXPAND_NORMAL), map_in(hw, Y, EXPAND_NORMAL)
        e128 = map_in(hw, 128, EXPAND_NORMAL)
        d = stage(hw, ex, ey, extra=2 * e128 * e128)                 # DOT3: R + G + B terms
        one = map_in(hw, 0, UNSIGNED_INVERT)
        halfc = map_in(hw, 0, HALF_BIAS_NEGATE)
        r = stage(hw, d, halfc, one, halfc)                            # spare0*1/2 + 1*1/2
        out["dot3"] = int((final(hw, r) == got).sum())
    return out


if __name__ == "__main__":
    import sys, os
    p = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "measurements")
    for k, v in check_measurements(p).items():
        print(f"{k}: {v}/65536 entries match the hardware")
