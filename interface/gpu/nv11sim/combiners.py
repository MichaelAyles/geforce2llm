"""Register combiners of the NV11 (two general stages + the final combiner), decoded from the raw method words and
evaluated on numpy arrays of fragments.

Arithmetic (MEASURED, gpu/measurements + measure_rc.py, bit-exact on every 256x256 table; ported from
exec/simcard.py, which the card matches token for token):
  * registers are integers with 1.0 = 255, clamped to [-255, 255]; texture/constant inputs are 0..255;
  * the 8 input mappings act on the integer value (HALF = 128 exactly);
  * every product of one output (AB, CD, AB+CD, or a DOT3 sum) is summed exactly, the -0.5 bias is applied
    (as -128*255), the x1/2 x1 x2 x4 scale is applied, then ONE rounding to nearest (half up) back to 1.0 = 255,
    then the clamp;
  * the final combiner clamps its inputs to [0, 255], computes A*B + (1-A)*C with one rounding, adds D, clamps.
Channel order everywhere: index c = byte c of an A8R8G8B8 word = (B, G, R, A).
"""
import numpy as np

from common import SimUnsupported

O = 255
HALF = 128
REG = {0x0: "zero", 0x1: "c0", 0x2: "c1", 0x3: "fog", 0x4: "primary", 0x5: "secondary", 0x8: "tex0",
       0x9: "tex1", 0xC: "spare0", 0xD: "spare1", 0xE: "spare0_sec", 0xF: "ef"}
SCALE = {0: (1, 1), 1: (2, 1), 2: (4, 1), 3: (1, 2)}       # x1, x2, x4, x1/2 (numerator, denominator)


def mapping(r, m):
    p = np.maximum(r, 0)
    if m == 0:                      # UNSIGNED_IDENTITY
        return p
    if m == 1:                      # UNSIGNED_INVERT
        return O - np.minimum(p, O)
    if m == 2:                      # EXPAND_NORMAL
        return 2 * p - O
    if m == 3:                      # EXPAND_NEGATE
        return O - 2 * p
    if m == 4:                      # HALF_BIAS_NORMAL
        return p - HALF
    if m == 5:                      # HALF_BIAS_NEGATE
        return HALF - p
    if m == 6:                      # SIGNED_IDENTITY
        return r
    return -r                       # SIGNED_NEGATE


def round_scale(s, scale_field):
    sn, sd = SCALE[scale_field]
    den = O * sd
    r = np.floor_divide(2 * s * sn + den, 2 * den)
    return np.clip(r, -O, O)


def const_rgba(word, n):
    v = np.array([word & 255, word >> 8 & 255, word >> 16 & 255, word >> 24 & 255], np.int32)
    return np.broadcast_to(v, (n, 4))


def _input(regs, f, alpha_portion, where):
    src, use, m = f & 0xF, (f >> 4) & 1, f >> 5
    name = REG.get(src)
    if name is None or name in ("ef", "spare0_sec"):
        raise SimUnsupported(f"{where}: general-combiner input register {src:#x} ({name}) is not valid there")
    r = regs.get(name)
    if r is None:
        raise SimUnsupported(f"{where}: combiner input {name} is not available (texture unit disabled, or fog / "
                             f"interpolated colour, which the simulator does not model)")
    if alpha_portion:
        v = r[:, 3:4] if use else r[:, 0:1]          # alpha portion: alpha, or blue
    else:
        v = np.repeat(r[:, 3:4], 3, 1) if use else r[:, 0:3]
    return mapping(v, m)


def _portion(regs, inw, outw, alpha_portion, where):
    if outw & 0x4000:
        raise SimUnsupported(f"{where}: MUX output (RC_OUT bit 14) is not measured")
    A, B, C, D = (_input(regs, (inw >> (24 - 8 * k)) & 0xFF, alpha_portion, where) for k in range(4))
    cd_out, ab_out, sum_out = outw & 0xF, (outw >> 4) & 0xF, (outw >> 8) & 0xF
    cd_dot, ab_dot = bool(outw & 0x1000), bool(outw & 0x2000)
    bias = bool(outw & 0x8000)
    scale = (outw >> 16) & 3
    if alpha_portion and (cd_dot or ab_dot):
        raise SimUnsupported(f"{where}: DOT product flag in an alpha portion")
    ab = A * B
    cd = C * D
    if ab_dot:
        ab = np.repeat(ab.sum(1, keepdims=True), 3, 1)
    if cd_dot:
        cd = np.repeat(cd.sum(1, keepdims=True), 3, 1)
    if (ab_dot or cd_dot) and sum_out:
        raise SimUnsupported(f"{where}: a dot product with a SUM output (invalid per NV_register_combiners)")

    def fin(s):
        if bias:
            s = s - HALF * O
        return round_scale(s, scale)
    res = []
    if ab_out:
        res.append((ab_out, fin(ab)))
    if cd_out:
        res.append((cd_out, fin(cd)))
    if sum_out:
        res.append((sum_out, fin(ab + cd)))
    return res


OUT_OK = {0x4, 0x5, 0x8, 0x9, 0xC, 0xD}


def _stage(regs, ia, ic, oa, oc, n, k):
    rgb = _portion(regs, ic, oc, False, f"combiner {k} RGB")
    al = _portion(regs, ia, oa, True, f"combiner {k} alpha")
    for reg, v in rgb + al:
        if reg not in OUT_OK:
            raise SimUnsupported(f"combiner {k}: output register {reg:#x} not writable")
    for reg, v in rgb:
        name = REG[reg]
        cur = regs.get(name)
        cur = np.zeros((n, 4), np.int32) if cur is None else np.array(cur, np.int32)
        cur[:, 0:3] = v
        regs[name] = cur
    for reg, v in al:
        name = REG[reg]
        cur = regs.get(name)
        cur = np.zeros((n, 4), np.int32) if cur is None else np.array(cur, np.int32)
        cur[:, 3:4] = v
        regs[name] = cur


def _final(regs, f0, f1, n):
    def inp(f, alpha_portion, ef=None):
        src, use, m = f & 0xF, (f >> 4) & 1, f >> 5
        name = REG.get(src)
        if name == "ef":
            if ef is None:
                raise SimUnsupported("final combiner: E*F used as E or F")
            r = ef
        elif name == "spare0_sec":
            sp, sec = regs.get("spare0"), regs.get("secondary")
            r = sp if sec is None else np.minimum(np.maximum(sp, 0) + np.maximum(sec, 0), O)
        else:
            r = regs.get(name)
            if r is None:
                raise SimUnsupported(f"final combiner input {name} not available")
        if alpha_portion:
            v = r[:, 3:4] if use else r[:, 0:1]
        else:
            v = np.repeat(r[:, 3:4], 3, 1) if use else r[:, 0:3]
        v = np.clip(v, 0, O)
        if m == 1:
            return O - v
        if m != 0:
            raise SimUnsupported("final combiner: mapping other than unsigned identity / invert")
        return v
    E, F = inp(f1 >> 24 & 0xFF, False), inp(f1 >> 16 & 0xFF, False)
    ef = np.zeros((n, 4), np.int32)
    ef[:, 0:3] = np.floor_divide(2 * E * F + O, 2 * O)
    A, B, C, D = (inp((f0 >> (24 - 8 * k)) & 0xFF, False, ef) for k in range(4))
    rgb = np.floor_divide(2 * (A * B + (O - A) * C) + O, 2 * O) + D
    G = inp(f1 >> 8 & 0xFF, True, ef)
    out = np.empty((n, 4), np.int32)
    out[:, 0:3] = np.clip(rgb, 0, O)
    out[:, 3:4] = G
    return out


def stage_count(oc1):
    count = (oc1 >> 27) & 7
    stages = {3: 1, 5: 2}.get(count)
    if stages is None:
        raise SimUnsupported(f"RC_OUT_RGB(1) combiner count field {count} (only 3 = one, 5 = two are known)")
    return stages


def combine(words, regs, n):
    """words: the 12 method words (RC_IN_ALPHA0/1, RC_IN_RGB0/1, RC_COLOR0/1, RC_OUT_ALPHA0/1, RC_OUT_RGB0/1,
    RC_FINAL0/1). regs: dict of available input registers, (n, 4) int32 in BGRA order (tex0, tex1, primary,
    secondary). -> (n, 4) int32 fragment colour 0..255."""
    ia0, ia1, ic0, ic1, c0, c1, oa0, oa1, oc0, oc1, f0, f1 = words
    regs = dict(regs)
    regs["zero"] = np.zeros((n, 4), np.int32)
    regs["c0"], regs["c1"] = const_rgba(c0, n), const_rgba(c1, n)
    sp = np.zeros((n, 4), np.int32)
    if regs.get("tex0") is not None:
        sp[:, 3] = regs["tex0"][:, 3]           # spare0.alpha starts as texture 0's alpha (NV_register_combiners)
    regs["spare0"] = sp
    regs.setdefault("spare1", None)
    if regs["spare1"] is None:
        regs["spare1"] = np.zeros((n, 4), np.int32)
    stages = stage_count(oc1)
    _stage(regs, ia0, ic0, oa0, oc0, n, 0)
    if stages == 2:
        _stage(regs, ia1, ic1, oa1, oc1 & 0x07FFFFFF, n, 1)
    return _final(regs, f0, f1, n)


def inputs_used(words):
    """set of register names the programme reads (to know which texture units must be fetched)."""
    ia0, ia1, ic0, ic1, c0, c1, oa0, oa1, oc0, oc1, f0, f1 = words
    try:
        stages = stage_count(oc1)
    except SimUnsupported:
        stages = 2
    ins = [ia0, ic0] + ([ia1, ic1] if stages == 2 else []) + [f0, f1 & 0xFFFFFF00]
    used = set()
    for w in ins:
        for k in range(4):
            used.add(REG.get((w >> (8 * k)) & 0xF))
    if "spare0_sec" in used:
        used |= {"spare0", "secondary"}
    return used
