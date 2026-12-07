#!/usr/bin/env python3
"""Re-render every table measured on the card (interface/gpu/measurements/*.npy, made by measure.py and
measure_rc.py) through SimCard, with the same textures, the same raw combiner words and the same quad, and compare
all 65536 entries. Also checks the facts measure_more.py established (blend equations, INDEX8 palette byte order,
two palettes, B8 target, alpha test EQUAL).

  python3 test_measured.py
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))
import nv11  # noqa: E402
from passes import Pass, Target, Tex, Quad, Map, Programme  # noqa: E402
from simcard import SimCard  # noqa: E402

MEAS = os.path.join(os.path.dirname(HERE), "measurements")
W = H = 256
RT, T0, T1, PAL = nv11.RT_VRAM, nv11.TEX_VRAM[0], nv11.TEX_VRAM[1], nv11.PALETTE_VRAM


class RawProg(Programme):
    """A Programme given directly as the 12 raw words (what measure*.py sent)."""

    def __new__(cls, words):
        o = object.__new__(cls)
        object.__setattr__(o, "_w", tuple(words))
        return o

    def __init__(self, words):
        pass

    def words(self):
        return self._w


def words_set_combiners(mode):
    """nv11.Nv11.set_combiners' words, captured by running it against a recorder."""
    class Rec(nv11.Nv11):
        def __init__(self):
            self.got = []

        def mthd(self, s, m, *w):
            self.got.append(w)
    r = Rec()
    nv11.Nv11.set_combiners(r, mode)
    (ia0, ia1, ic0, ic1, c0, c1), (oa0, oa1, oc0, oc1, f0, f1) = r.got
    return ia0, ia1, ic0, ic1, c0, c1, oa0, oa1, oc0, oc1, f0, f1


SCALE_BITS = {1: 0, 2: 1 << 16, 4: 2 << 16, 0.5: 3 << 16}
MAP = {"u": nv11.MAP_UNSIGNED_IDENTITY, "ex": nv11.MAP_EXPAND_NORMAL, "hb": nv11.MAP_HALF_BIAS_NORMAL}
TABLES = {
    "mod_x2": ("u", "u", 2, False, None), "mod_x4": ("u", "u", 4, False, None),
    "mod_half": ("u", "u", 0.5, False, None),
    "sgn_x2": ("ex", "ex", 2, True, None), "sgn_half": ("ex", "ex", 0.5, True, None),
    "hb_mul": ("hb", "hb", 1, True, None), "hb_ex_mul": ("hb", "ex", 1, True, None),
    "sum_abcd": ("u", "u", 1, False, 85),
}


def words_measure_rc(m0, m1, scale, neg, const0):
    """measure_rc.combiners(), verbatim logic."""
    A = nv11.USE_ALPHA
    t0, t1 = nv11.rc_in(nv11.RC_TEX0, mapping=MAP[m0]), nv11.rc_in(nv11.RC_TEX1, mapping=MAP[m1])
    if const0 is None:
        ic0 = nv11.rc_inputs(t0, t1)
        oc0 = nv11.RC_OUT_AB_SPARE0 | SCALE_BITS[scale]
    else:
        ic0 = nv11.rc_inputs(t0, t1, t0, nv11.rc_in(nv11.RC_CONST0))
        oc0 = nv11.RC_OUT_SUM_SPARE0 | SCALE_BITS[scale]
    ia0, oa0 = nv11.rc_inputs(nv11.ONE_A, nv11.ONE_A), nv11.RC_OUT_AB_SPARE0
    if neg:
        ic1 = nv11.rc_inputs(nv11.rc_in(nv11.RC_SPARE0, mapping=nv11.MAP_SIGNED_NEGATE), nv11.ONE)
        oc1 = nv11.RC_OUT_AB_SPARE0 | nv11.RC_OUT_COUNT_2
        ia1, oa1 = nv11.rc_inputs(nv11.rc_in(nv11.RC_SPARE0, A), nv11.ONE_A), nv11.RC_OUT_AB_SPARE0
    else:
        ic1 = ia1 = oa1 = 0
        oc1 = nv11.RC_OUT_COUNT_1
    c0 = 0 if const0 is None else const0 * 0x01010101
    return ia0, ia1, ic0, ic1, c0, 0, oa0, oa1, oc0, oc1, nv11.FINAL0_SPARE0, nv11.FINAL1_SPARE0_ALPHA


def put_tex(card, off, texels):
    card.write_bytes(off, np.asarray(texels, np.uint32).astype("<u4").tobytes())


def render(card, words, blend="off", mask=0xF, alpha_test=None, target=None, tex=None, quad=None):
    tg = target or Target(RT, W * 4, W, H)
    tex = tex or (Tex(T0, W * 4, W, H), Tex(T1, W * 4, W, H))
    quad = quad or Quad(0, 0, W, H, Map(), Map())
    card.run(Pass("t", tg, RawProg(words), [quad], tex, blend, mask, alpha_test))


def read_rt(card, off=RT, w=W, h=H):
    return card.read_bytes(off, w * h * 4).view("<u4").reshape(h, w)


def main():
    card = SimCard()
    ok_all = True

    def report(name, ok, n):
        nonlocal ok_all
        ok_all &= ok == n
        print(f"  {name:28s} {ok:6d}/{n} {'OK' if ok == n else 'MISMATCH'}")

    x = np.arange(256)
    # measure.py: modulate and dot3 (tex = value in R, G, B; A = 255)
    print("measure.py tables:")
    put_tex(card, T0, [0xFF000000 | (xx << 16) | (xx << 8) | xx for yy in range(H) for xx in x])
    put_tex(card, T1, [0xFF000000 | (yy << 16) | (yy << 8) | yy for yy in range(H) for xx in x])
    render(card, words_set_combiners("modulate"))
    got = ((read_rt(card) >> 16) & 0xFF).astype(np.uint8)
    report("modulate_r", int((got == np.load(os.path.join(MEAS, "modulate_r.npy"))).sum()), 65536)
    put_tex(card, T0, [0xFF008080 | (xx << 16) for yy in range(H) for xx in x])
    put_tex(card, T1, [0xFF008080 | (yy << 16) for yy in range(H) for xx in x])
    render(card, words_set_combiners("dot3"))
    got = ((read_rt(card) >> 16) & 0xFF).astype(np.uint8)
    report("dot3_r", int((got == np.load(os.path.join(MEAS, "dot3_r.npy"))).sum()), 65536)

    print("measure_rc.py tables:")
    for name, (m0, m1, scale, signed, const0) in TABLES.items():
        f = os.path.join(MEAS, f"{name}.npy")
        if not os.path.exists(f):
            print(f"  {name}: no measurement")
            continue
        render(card, words_measure_rc(m0, m1, scale, False, const0))
        pos = ((read_rt(card) >> 16) & 0xFF).astype(np.int64)
        if signed:
            render(card, words_measure_rc(m0, m1, scale, True, const0))
            pos = pos - ((read_rt(card) >> 16) & 0xFF).astype(np.int64)
        report(name, int((pos == np.load(f)).sum()), 65536)

    # measure_more.py facts
    print("measure_more.py facts:")
    tex0w = words_measure_rc("u", "u", 1, False, None)
    A = nv11.USE_ALPHA
    pass_tex0 = list(tex0w)
    pass_tex0[2] = nv11.rc_inputs(nv11.rc_in(nv11.RC_TEX0), nv11.ONE)
    pass_tex0[0] = nv11.rc_inputs(nv11.rc_in(nv11.RC_TEX0, A), nv11.ONE_A)
    put_tex(card, T0, [(xx << 24) | (xx << 16) | (xx << 8) | xx for yy in range(H) for xx in x])
    X, Y = np.meshgrid(x, x)
    want = {"add": np.minimum(X + Y, 255), "max": np.maximum(X, Y), "min": np.minimum(X, Y),
            "rsub": np.maximum(Y - X, 0)}
    for mode, wv in want.items():
        card.write_bytes(RT, np.repeat(x.astype(np.uint8)[:, None], W * 4, 1).tobytes())   # row y = y
        render(card, pass_tex0, blend=mode, tex=(Tex(T0, W * 4, W, H), None))
        got = (read_rt(card) >> 16) & 0xFF
        report(f"blend {mode}", int((got == wv).sum()), 65536)
    # INDEX8 over bytes 0..255 with a palette: texel k = palette[byte k]
    pal = [(i << 24) | ((255 - i) << 16) | ((i ^ 0x5A) << 8) | ((7 * i) & 255) for i in range(256)]
    put_tex(card, PAL, pal)
    card.write_bytes(T0, bytes(range(256)))
    tg = Target(RT, 1024, 256, 1)
    render(card, pass_tex0, target=tg, tex=(Tex(T0, 256, 256, 1, "INDEX8", PAL), None),
           quad=Quad(0, 0, 256, 1, Map(), None))
    got = list(read_rt(card, RT, 256, 1)[0])
    report("INDEX8 palette byte order", sum(int(g) == p for g, p in zip(got, pal)), 256)
    # B8 target stores blue
    put_tex(card, T0, [(0x11 << 24) | (xx << 18) | (0x22 << 8) | 0x33 for yy in range(64) for xx in range(64)])
    render(card, pass_tex0, target=Target(RT, 64, 64, 64, "B8"), tex=(Tex(T0, 256, 64, 64), None),
           quad=Quad(0, 0, 64, 64, Map(), None))
    report("B8 stores blue", int((card.read_bytes(RT, 64) == 0x33).sum()), 64)
    # alpha test EQUAL 128
    card.write_bytes(RT, bytes(1024))
    put_tex(card, T0, [(xx << 24) | 0xFFFFFF for xx in range(256)])
    render(card, pass_tex0, target=Target(RT, 1024, 256, 1), tex=(Tex(T0, 1024, 256, 1), None),
           quad=Quad(0, 0, 256, 1, Map(), None), alpha_test=(0x202, 128))
    wr = [i for i, g in enumerate(read_rt(card, RT, 256, 1)[0]) if g]
    report("alpha test EQUAL 128", int(wr == [128]), 1)
    print("ALL MATCH" if ok_all else "SOME MISMATCH")
    return 0 if ok_all else 1


if __name__ == "__main__":
    sys.exit(main())
