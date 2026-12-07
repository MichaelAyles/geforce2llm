#!/usr/bin/env python3
"""Measure more register-combiner arithmetic on the card, against the simulator's open hypotheses.

  measure_rc.py [--only NAME ...] [--out gpu/measurements]

Every table is a 256x256 render (x = column = tex0 value, y = row = tex1 value; tex0 = (x, 128, 128, 255),
tex1 = (y, 128, 128, 255); the R channel is kept), saved as uint8 [y][x] .npy, then compared with
sim/gpusim.py's model under each hypothesis (e.g. whether the x2/x4/x1/2 output scale comes before or after the
rounding). Signed results need two renders: "pos" passes spare0 through the final combiner (negatives clamp to
0), "neg" adds a second stage that outputs SIGNED_NEGATE(spare0) * 1; the register value is pos - neg.

Tables (LLM_ON_NV11.md, "measure next"):
  M1   mod_x2 mod_x4 mod_half   unsigned tex0 * tex1, output scale x2 / x4 / x1/2
  M1b  sgn_x2 sgn_half          EXPAND(tex0) * EXPAND(tex1), scale x2 / x1/2   (pos + neg)
  M2   hb_mul                   HALF_BIAS(tex0) * HALF_BIAS(tex1)              (pos + neg)
  M2b  hb_ex_mul                HALF_BIAS(tex0) * EXPAND(tex1)                 (pos + neg)
  M3   sum_abcd                 tex0 * tex1 + tex0 * const0, const0 = 85
"""
import argparse
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / "sim"))
sys.path.insert(0, str(HERE.parent / "host"))
import gpusim as G  # noqa: E402
import nv11  # noqa: E402
from measure import read_rt  # noqa: E402

W = H = 256
PITCH = W * 4
SCALE_BITS = {1: 0, 2: 1 << 16, 4: 2 << 16, 0.5: 3 << 16}
MAP = {"u": nv11.MAP_UNSIGNED_IDENTITY, "ex": nv11.MAP_EXPAND_NORMAL, "hb": nv11.MAP_HALF_BIAS_NORMAL}
SIM_MAP = {"u": G.UNSIGNED_IDENTITY, "ex": G.EXPAND_NORMAL, "hb": G.HALF_BIAS_NORMAL}

# name: (map tex0, map tex1, scale, signed, const0 for C*D or None)
TABLES = {
    "mod_x2": ("u", "u", 2, False, None), "mod_x4": ("u", "u", 4, False, None),
    "mod_half": ("u", "u", 0.5, False, None),
    "sgn_x2": ("ex", "ex", 2, True, None), "sgn_half": ("ex", "ex", 0.5, True, None),
    "hb_mul": ("hb", "hb", 1, True, None), "hb_ex_mul": ("hb", "ex", 1, True, None),
    "sum_abcd": ("u", "u", 1, False, 85),
}


def combiners(gpu, m0, m1, scale, neg, const0):
    s, M = nv11.SUBC_3D, nv11.C3D
    A = nv11.USE_ALPHA
    t0, t1 = nv11.rc_in(nv11.RC_TEX0, mapping=MAP[m0]), nv11.rc_in(nv11.RC_TEX1, mapping=MAP[m1])
    if const0 is None:
        ic0 = nv11.rc_inputs(t0, t1)
        oc0 = nv11.RC_OUT_AB_SPARE0 | SCALE_BITS[scale]
    else:
        ic0 = nv11.rc_inputs(t0, t1, t0, nv11.rc_in(nv11.RC_CONST0))
        oc0 = nv11.RC_OUT_SUM_SPARE0 | SCALE_BITS[scale]
    ia0, oa0 = nv11.rc_inputs(nv11.ONE_A, nv11.ONE_A), nv11.RC_OUT_AB_SPARE0
    if neg:                     # stage 1: spare0 = -spare0 * 1
        ic1 = nv11.rc_inputs(nv11.rc_in(nv11.RC_SPARE0, mapping=nv11.MAP_SIGNED_NEGATE), nv11.ONE)
        oc1 = nv11.RC_OUT_AB_SPARE0 | nv11.RC_OUT_COUNT_2
        ia1, oa1 = nv11.rc_inputs(nv11.rc_in(nv11.RC_SPARE0, A), nv11.ONE_A), nv11.RC_OUT_AB_SPARE0
    else:
        ic1 = ia1 = oa1 = 0
        oc1 = nv11.RC_OUT_COUNT_1
    c0 = 0 if const0 is None else const0 * 0x01010101
    gpu.mthd(s, M["RC_IN_ALPHA"], ia0, ia1, ic0, ic1, c0, 0)
    gpu.mthd(s, M["RC_OUT_ALPHA"], oa0, oa1, oc0, oc1, nv11.FINAL0_SPARE0, nv11.FINAL1_SPARE0_ALPHA)


def render_r(gpu, spec, neg):
    m0, m1, scale, _, const0 = spec
    combiners(gpu, m0, m1, scale, neg, const0)
    tc = (0.0, 0.0, float(W), float(H))
    gpu.draw_quad(0, 0, W, H, tc, tc)
    gpu.sync()
    return ((read_rt(gpu, nv11.RT_VRAM) >> 16) & 0xFF).astype(np.int64)


def predict(hw, spec):
    m0, m1, scale, _, const0 = spec
    u = np.arange(256)
    X, Y = np.meshgrid(u, u)
    a, b = G.map_in(hw, X, SIM_MAP[m0]), G.map_in(hw, Y, SIM_MAP[m1])
    if const0 is None:
        return G.stage(hw, a, b, scale=scale)
    return G.stage(hw, a, b, a, np.full_like(a, const0), scale=scale)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--out", default=str(HERE / "measurements"))
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    import teensy
    link = teensy.TeensyLink()
    if not link.enable(True) & 2:
        sys.exit("Teensy link would not enable")
    hyps = {"scale before rounding": G.HW(), "scale after rounding": G.HW(prescale=True),
            "after, x1/2 floor": G.HW(prescale=True, half_round="floor"),
            "before, x1/2 floor": G.HW(half_round="floor")}
    try:
        gpu = nv11.Nv11(teensy.TeensyAgp(link), log=lambda s: None)
        gpu.bring_up()
        gpu.init_3d()
        gpu.set_render_target(nv11.RT_VRAM, PITCH, W, H)
        gpu.set_blend("off")
        t0 = [0xFF008080 | (xx << 16) for yy in range(H) for xx in range(W)]
        t1 = [0xFF008080 | (yy << 16) for yy in range(H) for xx in range(W)]
        o0, p0 = gpu.upload_texture(0, W, H, t0)
        o1, p1 = gpu.upload_texture(1, W, H, t1)
        gpu.set_texture(0, o0, W, H, pitch=p0)
        gpu.set_texture(1, o1, W, H, pitch=p1)
        for name, spec in TABLES.items():
            if a.only and name not in a.only:
                continue
            pos = render_r(gpu, spec, False)
            got = pos - render_r(gpu, spec, True) if spec[3] else pos
            np.save(out / f"{name}.npy", got.astype(np.int16))
            print(f"{name}: range {got.min()}..{got.max()}")
            for label, hw in hyps.items():
                p = predict(hw, spec)
                p = p if spec[3] else np.clip(p, 0, 255)
                print(f"  {label:24s} exact {int((p == got).sum()):5d}/65536  max |err| {int(np.abs(p - got).max())}")
        errs = gpu.check_errors()
        print("errors latched: " + ("; ".join(errs) if errs else "none"))
    finally:
        link.close()


if __name__ == "__main__":
    main()
