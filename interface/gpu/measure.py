#!/usr/bin/env python3
"""Measure the register combiners' exact arithmetic on the card: full 256x256 tables of every 8-bit input pair.

  measure.py [--out gpu/measurements]

Brings the 3D engine up (nv11.py), then for each operation renders one 256x256 quad where tex0 holds x = the
pixel's column and tex1 holds y = its row (in every channel, or as described below), reads all 65536 results back
and saves them (numpy .npy, uint8 [y][x]) with a summary of how well candidate rounding formulas fit:

  modulate   out = tex0 * tex1, unsigned                 R channel: tex0 = x, tex1 = y
  dot3       out = (dot(2*tex0-1, 2*tex1-1) + 1) / 2      tex0 = (x, 128, 128), tex1 = (y, 128, 128): mostly
                                                          the product of the two expanded R components

Needs the bridge (or post) firmware on the Teensy and a POSTed card. Takes about a minute.
"""
import argparse
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "host"))
import nv11  # noqa: E402
import teensy  # noqa: E402

W = H = 256
PITCH = W * 4


def read_rt(gpu, off):
    v = np.zeros((H, W), dtype=np.uint32)
    for y in range(H):
        for x in range(W):
            v[y, x] = gpu.fb_read(off + y * PITCH + 4 * x)[0]
    return v


def render(gpu, t0, t1, mode):
    o0, p0 = gpu.upload_texture(0, W, H, t0)
    o1, p1 = gpu.upload_texture(1, W, H, t1)
    gpu.set_texture(0, o0, W, H, pitch=p0)
    gpu.set_texture(1, o1, W, H, pitch=p1)
    gpu.set_combiners(mode)
    tc = (0.0, 0.0, float(W), float(H))
    gpu.draw_quad(0, 0, W, H, tc, tc)
    gpu.sync()
    return read_rt(gpu, nv11.RT_VRAM)


def fit(name, got, cands):
    print(f"{name}:")
    for label, f in cands:
        want = f()
        exact = int((want == got).sum())
        err = np.abs(want.astype(int) - got.astype(int))
        print(f"  {label:42s} exact {exact:5d}/65536  max |err| {err.max()}  mean |err| {err.mean():.3f}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=str(HERE / "measurements"))
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    link = teensy.TeensyLink()
    if not link.enable(True) & 2:
        sys.exit("Teensy link would not enable")
    try:
        gpu = nv11.Nv11(teensy.TeensyAgp(link), log=lambda s: None)
        gpu.bring_up()
        gpu.init_3d()
        gpu.set_render_target(nv11.RT_VRAM, PITCH, W, H)
        gpu.set_blend("off")
        x = np.arange(256)[None, :].repeat(256, 0)
        y = np.arange(256)[:, None].repeat(256, 1)

        t0 = [0xFF000000 | (xx << 16) | (xx << 8) | xx for yy in range(H) for xx in range(W)]
        t1 = [0xFF000000 | (yy << 16) | (yy << 8) | yy for yy in range(H) for xx in range(W)]
        m = render(gpu, t0, t1, "modulate")
        mr = ((m >> 16) & 0xFF).astype(np.uint8)
        np.save(out / "modulate_r.npy", mr)
        same = bool(((m >> 8) & 0xFF == (m >> 16) & 0xFF).all() and ((m & 0xFF) == (m >> 16) & 0xFF).all())
        print(f"modulate: R, G, B identical: {same}")
        fit("modulate (x * y)", mr, [
            ("round(x*y/255)", lambda: ((x * y + 127) // 255).astype(np.uint8)),
            ("floor(x*y/255)", lambda: (x * y // 255).astype(np.uint8)),
            ("floor(x*y/256)", lambda: (x * y >> 8).astype(np.uint8)),
            ("floor(x*(y+1)/256)", lambda: (x * (y + 1) >> 8).astype(np.uint8)),
            ("floor((x+(x>>7))*y/256)", lambda: ((x + (x >> 7)) * y >> 8).astype(np.uint8)),
            ("(x*y + x*y>>8 + 128) >> 8", lambda: ((x * y + (x * y >> 8) + 128) >> 8).astype(np.uint8)),
        ])

        t0 = [0xFF008080 | (xx << 16) for yy in range(H) for xx in range(W)]
        t1 = [0xFF008080 | (yy << 16) for yy in range(H) for xx in range(W)]
        d = render(gpu, t0, t1, "dot3")
        dr = ((d >> 16) & 0xFF).astype(np.uint8)
        np.save(out / "dot3_r.npy", dr)
        ex = lambda v: 2 * v / 255 - 1                                          # noqa: E731
        e128 = ex(128)
        exact = lambda: np.clip(ex(x) * ex(y) + 2 * e128 * e128, -1, 1)        # noqa: E731
        fit("dot3 ((dot + 1) / 2)", dr, [
            ("round((d+1)/2*255)", lambda: np.round((exact() + 1) / 2 * 255).astype(np.uint8)),
            ("floor((d+1)/2*255)", lambda: np.floor((exact() + 1) / 2 * 255).astype(np.uint8)),
            ("round((d+1)*128) clamp 255", lambda: np.clip(np.round((exact() + 1) * 128), 0, 255).astype(np.uint8)),
        ])
        errs = gpu.check_errors()
        print("errors latched: " + ("; ".join(errs) if errs else "none"))
        print(f"tables saved in {out}")
    finally:
        link.close()


if __name__ == "__main__":
    main()
