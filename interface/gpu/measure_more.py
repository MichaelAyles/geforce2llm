#!/usr/bin/env python3
"""The rest of the hardware facts the LLM executor needs (LLM_ON_NV11.md "measure next"), on the card.

  measure_more.py [--only blend palette bytes palette2 addressing alpha b8 chain fill]

  blend       M6   target filled with y, then x drawn over it with factors ONE, ONE: ADD, MAX, MIN, REVSUB (dst - src)
  palette     M7   INDEX8 256x1 texture 0..255, palette entry i = (A i, R 255-i, G i^0x5A, B 7i & 255)
  bytes       M7b  VRAM bytes 0..255 written as 64 A8R8G8B8 words, read back as a 256x1 INDEX8 texture: byte order
  palette2    M7c  two INDEX8 units with different palettes, out = tex0 + tex1
  addressing  M9   2048x1 RECT texture, texel k = (R k & 255, G k >> 8); drawn 2048 wide, and 1024 wide from texel 1024
  alpha       M11  ALPHA_FUNC EQUAL, ref 128, alpha = x: only x = 128 may be written
  b8          M8   modulate (R channel x * y) into a B8 render target: which byte lands
  chain       M10  N passes ping-ponging between two surfaces, each out = in + 1/255: does a pass see the one before
                   it with no flush, and how long does a pass take
  fill        M10  1024x1024 two-texture combiner draws: fill rate

Needs the bridge (post) firmware on the Teensy and a POSTed card.
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "host"))
import nv11  # noqa: E402

RT = nv11.RT_VRAM
S, M = nv11.SUBC_3D, nv11.C3D


def rd_bytes(gpu, off, n):
    out = bytearray()
    for i in range(0, n, 4):
        out += gpu.fb_read(off + i)[0].to_bytes(4, "little")
    return bytes(out[:n])


def comb(gpu, ic0, oc0, ia0, oa0, c0=0):
    gpu.mthd(S, M["RC_IN_ALPHA"], ia0, 0, ic0, 0, c0, 0)
    gpu.mthd(S, M["RC_OUT_ALPHA"], oa0, 0, oc0, nv11.RC_OUT_COUNT_1, nv11.FINAL0_SPARE0, nv11.FINAL1_SPARE0_ALPHA)


def comb_tex0(gpu):
    A = nv11.USE_ALPHA
    comb(gpu, nv11.rc_inputs(nv11.rc_in(nv11.RC_TEX0), nv11.ONE), nv11.RC_OUT_AB_SPARE0,
         nv11.rc_inputs(nv11.rc_in(nv11.RC_TEX0, A), nv11.ONE_A), nv11.RC_OUT_AB_SPARE0)


def comb_tex0_plus_tex1(gpu):
    A = nv11.USE_ALPHA
    t0, t1 = nv11.rc_in(nv11.RC_TEX0), nv11.rc_in(nv11.RC_TEX1)
    comb(gpu, nv11.rc_inputs(t0, nv11.ONE, t1, nv11.ONE), nv11.RC_OUT_SUM_SPARE0,
         nv11.rc_inputs(nv11.rc_in(nv11.RC_TEX0, A), nv11.ONE_A, nv11.rc_in(nv11.RC_TEX1, A), nv11.ONE_A),
         nv11.RC_OUT_SUM_SPARE0)


def comb_plus_const(gpu, c):
    """out = tex0 + c/255 per channel (AB + CD, C = const0, D = 1)."""
    A = nv11.USE_ALPHA
    t0, k = nv11.rc_in(nv11.RC_TEX0), nv11.rc_in(nv11.RC_CONST0)
    comb(gpu, nv11.rc_inputs(t0, nv11.ONE, k, nv11.ONE), nv11.RC_OUT_SUM_SPARE0,
         nv11.rc_inputs(nv11.rc_in(nv11.RC_TEX0, A), nv11.ONE_A, nv11.rc_in(nv11.RC_CONST0, A), nv11.ONE_A),
         nv11.RC_OUT_SUM_SPARE0, c * 0x01010101)


def report(name, ok, n, extra=""):
    print(f"  {name}: {ok}/{n} as expected{('  ' + extra) if extra else ''}", flush=True)


def t_blend(gpu):
    W = H = 256
    gpu.set_render_target(RT, W * 4, W, H)
    t0 = [(xx << 24) | (xx << 16) | (xx << 8) | xx for yy in range(H) for xx in range(W)]
    o0, p0 = gpu.upload_texture(0, W, H, t0)
    gpu.set_texture(0, o0, W, H, pitch=p0)
    gpu.disable_texture(1)
    comb_tex0(gpu)
    x = np.arange(256)[None, :].repeat(256, 0)
    y = np.arange(256)[:, None].repeat(256, 1)
    want = {"add": np.minimum(x + y, 255), "max": np.maximum(x, y), "min": np.minimum(x, y),
            "rsub": np.maximum(y - x, 0)}
    for mode, w in want.items():
        gpu.set_blend("off")
        gpu.sync()
        gpu.fb_write(RT, [(yy << 24) | (yy << 16) | (yy << 8) | yy for yy in range(H) for xx in range(W)])
        gpu.set_blend(mode)
        tc = (0.0, 0.0, float(W), float(H))
        gpu.draw_quad(0, 0, W, H, tc, tc)
        gpu.sync()
        got = np.frombuffer(rd_bytes(gpu, RT, W * H * 4), np.uint8).reshape(H, W, 4)
        ok = int((got[:, :, 2] == w).sum())
        same = bool((got[:, :, 0] == got[:, :, 2]).all() and (got[:, :, 3] == got[:, :, 2]).all())
        bad = np.argwhere(got[:, :, 2] != w)[:3]
        report(f"blend {mode}", ok, W * H, f"B/A same as R: {same}" +
               (f"  e.g. " + ", ".join(f"x{c} y{r}: {got[r, c, 2]} want {w[r, c]}" for r, c in bad) if len(bad) else ""))
    gpu.set_blend("off")


def t_palette(gpu):
    pal = [(i << 24) | ((255 - i) << 16) | ((i ^ 0x5A) << 8) | ((7 * i) & 255) for i in range(256)]
    gpu.upload_palette(pal)
    gpu.fb_write(nv11.TEX_VRAM[0], [int.from_bytes(bytes([4 * k, 4 * k + 1, 4 * k + 2, 4 * k + 3]), "little")
                                    for k in range(64)])
    gpu.set_texture(0, nv11.TEX_VRAM[0], 256, 1, fmt="INDEX8", palette=nv11.PALETTE_VRAM)
    gpu.disable_texture(1)
    comb_tex0(gpu)
    gpu.set_blend("off")
    gpu.set_render_target(RT, 1024, 256, 1)
    gpu.draw_quad(0, 0, 256, 1, (0.0, 0.0, 1.0, 1.0))
    gpu.sync()
    got = [gpu.fb_read(RT + 4 * i)[0] for i in range(256)]
    ok = sum(g == p for g, p in zip(got, pal))
    idx = []
    for g in got:                                   # which palette entry came out (identify by A, else R)
        a = g >> 24
        idx.append(a if pal[a] == g else -1)
    report("palette (normalised 0..1 texcoords)", ok, 256,
           f"indices seen: {idx[:8]} ... {idx[-4:]}" + ("" if ok == 256 else f"; first got {got[0]:08X}"))
    if ok < 256:                                    # texel-unit coordinates instead
        gpu.draw_quad(0, 0, 256, 1, (0.0, 0.0, 256.0, 1.0))
        gpu.sync()
        got = [gpu.fb_read(RT + 4 * i)[0] for i in range(256)]
        report("palette (texel texcoords)", sum(g == p for g, p in zip(got, pal)), 256,
               f"first {got[0]:08X} {got[1]:08X}")
    return pal


def t_palette2(gpu):
    pal_a = [(i << 24) | (i << 16) | (i << 8) | i for i in range(256)]
    pal_b = [((255 - i) << 24) | (0 << 16) | ((i // 2) << 8) | 3 for i in range(256)]
    gpu.upload_palette(pal_a, nv11.PALETTE_VRAM)
    gpu.upload_palette(pal_b, nv11.PALETTE_VRAM + 0x400)
    gpu.fb_write(nv11.TEX_VRAM[0], [int.from_bytes(bytes(range(4 * k, 4 * k + 4)), "little") for k in range(64)])
    gpu.fb_write(nv11.TEX_VRAM[1], [int.from_bytes(bytes(range(4 * k, 4 * k + 4)), "little") for k in range(64)])
    gpu.set_texture(0, nv11.TEX_VRAM[0], 256, 1, fmt="INDEX8", palette=nv11.PALETTE_VRAM)
    gpu.set_texture(1, nv11.TEX_VRAM[1], 256, 1, fmt="INDEX8", palette=nv11.PALETTE_VRAM + 0x400)
    comb_tex0_plus_tex1(gpu)
    gpu.set_render_target(RT, 1024, 256, 1)
    gpu.draw_quad(0, 0, 256, 1, (0.0, 0.0, 1.0, 1.0), (0.0, 0.0, 1.0, 1.0))
    gpu.sync()
    got = [gpu.fb_read(RT + 4 * i)[0] for i in range(256)]

    def add(a, b):
        return sum(min(255, ((a >> s) & 255) + ((b >> s) & 255)) << s for s in (0, 8, 16, 24))
    want = [add(pal_a[i], pal_b[i]) for i in range(256)]
    report("two palettes, tex0 + tex1", sum(g == w for g, w in zip(got, want)), 256,
           f"i=1: got {got[1]:08X} want {want[1]:08X}")


def t_addressing(gpu):
    N = 2048
    gpu.fb_write(nv11.TEX_VRAM[0], [((k >> 8) << 8) | (k & 255) << 16 for k in range(N)])
    gpu.set_texture(0, nv11.TEX_VRAM[0], N, 1, pitch=N * 4)
    gpu.disable_texture(1)
    comb_tex0(gpu)
    gpu.set_render_target(RT, N * 4, N, 1)
    gpu.draw_quad(0, 0, N, 1, (0.0, 0.0, float(N), 1.0))
    gpu.sync()
    got = [gpu.fb_read(RT + 4 * i)[0] & 0xFFFF00 for i in range(N)]
    want = [((k & 255) << 16) | ((k >> 8) << 8) for k in range(N)]
    ok = sum(g == w for g, w in zip(got, want))
    bad = [i for i in range(N) if got[i] != want[i]][:4]
    report("2048-wide RECT, 1:1", ok, N, ", ".join(f"px {i} got texel {(got[i] >> 16) | ((got[i] >> 8 & 255) << 8)}"
                                              for i in bad))
    gpu.draw_quad(0, 0, 1024, 1, (1024.0, 0.0, 2048.0, 1.0))
    gpu.sync()
    got = [gpu.fb_read(RT + 4 * i)[0] & 0xFFFF00 for i in range(1024)]
    ok = sum(g == want[1024 + i] for i, g in enumerate(got))
    report("1024 wide from texel 1024", ok, 1024)


def t_alpha(gpu):
    W = 256
    gpu.set_render_target(RT, W * 4, W, 1)
    gpu.fb_write(RT, [0] * W)
    gpu.fb_write(nv11.TEX_VRAM[0], [(x << 24) | 0xFFFFFF for x in range(W)])
    gpu.set_texture(0, nv11.TEX_VRAM[0], W, 1, pitch=W * 4)
    gpu.disable_texture(1)
    comb_tex0(gpu)
    gpu.mthd(S, M["ALPHA_FUNC_FUNC"], 0x202, 128)        # EQUAL, ref
    gpu.mthd(S, M["ALPHA_FUNC_ENABLE"], 1)
    gpu.draw_quad(0, 0, W, 1, (0.0, 0.0, float(W), 1.0))
    gpu.sync()
    gpu.mthd(S, M["ALPHA_FUNC_ENABLE"], 0)
    got = [gpu.fb_read(RT + 4 * i)[0] for i in range(W)]
    written = [i for i, g in enumerate(got) if g]
    report("alpha test EQUAL 128", int(written == [128]), 1, f"pixels written: {written[:8]}")


def t_b8(gpu):
    W = H = 64
    t0 = [(0x11 << 24) | (x << 18) | (0x22 << 8) | 0x33 for y in range(H) for x in range(W)]
    o0, p0 = gpu.upload_texture(0, W, H, t0)
    gpu.set_texture(0, o0, W, H, pitch=p0)
    gpu.disable_texture(1)
    comb_tex0(gpu)
    gpu.fb_write(RT, [0xA5A5A5A5] * (W * H // 4))
    gpu.set_render_target(RT, W, W, H, fmt="B8")
    gpu.draw_quad(0, 0, W, H, (0.0, 0.0, float(W), float(H)))
    gpu.sync()
    b = rd_bytes(gpu, RT, W * 4)
    print(f"  B8 target, first row bytes: {b[:8].hex(' ')} (tex R = 4x, G 0x22, B 0x33, A 0x11)  "
          f"row 1 starts {rd_bytes(gpu, RT + W, 4).hex(' ')}", flush=True)
    gpu.set_render_target(RT, 1024, 256, 256)


def t_chain(gpu, n=200):
    W = 4
    A, B = RT, RT + 0x1000
    gpu.fb_write(A, [0] * W)
    gpu.fb_write(B, [0] * W)
    gpu.disable_texture(1)
    gpu.set_blend("off")
    comb_plus_const(gpu, 1)
    gpu.sync()
    t0 = time.perf_counter()
    src, dst = A, B
    for _ in range(n):
        gpu.set_render_target(dst, 64, W, 1)
        gpu.set_texture(0, src, W, 1, pitch=64)
        gpu.draw_quad(0, 0, W, 1, (0.0, 0.0, float(W), 1.0))
        src, dst = dst, src
    gpu.sync()
    dt = time.perf_counter() - t0
    v = gpu.fb_read(src)[0]
    report(f"{n} dependent passes, no flush", int(v == n * 0x01010101), 1,
           f"result {v:08X} (want {n:02X} in every byte); {dt * 1e3:.0f} ms incl. host = "
           f"{dt / n * 1e6:.0f} us a pass")


def t_fill(gpu, n=20):
    W = H = 1024
    off = 0x01000000
    gpu.set_render_target(off, W * 4, W, H)
    gpu.set_texture(0, 0x01400000, W, H, pitch=W * 4)            # whatever is there: only timing matters
    gpu.set_texture(1, 0x01800000, W, H, pitch=W * 4)
    gpu.set_combiners("modulate")
    gpu.set_blend("add")
    gpu.sync()
    t0 = time.perf_counter()
    gpu.sync()
    t_sync = time.perf_counter() - t0
    t0 = time.perf_counter()
    for _ in range(n):
        gpu.draw_quad(0, 0, W, H, (0.0, 0.0, float(W), float(H)), (0.0, 0.0, float(W), float(H)))
    gpu.sync()
    dt = time.perf_counter() - t0 - t_sync
    print(f"  fill: {n} x 1024x1024 two-texture + blend in {dt * 1e3:.0f} ms: {n * W * H / dt / 1e6:.0f} Mpixel/s "
          f"(an empty sync costs {t_sync * 1e3:.1f} ms)", flush=True)
    gpu.set_blend("off")
    gpu.set_render_target(RT, 1024, 256, 256)


TESTS = dict(blend=t_blend, palette=t_palette, palette2=t_palette2, addressing=t_addressing, alpha=t_alpha,
             b8=t_b8, chain=t_chain, fill=t_fill)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only", nargs="*")
    a = ap.parse_args()
    import teensy
    link = teensy.TeensyLink()
    if not link.enable(True) & 2:
        sys.exit("Teensy link would not enable")
    try:
        gpu = nv11.Nv11(teensy.TeensyAgp(link), log=lambda s: None)
        gpu.bring_up()
        gpu.init_3d()
        for name, f in TESTS.items():
            if a.only and name not in a.only:
                continue
            print(f"{name}:", flush=True)
            try:
                f(gpu)
            except nv11.GpuError as e:
                print(f"  GPU error: {e}", flush=True)
                gpu.bring_up()
                gpu.init_3d()
            errs = gpu.check_errors()
            if errs:
                print("  errors latched: " + "; ".join(errs), flush=True)
    finally:
        link.close()


if __name__ == "__main__":
    main()
