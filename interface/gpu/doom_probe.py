#!/usr/bin/env python3
"""Hardware facts the Doom renderer (teensy/src/doom/gpu_render.c) relies on, checked on the card.

  doom_probe.py [--only b8pal persp fan wrap alpha i8rect]

  b8pal   INDEX8 64x64 (swizzled) through a palette into a B8 target: the target gets the palette entry's blue byte
  persp   perspective-correct texturing: (a) VERTEX_POS_4F with W, (b) VERTEX_TX0_4F with q, compared with the
          projective formula and with plain affine interpolation
  fan     VERTEX_BEGIN_END TRIANGLE_FAN (7) and POLYGON (10) with 5 vertices: which pixels get drawn
  wrap    WRAP REPEAT on a POT INDEX8 texture with coordinates past 1
  alpha   alpha test on palette alpha (entry 0 transparent) into B8
  i8rect  I8_RECT (linear luminance) texture: index in, same byte out to B8; alpha test on it via the combiners
"""
import argparse
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "host"))
import nv11  # noqa: E402

S, M = nv11.SUBC_3D, nv11.C3D
RT = 0x00C00000
TEX = 0x00C80000
PAL = 0x00CC0000


def rd_bytes(gpu, off, n):
    out = bytearray()
    for i in range(0, n, 4):
        out += gpu.fb_read(off + i)[0].to_bytes(4, "little")
    return bytes(out[:n])


def comb_tex0(gpu):
    A = nv11.USE_ALPHA
    gpu.mthd(S, M["RC_IN_ALPHA"], nv11.rc_inputs(nv11.rc_in(nv11.RC_TEX0, A), nv11.ONE_A), 0,
             nv11.rc_inputs(nv11.rc_in(nv11.RC_TEX0), nv11.ONE), 0, 0, 0)
    gpu.mthd(S, M["RC_OUT_ALPHA"], nv11.RC_OUT_AB_SPARE0, 0, nv11.RC_OUT_AB_SPARE0, nv11.RC_OUT_COUNT_1,
             nv11.FINAL0_SPARE0, nv11.FINAL1_SPARE0_ALPHA)


def comb_tex0_alpha_from_blue(gpu):
    """rgb = tex0, alpha = tex0.blue (alpha input with usage RGB reads blue)"""
    gpu.mthd(S, M["RC_IN_ALPHA"], nv11.rc_inputs(nv11.rc_in(nv11.RC_TEX0, nv11.USE_RGB), nv11.ONE_A), 0,
             nv11.rc_inputs(nv11.rc_in(nv11.RC_TEX0), nv11.ONE), 0, 0, 0)
    gpu.mthd(S, M["RC_OUT_ALPHA"], nv11.RC_OUT_AB_SPARE0, 0, nv11.RC_OUT_AB_SPARE0, nv11.RC_OUT_COUNT_1,
             nv11.FINAL0_SPARE0, nv11.FINAL1_SPARE0_ALPHA)


def tex_format(w, h, code, wrap=3):
    lw, lh = (w - 1).bit_length(), (h - 1).bit_length()
    return (wrap << 28) | (wrap << 24) | (lh << 20) | (lw << 16) | (1 << 12) | (5 << 4) | code | 1


def set_index8(gpu, off, w, h, pal, wrap=3):
    gpu.mthd(S, M["TEX_OFFSET"], off)
    gpu.mthd(S, M["TEX_FORMAT"], tex_format(w, h, 0x580, wrap))
    gpu.mthd(S, M["TEX_FILTER"], 0x11000000)
    gpu.mthd(S, M["TEX_PALETTE_OFFSET"], pal)
    gpu.mthd(S, M["TEX_MATRIX_ENABLE"], 0)
    gpu.mthd(S, M["TEX_ENABLE"], 0x40000000)


def upload_index8(gpu, off, w, h, texel):
    data = bytearray(w * h)
    for y in range(h):
        for x in range(w):
            data[nv11.swizzle_offset(x, y, w, h)] = texel(x, y)
    data += bytes(-len(data) % 4)
    gpu.fb_write(off, [int.from_bytes(data[i:i + 4], "little") for i in range(0, len(data), 4)])


def clear_b8(gpu, off, pitch, h, v=0xEE):
    gpu.fb_write(off, [v * 0x01010101] * (pitch * h // 4))


def t_b8pal(gpu):
    pal = [0xFF000000 | (((i * 7) & 255) << 16) | (((i * 3) & 255) << 8) | (255 - i) for i in range(256)]
    gpu.upload_palette(pal, PAL)
    upload_index8(gpu, TEX, 64, 64, lambda x, y: (x + 64 * (y & 3)) & 255)
    W, H = 64, 4
    clear_b8(gpu, RT, 64, H)
    gpu.set_render_target(RT, 64, W, H, fmt="B8")
    gpu.disable_texture(1)
    set_index8(gpu, TEX, 64, 64, PAL)
    comb_tex0(gpu)
    gpu.draw_quad(0, 0, W, H, (0.0, 0.0, 1.0, H / 64))
    gpu.sync()
    got = rd_bytes(gpu, RT, 64 * H)
    want = bytes(255 - ((x + 64 * y) & 255) for y in range(H) for x in range(W))
    ok = sum(a == b for a, b in zip(got, want))
    print(f"  INDEX8 -> palette -> B8: {ok}/{W * H} pixels = palette blue byte"
          + ("" if ok == W * H else f"; first got {got[:8].hex(' ')} want {want[:8].hex(' ')}"), flush=True)


def t_persp(gpu):
    # texture: texel (u, v) = u (0..63), palette identity in blue
    gpu.upload_palette([0xFF000000 | i for i in range(256)], PAL)
    upload_index8(gpu, TEX, 64, 64, lambda x, y: x)
    W, H = 256, 2
    gpu.disable_texture(1)
    set_index8(gpu, TEX, 64, 64, PAL)
    comb_tex0(gpu)
    w0, w1 = 1.0, 4.0          # left edge near, right edge 4x farther

    def expect(px, mode):
        f = (px + 0.5) / W
        if mode == "affine":
            s = f
        else:
            s = (f / w1) / ((1 - f) / w0 + f / w1)
        return min(63, int(s * 64))

    for label in ("pos4f", "tx4f", "affine"):
        clear_b8(gpu, RT, W, H)
        gpu.set_render_target(RT, W, W, H, fmt="B8")
        gpu.mthd(S, M["VERTEX_BEGIN_END"], nv11.PRIM_QUADS)
        for (x, y, s, w) in ((0, 0, 0.0, w0), (W, 0, 1.0, w1), (W, H, 1.0, w1), (0, H, 0.0, w0)):
            if label == "pos4f":
                gpu.mthdf(S, M["VERTEX_TX0_2F"], s, 0.5)
                gpu.mthdf(S, M["VERTEX_POS_4F"], x * w, y * w, 0.0, w)
            elif label == "tx4f":
                gpu.mthdf(S, M["VERTEX_TX0_4F"], s / w, 0.5 / w, 0.0, 1.0 / w)
                gpu.mthdf(S, M["VERTEX_POS_3F"], x, y, 0.0)
            else:
                gpu.mthdf(S, M["VERTEX_TX0_2F"], s, 0.5)
                gpu.mthdf(S, M["VERTEX_POS_3F"], x, y, 0.0)
        gpu.mthd(S, M["VERTEX_BEGIN_END"], 0)
        gpu.sync()
        got = rd_bytes(gpu, RT, W)
        for mode in ("persp", "affine"):
            want = [expect(px, mode) for px in range(W)]
            exact = sum(g == w for g, w in zip(got, want))
            near = sum(abs(g - w) <= 1 for g, w in zip(got, want))
            print(f"  {label:6s} vs {mode:6s}: exact {exact}/{W}, within 1 {near}/{W}", flush=True)
        print(f"    samples px 0,32,64,128,192,255: {[got[i] for i in (0, 32, 64, 128, 192, 255)]}  "
              f"persp want {[expect(i, 'persp') for i in (0, 32, 64, 128, 192, 255)]}", flush=True)


def t_fan(gpu):
    gpu.upload_palette([0xFF000000 | i for i in range(256)], PAL)
    W = H = 64                                             # (RT pitch: a multiple of 64)
    gpu.disable_texture(0)
    gpu.disable_texture(1)
    pts = [(4, 2), (28, 6), (30, 20), (16, 30), (2, 18)]
    for prim, label in ((7, "TRIANGLE_FAN"), (10, "POLYGON")):
        clear_b8(gpu, RT, W, H, 0)
        gpu.set_render_target(RT, W, W, H, fmt="B8")
        gpu.set_combiners("const", const0=0xFF0000AA)
        gpu.mthd(S, M["VERTEX_BEGIN_END"], prim)
        for x, y in pts:
            gpu.mthdf(S, M["VERTEX_POS_3F"], x, y, 0.0)
        gpu.mthd(S, M["VERTEX_BEGIN_END"], 0)
        gpu.sync()
        got = rd_bytes(gpu, RT, W * H)
        n = sum(b == 0xAA for b in got)
        other = sum(b not in (0, 0xAA) for b in got)
        # expected area of the convex pentagon (shoelace)
        area = abs(sum(pts[i][0] * pts[(i + 1) % 5][1] - pts[(i + 1) % 5][0] * pts[i][1] for i in range(5))) / 2
        print(f"  {label}: {n} pixels drawn (polygon area {area:.0f}), {other} stray values", flush=True)
        errs = gpu.check_errors()
        if errs:
            print("   errors: " + "; ".join(errs))


def t_wrap(gpu):
    gpu.upload_palette([0xFF000000 | i for i in range(256)], PAL)
    upload_index8(gpu, TEX, 64, 64, lambda x, y: x)
    W, H = 256, 1
    clear_b8(gpu, RT, W, 2)
    gpu.set_render_target(RT, W, W, H, fmt="B8")
    gpu.disable_texture(1)
    set_index8(gpu, TEX, 64, 64, PAL, wrap=1)
    comb_tex0(gpu)
    gpu.draw_quad(0, 0, W, H, (-1.0, 0.0, 3.0, 1.0 / 64))
    gpu.sync()
    got = rd_bytes(gpu, RT, W)
    want = [x % 64 for x in range(W)]
    ok = sum(g == w for g, w in zip(got, want))
    print(f"  REPEAT, s from -1 to 3 over 256 px: {ok}/{W} = texel x mod 64" +
          ("" if ok == W else f"  got {list(got[:8])} .. {list(got[60:68])}"), flush=True)


def t_alpha(gpu):
    pal = [0xFF000000 | i for i in range(256)]
    pal[0] = 0x00000000
    gpu.upload_palette(pal, PAL)
    upload_index8(gpu, TEX, 64, 64, lambda x, y: 0 if x % 3 == 0 else x)
    W, H = 64, 1
    clear_b8(gpu, RT, W, 2, 0x77)
    gpu.set_render_target(RT, W, W, H, fmt="B8")
    gpu.disable_texture(1)
    set_index8(gpu, TEX, 64, 64, PAL)
    comb_tex0(gpu)
    gpu.mthd(S, M["ALPHA_FUNC_FUNC"], 0x204, 0)            # GREATER, ref 0
    gpu.mthd(S, M["ALPHA_FUNC_ENABLE"], 1)
    gpu.draw_quad(0, 0, W, H, (0.0, 0.0, 1.0, 1.0 / 64))
    gpu.sync()
    gpu.mthd(S, M["ALPHA_FUNC_ENABLE"], 0)
    got = rd_bytes(gpu, RT, W)
    want = [0x77 if x % 3 == 0 else x for x in range(W)]
    ok = sum(g == w for g, w in zip(got, want))
    print(f"  alpha test GREATER 0 with palette alpha: {ok}/{W}" + ("" if ok == W else f" got {list(got[:8])}"),
          flush=True)


def t_i8rect(gpu):
    W, H = 320, 2
    data = bytes(((x * 5) & 255) for y in range(H) for x in range(W))
    gpu.fb_write(TEX, [int.from_bytes(data[i:i + 4], "little") for i in range(0, len(data), 4)])
    clear_b8(gpu, RT, W, H, 0x77)
    gpu.set_render_target(RT, W, W, H, fmt="B8")
    gpu.disable_texture(1)
    gpu.set_texture(0, TEX, W, H, fmt="I8_RECT", pitch=W)
    comb_tex0_alpha_from_blue(gpu)
    gpu.mthd(S, M["ALPHA_FUNC_FUNC"], 0x204, 0)            # GREATER 0: index 0 transparent
    gpu.mthd(S, M["ALPHA_FUNC_ENABLE"], 1)
    gpu.draw_quad(0, 0, W, H, (0.0, 0.0, float(W), float(H)))
    gpu.sync()
    gpu.mthd(S, M["ALPHA_FUNC_ENABLE"], 0)
    got = rd_bytes(gpu, RT, W * H)
    want = bytes((0x77 if v == 0 else v) for v in data)
    ok = sum(a == b for a, b in zip(got, want))
    print(f"  I8_RECT 320x2 -> B8 with index 0 keyed out: {ok}/{W * H}" +
          ("" if ok == W * H else f"; got {got[:8].hex(' ')} want {want[:8].hex(' ')}"), flush=True)


def t_scissor(gpu):
    """RT_HORIZ / RT_VERT = w<<16 | x, h<<16 | y as a scissor (Mesa nv10_emit_scissor): a full quad only inside it?"""
    W, H = 64, 16
    clear_b8(gpu, RT, W, H, 0)
    gpu.set_render_target(RT, W, W, H, fmt="B8")
    gpu.disable_texture(0)
    gpu.disable_texture(1)
    gpu.set_combiners("const", const0=0xFF0000AA)
    gpu.mthd(S, M["RT_HORIZ"], (20 << 16) | 10, (5 << 16) | 3)     # x 10..29, y 3..7
    gpu.draw_quad(0, 0, W, H)
    gpu.sync()
    got = rd_bytes(gpu, RT, W * H)
    inside = sum(got[y * W + x] == 0xAA for y in range(3, 8) for x in range(10, 30))
    outside = sum(got[i] == 0xAA for i in range(W * H)) - inside
    print(f"  scissor x 10..29 y 3..7: {inside}/100 inside drawn, {outside} outside drawn "
          "(and the quad's coordinates are still screen pixels)", flush=True)


def t_palswitch(gpu):
    """many draws in a row, each with another TEX_PALETTE_OFFSET, same texture: is each palette used?"""
    N = 34
    for k in range(N):
        gpu.upload_palette([0xFF000000 | ((i + 7 * k) & 255) for i in range(256)], PAL + 0x400 * k)
    upload_index8(gpu, TEX, 64, 64, lambda x, y: x)
    W, H = 64, N
    clear_b8(gpu, RT, W, H)
    gpu.set_render_target(RT, W, W, H, fmt="B8")
    gpu.disable_texture(1)
    set_index8(gpu, TEX, 64, 64, PAL)
    comb_tex0(gpu)
    for k in range(N):
        gpu.mthd(S, M["TEX_PALETTE_OFFSET"], PAL + 0x400 * k)
        gpu.draw_quad(0, k, W, k + 1, (0.0, 0.0, 1.0, 1.0 / 64))
    gpu.sync()
    got = rd_bytes(gpu, RT, W * H)
    ok = sum(got[k * W + x] == ((x + 7 * k) & 255) for k in range(N) for x in range(W))
    print(f"  {N} palettes switched between draws (only TEX_PALETTE_OFFSET re-sent): {ok}/{W * H}", flush=True)


TESTS = dict(scissor=t_scissor, palswitch=t_palswitch, b8pal=t_b8pal, persp=t_persp, fan=t_fan, wrap=t_wrap, alpha=t_alpha, i8rect=t_i8rect)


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
