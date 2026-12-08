"""Random but legal celsius scenes for differential testing (card vs simulator, C kernel vs numpy).

A scene is a JSON-able dict: a list of steps, replayed through the ordinary nv11.Nv11 driver on whatever link it
is given (the real TeensyAgp or the simulator's SimAgp), and a list of VRAM regions to compare afterwards.
    {"op": "upload", "off": a, "words": [...]}     host writes through BAR1 (textures, palettes, RT background)
    {"op": "m", "mthd": m, "data": [...]}          celsius methods on subchannel 0 (the 3D object)
    {"op": "barrier"}                              rebind both texture units (TEX_OFFSET rewrite) + REF_CNT:
                                                   the measured barrier between a pass and one that reads it
    {"op": "sync"}                                 REF_CNT and wait for idle (host side)
Scenes stay inside what the simulator models (it would raise SimUnsupported otherwise). Two levels:
    verified=True   only state measured on the card: A8R8G8B8 / B8 targets, A8R8G8B8_RECT, I8_RECT and INDEX8
                    textures, texel-exact coordinate maps, ONE/ONE blending, alpha test, general combiners
                    writing spare0/spare1, the final combiner on spare/tex/constant inputs, feedback passes with
                    the rebind+REF barrier.
    verified=False  adds the ASSUMED pieces: X8R8G8B8 targets, A8R8G8B8/I8/L8 POT textures, MIRROR wrap, scaled
                    and fractional coordinates, arbitrary triangles / fans / strips, VERTEX_POS_4F perspective,
                    flat vertex colours (primary / secondary / spare0+secondary), colour masks.
Layout: everything lives in [AREA, AREA + 4 MB) (32 MB card: AREA = 16 MB), far from the ring and RAMIN.
"""
import json
import random
import struct
import sys

import common  # noqa: F401  (puts gpu/ on sys.path)
import nv11
from nv11 import C3D, rc_in, rc_inputs, f32

AREA = 0x01000000
RT_AREA = AREA                      # render targets: 1 MB
TEX_AREA = AREA + 0x100000          # textures: 2 MB
PAL_AREA = AREA + 0x300000          # palettes

FMT = {"A8R8G8B8": 0x8, "B8": 0x9, "X8R8G8B8": 0x5}
TEXFMT = {k: v[0] for k, v in nv11.TEX_FMT.items()}


def fw(x):
    return f32(x)


class SceneGen:
    def __init__(self, seed, verified=True, max_draws=6, max_size=48):
        self.r = random.Random(seed)
        self.seed = seed
        self.verified = verified
        self.max_draws = max_draws
        self.max_size = max_size
        self.steps = []
        self.regions = []
        self.tex_next = TEX_AREA
        self.pal_next = PAL_AREA

    # ---- helpers ------------------------------------------------------------------------------------------------
    def m(self, name, *data):
        self.steps.append(dict(op="m", mthd=C3D[name] if isinstance(name, str) else name,
                               data=[d & 0xFFFFFFFF for d in data]))

    def upload(self, off, words):
        self.steps.append(dict(op="upload", off=off, words=list(words)))

    def rand_words(self, n):
        r = self.r
        mode = r.random()
        if mode < 0.5:
            return [r.getrandbits(32) for _ in range(n)]
        if mode < 0.8:                                   # few distinct bytes: more blend / alpha-test edge cases
            vals = [0, 1, 127, 128, 129, 254, 255]
            return [sum(r.choice(vals) << (8 * k) for k in range(4)) for _ in range(n)]
        return [r.choice((0, 0xFFFFFFFF, 0x80808080, 0x7F7F7F7F)) for _ in range(n)]

    def alloc_tex(self, nbytes, align=128):
        off = (self.tex_next + align - 1) & ~(align - 1)
        self.tex_next = off + nbytes
        assert self.tex_next < PAL_AREA
        return off

    # ---- textures --------------------------------------------------------------------------------------------
    def texture(self, unit):
        r = self.r
        kinds = ["A8R8G8B8_RECT", "I8_RECT", "INDEX8"]
        if not self.verified:
            kinds += ["A8R8G8B8", "X8R8G8B8", "I8", "L8"]
        name = r.choice(kinds)
        code, cpp, rect = nv11.TEX_FMT[name]
        if rect:
            w, h = r.randint(1, 64), r.randint(1, 64)
            pitch = ((w * cpp + 63) & ~63) + 64 * r.randint(0, 2)
            nbytes = pitch * h
            lw, lh = max(w - 1, 0).bit_length(), max(h - 1, 0).bit_length()
        else:
            lw, lh = r.randint(0, 6), r.randint(0, 6)
            w, h = 1 << lw, 1 << lh
            pitch = None
            nbytes = w * h * cpp
        off = self.alloc_tex(nbytes)
        self.upload(off, self.rand_words((nbytes + 3) // 4))
        pal = None
        if name == "INDEX8":
            pal = (self.pal_next + 63) & ~63
            self.pal_next = pal + 1024
            self.upload(pal, self.rand_words(256))
        if rect:
            wraps = [3]                       # RECT textures: CLAMP_TO_EDGE (the driver's choice)
        else:
            wraps = [1, 3] + ([2, 5] if not self.verified else [])
        ws, wt = r.choice(wraps), r.choice(wraps)
        tf = (wt << 28) | (ws << 24) | (lh << 20) | (lw << 16) | (1 << 12) | (5 << 4) | code | 0x1
        self.m(C3D["TEX_OFFSET"] + 4 * unit, off)
        self.m(C3D["TEX_FORMAT"] + 4 * unit, tf)
        if rect:
            self.m(C3D["TEX_NPOT_PITCH"] + 4 * unit, pitch << 16)
            self.m(C3D["TEX_NPOT_SIZE"] + 4 * unit, (((w + 1) & ~1) << 16) | h)
        self.m(C3D["TEX_FILTER"] + 4 * unit, 0x11000000)
        if pal is not None:
            self.m(C3D["TEX_PALETTE_OFFSET"] + 4 * unit, pal)
        self.m(C3D["TEX_ENABLE"] + 4 * unit, 0x40000000)
        return dict(name=name, w=w, h=h, rect=rect, off=off)

    # ---- combiners -------------------------------------------------------------------------------------------
    def combiners(self, units):
        r = self.r
        srcs = [nv11.RC_ZERO, nv11.RC_CONST0, nv11.RC_CONST1, nv11.RC_SPARE0, nv11.RC_SPARE1]
        srcs += [nv11.RC_TEX0 + u for u in range(2) if units[u]]
        if not self.verified:
            srcs += [nv11.RC_PRIMARY, nv11.RC_SECONDARY]
        maps = [0x00, 0x20, 0x40, 0x60, 0x80, 0xA0, 0xC0, 0xE0]

        def inp(alpha):
            return rc_in(r.choice(srcs), r.choice((0x00, 0x10)), r.choice(maps))

        def portion(alpha):
            ins = rc_inputs(inp(alpha), inp(alpha), inp(alpha), inp(alpha))
            outs = [0xC, 0xD]
            r.shuffle(outs)
            ab = r.choice((0, outs[0]))
            cd = r.choice((0, outs[1]))
            sm = 0
            free = [o for o in (0xC, 0xD) if o not in (ab, cd)]
            if free and r.random() < 0.5:
                sm = free[0]
            if not (ab or cd or sm):
                ab = 0xC
            dots = 0
            if not alpha and not sm:
                dots = (0x1000 if r.random() < 0.2 else 0) | (0x2000 if r.random() < 0.2 else 0)
            bias = 0x8000 if r.random() < 0.3 else 0
            scale = r.randint(0, 3) << 16
            return ins, cd | (ab << 4) | (sm << 8) | dots | bias | scale
        stages = r.choice((1, 2))
        ia0, oa0 = portion(True)
        ic0, oc0 = portion(False)
        if stages == 2:
            ia1, oa1 = portion(True)
            ic1, oc1 = portion(False)
            oc1 |= nv11.RC_OUT_COUNT_2
        else:
            ia1 = oa1 = ic1 = 0
            oc1 = nv11.RC_OUT_COUNT_1
        c0, c1 = r.getrandbits(32), r.getrandbits(32)
        fsrc = [nv11.RC_ZERO, nv11.RC_CONST0, nv11.RC_CONST1, nv11.RC_SPARE0, nv11.RC_SPARE1]
        fsrc += [nv11.RC_TEX0 + u for u in range(2) if units[u]]
        if not self.verified:
            fsrc += [nv11.RC_SPARE0_PLUS_SEC, nv11.RC_PRIMARY]
        fin = lambda extra=(): rc_in(r.choice(fsrc + list(extra)), r.choice((0, 0x10)), r.choice((0, 0x20)))  # noqa
        f0 = rc_inputs(*(fin((nv11.RC_E_TIMES_F,)) for _ in range(4)))
        f1 = (fin() << 24) | (fin() << 16) | (rc_in(r.choice(fsrc), r.choice((0, 0x10)), r.choice((0, 0x20))) << 8) | 0x80
        self.m("RC_IN_ALPHA", ia0, ia1, ic0, ic1, c0, c1)
        self.m("RC_OUT_ALPHA", oa0, oa1, oc0, oc1, f0, f1)

    # ---- fixed-function state ---------------------------------------------------------------------------------
    def raster_state(self):
        r = self.r
        if r.random() < 0.5:
            self.m("BLEND_FUNC_ENABLE", 0)
        else:
            eq = r.choice((0x8006, 0x8007, 0x8008, 0x800A, 0x800B))
            self.m("BLEND_FUNC_SRC", 1, 1)
            self.m("BLEND_EQUATION", eq)
            self.m("BLEND_FUNC_ENABLE", 1)
        if r.random() < 0.3:
            self.m("ALPHA_FUNC_FUNC", r.randint(0x200, 0x207), r.choice((0, 1, 127, 128, 254, 255, r.randint(0, 255))))
            self.m("ALPHA_FUNC_ENABLE", 1)
        else:
            self.m("ALPHA_FUNC_ENABLE", 0)
        if not self.verified and r.random() < 0.3:
            self.m("COLOR_MASK", sum(r.randint(0, 1) << (8 * k) for k in range(4)))
        else:
            self.m("COLOR_MASK", 0x01010101)

    def render_target(self, fmt, w, h, off=None):
        r = self.r
        cpp = 1 if fmt == "B8" else 4
        pitch = ((w * cpp + 63) & ~63) + 64 * r.randint(0, 1)
        if off is None:
            off = RT_AREA + 128 * r.randint(0, 64)
        nbytes = pitch * h
        self.upload(off, self.rand_words((nbytes + 3) // 4))          # background for blending / masks
        self.m("RT_FORMAT", 0x100 | FMT[fmt], (pitch << 16) | pitch, off)
        self.m("RT_HORIZ", (w << 16) | 0, (h << 16) | 0)
        self.m("VIEWPORT_CLIP_HORIZ", ((w - 1) << 16) | 0x08000800)
        self.m("VIEWPORT_CLIP_VERT", ((h - 1) << 16) | 0x08000800)
        self.regions.append(dict(off=off, nbytes=nbytes, w=w, h=h, pitch=pitch, cpp=cpp, fmt=fmt))
        return off, pitch

    # ---- primitives -------------------------------------------------------------------------------------------
    def coord_map(self, tex, x0, x1):
        """texture coordinates at two screen positions (one axis), texel-exact (verified) or arbitrary"""
        r = self.r
        n = tex["w"]
        if self.verified:
            k = 1
        else:
            k = r.choice((1, 2, 0.5, -1, 0.75, 1.25))
        s0 = r.randint(-n // 2, n) + (0 if self.verified else r.choice((0, 0.25, 0.5)))
        s1 = s0 + k * (x1 - x0)
        if not tex["rect"]:
            s0, s1 = s0 / n, s1 / n
        return s0, s1

    def quad(self, tex, W, H):
        r = self.r
        x0, x1 = sorted(r.sample(range(0, W + 1), 2)) if W > 1 else (0, W)
        y0, y1 = sorted(r.sample(range(0, H + 1), 2)) if H > 1 else (0, H)
        if not self.verified and r.random() < 0.3:
            x0 -= r.randint(0, 8)
            y1 += r.randint(0, 8)                # partly off the target: clipped
        maps = []
        for u in range(2):
            t = tex[u] or dict(w=1, h=1, rect=True)
            sx = self.coord_map(t, x0, x1)
            ty = self.coord_map(dict(t, w=t["h"]), y0, y1)
            maps.append((sx, ty))
        self.colour()
        self.m("VERTEX_BEGIN_END", 8)
        for (x, ix), (y, iy) in (((x0, 0), (y0, 0)), ((x1, 1), (y0, 0)), ((x1, 1), (y1, 1)), ((x0, 0), (y1, 1))):
            for u, name in ((0, "VERTEX_TX0_2F"), (1, "VERTEX_TX1_2F")):
                (sx, ty) = maps[u]
                self.m(name, fw(sx[ix]), fw(ty[iy]))
            self.m("VERTEX_POS_3F", fw(x), fw(y), 0)
        self.m("VERTEX_BEGIN_END", 0)

    def colour(self):
        r = self.r
        if self.verified:
            return
        self.m("VERTEX_COL_4F", *[fw(r.choice((0.0, 1.0, r.random()))) for _ in range(4)])
        self.m("VERTEX_COL2_3F", *[fw(r.choice((0.0, 1.0, r.random()))) for _ in range(3)])

    def triangles(self, tex, W, H):
        """arbitrary triangles / fans / strips, optional perspective (unverified raster rules)"""
        r = self.r
        prim = r.choice((5, 6, 7, 10))
        nv = 3 if prim == 5 else r.randint(3, 6)
        persp = r.random() < 0.4
        self.colour()
        self.m("VERTEX_BEGIN_END", prim)
        for _ in range(nv):
            x = r.choice((r.randint(-4, W + 4), r.uniform(-4, W + 4), r.randint(0, 2 * W) / 2))
            y = r.choice((r.randint(-4, H + 4), r.uniform(-4, H + 4), r.randint(0, 2 * H) / 2))
            for u, name in ((0, "VERTEX_TX0_4F"), (1, "VERTEX_TX1_4F")):
                t = tex[u] or dict(w=1, h=1, rect=True)
                s, tt = r.uniform(-1, t["w"] + 1), r.uniform(-1, t["h"] + 1)
                if not t["rect"]:
                    s, tt = s / t["w"], tt / t["h"]
                self.m(name, fw(s), fw(tt), 0, fw(1.0))
            if persp:
                wv = r.choice((0.5, 1.0, 2.0, r.uniform(0.25, 4)))
                self.m("VERTEX_POS_4F", fw(x * wv), fw(y * wv), 0, fw(wv))
            else:
                self.m("VERTEX_POS_3F", fw(x), fw(y), 0)
        self.m("VERTEX_BEGIN_END", 0)

    # ---- a scene ----------------------------------------------------------------------------------------------
    def scene(self):
        r = self.r
        fmts = ["A8R8G8B8", "B8"] + ([] if self.verified else ["X8R8G8B8"])
        W, H = r.randint(1, self.max_size), r.randint(1, self.max_size)
        fmt = r.choice(fmts)
        rt_off, rt_pitch = self.render_target(fmt, W, H)
        for _ in range(r.randint(1, self.max_draws)):
            tex = [None, None]
            for u in range(2):
                if r.random() < 0.75:
                    tex[u] = self.texture(u)
                else:
                    self.m(C3D["TEX_ENABLE"] + 4 * u, 0)
            self.combiners(tex)
            self.raster_state()
            if self.verified or r.random() < 0.5:
                self.quad(tex, W, H)
            else:
                self.triangles(tex, W, H)
        # a feedback pass: the next target reads this one through unit 0 (the LLM's pattern)
        if fmt == "A8R8G8B8" and r.random() < 0.6:
            self.steps.append(dict(op="barrier"))
            src = dict(name="A8R8G8B8_RECT", w=W, h=H, rect=True, off=rt_off)
            self.m(C3D["TEX_OFFSET"], rt_off)
            self.m(C3D["TEX_FORMAT"], (3 << 28) | (3 << 24) | (1 << 12) | (5 << 4) | TEXFMT["A8R8G8B8_RECT"] | 1)
            self.m(C3D["TEX_NPOT_PITCH"], rt_pitch << 16)
            self.m(C3D["TEX_NPOT_SIZE"], (((W + 1) & ~1) << 16) | H)
            self.m(C3D["TEX_FILTER"], 0x11000000)
            self.m(C3D["TEX_ENABLE"], 0x40000000)
            self.m(C3D["TEX_ENABLE"] + 4, 0)
            W2, H2 = r.randint(1, self.max_size), r.randint(1, self.max_size)
            off2 = RT_AREA + 0x80000 + 128 * r.randint(0, 64)
            self.render_target(r.choice(fmts), W2, H2, off2)
            self.combiners([src, None])
            self.raster_state()
            self.quad([src, None], W2, H2)
        self.steps.append(dict(op="sync"))
        return dict(seed=self.seed, verified=self.verified, steps=self.steps, regions=self.regions)


def generate(seed, verified=True, **kw):
    return SceneGen(seed, verified, **kw).scene()


# ---- running a scene through the driver --------------------------------------------------------------------------
def run_scene(gpu, scene, upto=None, on_step=None):
    """replay a scene on an initialised nv11.Nv11 (bring_up + init_3d done). upto: number of draws to run (for
    bisection: steps after the upto-th VERTEX_BEGIN_END(0) are skipped, then a sync)."""
    s = nv11.SUBC_3D
    draws = 0
    for i, st in enumerate(scene["steps"]):
        op = st["op"]
        if op == "upload":
            gpu.fb_write(st["off"], st["words"])
        elif op == "m":
            gpu.mthd(s, st["mthd"], *st["data"])
            if st["mthd"] == C3D["VERTEX_BEGIN_END"] and st["data"] == [0]:
                draws += 1
                if upto is not None and draws >= upto:
                    break
        elif op == "barrier":
            for u in range(2):
                gpu.mthd(s, C3D["TEX_OFFSET"] + 4 * u, last_value(scene["steps"], i, C3D["TEX_OFFSET"] + 4 * u))
            gpu.fence()
        elif op == "sync":
            gpu.sync()
        if on_step:
            on_step(i, st)
    gpu.sync()


def last_value(steps, i, mthd):
    for st in reversed(steps[:i]):
        if st["op"] == "m" and st["mthd"] == mthd:
            return st["data"][0]
    return 0


def read_regions(gpu, scene):
    out = []
    for rg in scene["regions"]:
        n = (rg["nbytes"] + 3) // 4
        words = gpu.fb_read(rg["off"], n)
        out.append(struct.pack(f"<{n}I", *words)[:rg["nbytes"]])
    return out


if __name__ == "__main__":
    print(json.dumps(generate(int(sys.argv[1]) if len(sys.argv) > 1 else 0, "--unverified" not in sys.argv),
                     indent=1)[:4000])
