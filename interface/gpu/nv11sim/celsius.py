"""The celsius 3D object (class 0x96, NV11's "NV15_3D") as PGRAPH executes it: method state, vertex assembly,
primitive set-up, rasterisation, texturing, register combiners, alpha test, blending, colour mask, render target.

Rasterisation (ASSUMED, consistent with every measured axis-aligned quad): a pixel is covered when its centre
(x + 0.5, y + 0.5) is inside the triangle, with the top-left rule on edges; QUADS split as (0,1,2)(0,2,3);
attributes are planes through the vertices evaluated at the pixel centre in float64 (gradient form, which is exact
for the integer / half-integer maps the LLM passes use); perspective: attributes / W and 1 / W interpolated, then
divided (MEASURED exact for VERTEX_POS_4F on the card). Vertices are not snapped to a sub-pixel grid (unknown).
"""
import numpy as np

from common import (SimUnsupported, SimError, u2f, INTR_ERROR, NS_DATA_ERROR, NST_BAD_ARGUMENT, NS_LIMIT_COLOR,
                    NST_PROTECTION_FAULT)
import combiners as RC
import fast
from texture import Unit

M_NOP, M_NOTIFY = 0x100, 0x104
RT_HORIZ, RT_VERT, RT_FORMAT, RT_PITCH, COLOR_OFFSET, ZETA_OFFSET = 0x200, 0x204, 0x208, 0x20C, 0x210, 0x214
TEX_OFFSET, TEX_FORMAT, TEX_ENABLE, TEX_NPOT_PITCH, TEX_NPOT_SIZE = 0x218, 0x220, 0x228, 0x230, 0x240
TEX_FILTER, TEX_PALETTE_OFFSET = 0x248, 0x250
RC_IN_ALPHA, RC_FINAL1 = 0x260, 0x28C
CLIP_H, CLIP_V, CLIP_MODE = 0x2C0, 0x2E0, 0x2B4
ALPHA_FUNC_ENABLE, BLEND_FUNC_ENABLE, CULL_FACE_ENABLE, DEPTH_TEST_ENABLE, DITHER_ENABLE = 0x300, 0x304, 0x308, 0x30C, 0x310
LIGHTING_ENABLE, VERTEX_WEIGHT_ENABLE, STENCIL_ENABLE, POLYGON_SMOOTH_ENABLE = 0x314, 0x328, 0x32C, 0x324
ALPHA_FUNC_FUNC, ALPHA_FUNC_REF, BLEND_FUNC_SRC, BLEND_FUNC_DST, BLEND_COLOR, BLEND_EQUATION = \
    0x33C, 0x340, 0x344, 0x348, 0x34C, 0x350
COLOR_MASK, SHADE_MODEL, POLYGON_MODE_FRONT, POLYGON_MODE_BACK, CULL_FACE, FRONT_FACE = \
    0x358, 0x37C, 0x38C, 0x390, 0x39C, 0x3A0
FOG_ENABLE, TEX_GEN_MODE, TEX_MATRIX_ENABLE, VIEW_MATRIX_ENABLE = 0x2A4, 0x3C0, 0x3E0, 0x3E8
PROJECTION_MATRIX, VIEWPORT_TRANSLATE = 0x500, 0x6E8
BEGIN_END = 0xDFC

PRIMS = {5: "TRIANGLES", 6: "TRIANGLE_STRIP", 7: "TRIANGLE_FAN", 8: "QUADS", 9: "QUAD_STRIP", 10: "POLYGON"}
BLEND_EQ = {0x8006: "add", 0x8007: "min", 0x8008: "max", 0x800A: "sub", 0x800B: "rsub"}
ALPHA_FUNCS = {0x200: lambda a, r: np.zeros(a.shape, bool), 0x201: np.less, 0x202: np.equal,
               0x203: np.less_equal, 0x204: np.greater, 0x205: np.not_equal, 0x206: np.greater_equal,
               0x207: lambda a, r: np.ones(a.shape, bool)}
RT_FMT = {0x3: ("R5G6B5", 2), 0x5: ("X8R8G8B8", 4), 0x8: ("A8R8G8B8", 4), 0x9: ("B8", 1)}
IDENTITY = [0x3F800000 if i // 4 == i % 4 else 0 for i in range(16)]


def plane(f0, f1, f2, p0, p1, p2):
    """gradient form of the attribute plane through three vertices: -> (f0, dfdx, dfdy) relative to p0"""
    x0, y0 = p0
    a = (p1[0] - x0) * (p2[1] - y0) - (p1[1] - y0) * (p2[0] - x0)
    dfdx = ((f1 - f0) * (p2[1] - y0) - (f2 - f0) * (p1[1] - y0)) / a
    dfdy = ((f2 - f0) * (p1[0] - x0) - (f1 - f0) * (p2[0] - x0)) / a
    return f0, dfdx, dfdy


class Vertex:
    __slots__ = ("x", "y", "iw", "attr", "col", "col2")


class Celsius:
    CLASS = 0x96

    def __init__(self, card):
        self.card = card
        self.m = [0] * 0x800                     # last value of every method (index = method >> 2)
        self.dma = {}                            # method -> ctxdma instance
        self.prim = 0
        self.verts = []
        self.nprim_verts = 0
        self.cur_tx = [[0.0, 0.0, 0.0, 1.0], [0.0, 0.0, 0.0, 1.0]]
        self.cur_col = [1.0, 1.0, 1.0, 1.0]
        self.cur_col2 = [0.0, 0.0, 0.0]
        self.pos = [0.0, 0.0, 0.0, 1.0]
        self.version = 0
        self.checked = -1
        self.stats = dict(prims=0, triangles=0, rects=0, pixels=0, draws=0, c_prims=0, numpy_prims=0)
        self.rc_ok = {}

    # ---- method entry ------------------------------------------------------------------------------------------
    def method(self, subc, mthd, data):
        c = self.card
        i = mthd >> 2
        if mthd < 0x100 or mthd >= 0x2000:
            return c.pgraph_illegal(subc, mthd, data)
        if 0x180 <= mthd < 0x200:                  # DMA objects (the puller has turned the handle into an instance)
            self.dma[mthd] = data
            self.m[i] = data
            self.version += 1
            return
        if mthd >= 0xC00:
            return self.vertex_method(subc, mthd, data)
        # argument checks the card makes (MEASURED: texalign/rtalign probes, Minueza 2048-row probe, doom_probe)
        if mthd == COLOR_OFFSET and data % 64:
            return c.pgraph_error(INTR_ERROR, NS_DATA_ERROR, NST_BAD_ARGUMENT, subc, mthd, data,
                                  "COLOR_OFFSET not 64-byte aligned")
        if mthd == RT_PITCH and ((data & 0xFFFF) % 64 or (data & 0xFFFF) == 0):
            return c.pgraph_error(INTR_ERROR, NS_DATA_ERROR, NST_BAD_ARGUMENT, subc, mthd, data,
                                  "colour pitch not a multiple of 64 (pitch 32 measured rejected)")
        if mthd in (TEX_OFFSET, TEX_OFFSET + 4) and data % 128:
            return c.pgraph_error(INTR_ERROR, NS_DATA_ERROR, NST_BAD_ARGUMENT, subc, mthd, data,
                                  "TEX_OFFSET not 128-byte aligned")
        if mthd in (TEX_NPOT_PITCH, TEX_NPOT_PITCH + 4) and ((data >> 16) % 64 or (data >> 16) == 0):
            return c.pgraph_error(INTR_ERROR, NS_DATA_ERROR, NST_BAD_ARGUMENT, subc, mthd, data,
                                  "TEX_NPOT_PITCH not a multiple of 64")
        if mthd in (TEX_NPOT_SIZE, TEX_NPOT_SIZE + 4) and ((data & 0xFFFF) >= 2048 or (data >> 16) > 2048):
            return c.pgraph_error(INTR_ERROR, NS_DATA_ERROR, NST_BAD_ARGUMENT, subc, mthd, data,
                                  "RECT texture 2048 rows or more (measured) / wider than 2048 (assumed)")
        if mthd == BEGIN_END:
            return self.begin_end(data)
        self.m[i] = data
        self.version += 1
        # side effects on the hazard model
        if mthd in (RT_FORMAT, RT_PITCH, COLOR_OFFSET):
            c.drain_tex("render target change")
        elif TEX_OFFSET <= mthd < TEX_OFFSET + 8 or TEX_FORMAT <= mthd < TEX_FORMAT + 8 or \
                TEX_ENABLE <= mthd < TEX_ENABLE + 8:
            c.tex_invalidate((mthd >> 2) & 1, palette=False)
        elif TEX_PALETTE_OFFSET <= mthd < TEX_PALETTE_OFFSET + 8:
            c.tex_invalidate((mthd >> 2) & 1, palette=True)
        elif mthd == M_NOTIFY and data:
            c.unverified.add("NOTIFY requested (notifier writes not modelled)")

    # ---- vertices --------------------------------------------------------------------------------------------
    def vertex_method(self, subc, mthd, data):
        f = u2f(data)
        if 0xC00 <= mthd < 0xC0C:                  # POS_3F
            k = (mthd - 0xC00) >> 2
            self.pos[k] = f
            if k == 2:
                self.emit(self.pos[0], self.pos[1], 1.0)
        elif 0xC18 <= mthd < 0xC28:                # POS_4F
            k = (mthd - 0xC18) >> 2
            self.pos[k] = f
            if k == 3:
                self.emit(self.pos[0], self.pos[1], f)
        elif 0xC50 <= mthd < 0xC60:                # COL_4F
            self.cur_col[(mthd - 0xC50) >> 2] = f
        elif 0xC80 <= mthd < 0xC8C:                # COL2_3F
            self.cur_col2[(mthd - 0xC80) >> 2] = f
        elif 0xC30 <= mthd < 0xC3C or 0xCE0 <= mthd < 0xCE4:    # normal, fog coordinate: unused without lighting/fog
            pass
        elif mthd in (0xC90, 0xC94):               # TX0_2F
            self.cur_tx[0][(mthd - 0xC90) >> 2] = f
            self.cur_tx[0][2:] = [0.0, 1.0]
        elif 0xCA0 <= mthd < 0xCB0:                # TX0_4F
            self.cur_tx[0][(mthd - 0xCA0) >> 2] = f
        elif mthd in (0xCB8, 0xCBC):               # TX1_2F
            self.cur_tx[1][(mthd - 0xCB8) >> 2] = f
            self.cur_tx[1][2:] = [0.0, 1.0]
        elif 0xCC8 <= mthd < 0xCD8:                # TX1_4F
            self.cur_tx[1][(mthd - 0xCC8) >> 2] = f
        elif mthd == 0xC98 or mthd == 0xCC0:       # TX0_2I / TX1_2I: t << 16 | s, signed 16-bit texels
            u = 0 if mthd == 0xC98 else 1
            s, t = data & 0xFFFF, data >> 16
            self.cur_tx[u][:] = [float(s - (s >> 15 << 16)), float(t - (t >> 15 << 16)), 0.0, 1.0]
            self.card.unverified.add("VERTEX_TX*_2I")
        elif mthd == 0xCEC:                        # EDGEFLAG
            pass
        elif mthd == BEGIN_END:
            self.begin_end(data)
        else:
            self.m[mthd >> 2] = data
            self.card.unmodelled_method(self.CLASS, mthd, data)

    def begin_end(self, data):
        self.m[BEGIN_END >> 2] = data
        if data == 0:
            self.prim = 0
            self.verts = []
            return
        if data not in PRIMS:
            raise SimUnsupported(f"VERTEX_BEGIN_END primitive {data} (points/lines are not modelled)")
        self.prim = data
        self.verts = []
        self.nprim_verts = 0
        self.stats["draws"] += 1

    def emit(self, X, Y, W):
        if not self.prim:
            self.card.unverified.add("vertex outside BEGIN_END (ignored)")
            return
        m = self.m
        if m[PROJECTION_MATRIX >> 2:(PROJECTION_MATRIX >> 2) + 16] != IDENTITY:
            raise SimUnsupported("PROJECTION_MATRIX other than identity")
        tx, ty = u2f(m[VIEWPORT_TRANSLATE >> 2]), u2f(m[(VIEWPORT_TRANSLATE >> 2) + 1])
        if W == 0:
            raise SimUnsupported("vertex with W = 0")
        v = Vertex()
        iw = 1.0 / np.float64(W)
        v.x, v.y, v.iw = X * iw + tx + 2048.0, Y * iw + ty + 2048.0, iw
        v.attr = np.array(self.cur_tx[0] + self.cur_tx[1], np.float64)
        v.col, v.col2 = tuple(self.cur_col), tuple(self.cur_col2)
        vs = self.verts
        vs.append(v)
        n = len(vs)
        p = self.prim
        if p == 8:
            if n == 4:
                self.quad(vs[0], vs[1], vs[2], vs[3])
                self.verts = []
        elif p == 5:
            if n == 3:
                self.triangles([(vs[0], vs[1], vs[2])])
                self.verts = []
        elif p in (7, 10):
            if n >= 3:
                self.triangles([(vs[0], vs[-2], vs[-1])])
        elif p == 6:
            if n >= 3:
                self.triangles([(vs[-3], vs[-2], vs[-1]) if n % 2 else (vs[-2], vs[-3], vs[-1])])
        elif p == 9:
            if n >= 4 and n % 2 == 0:
                a, b, c_, d = vs[-4], vs[-3], vs[-1], vs[-2]
                self.quad(a, b, c_, d)

    # ---- state checks ------------------------------------------------------------------------------------------
    def check_state(self):
        if self.checked == self.version:
            return
        m = self.m
        bad = []
        for mt, name, ok in ((FOG_ENABLE, "FOG_ENABLE", (0,)), (LIGHTING_ENABLE, "LIGHTING_ENABLE", (0,)),
                             (DEPTH_TEST_ENABLE, "DEPTH_TEST_ENABLE (Z buffer)", (0,)),
                             (STENCIL_ENABLE, "STENCIL_ENABLE", (0,)), (VERTEX_WEIGHT_ENABLE, "VERTEX_WEIGHT", (0,)),
                             (POLYGON_SMOOTH_ENABLE, "POLYGON_SMOOTH", (0,)),
                             (POLYGON_MODE_FRONT, "POLYGON_MODE_FRONT", (0x1B02,)),
                             (POLYGON_MODE_BACK, "POLYGON_MODE_BACK", (0x1B02,))):
            if m[mt >> 2] not in ok:
                bad.append(f"{name} = {m[mt >> 2]:#x}")
        for u in range(2):
            if m[(TEX_ENABLE >> 2) + u] & 0x40000000:
                if m[(TEX_MATRIX_ENABLE >> 2) + u]:
                    bad.append(f"TEX_MATRIX_ENABLE({u})")
                if any(m[(TEX_GEN_MODE >> 2) + 4 * u + k] for k in range(4)):
                    bad.append(f"TEX_GEN_MODE({u})")
        if bad:
            raise SimUnsupported("state not modelled: " + ", ".join(bad))
        self.checked = self.version

    def target(self):
        m = self.m
        fmt = m[RT_FORMAT >> 2]
        if (fmt >> 8) & 3 != 1:
            raise SimUnsupported(f"RT_FORMAT {fmt:#x}: only LINEAR render targets are modelled")
        col = fmt & 0x1F
        if col not in RT_FMT:
            raise SimUnsupported(f"RT_FORMAT colour {col:#x} not modelled")
        name, cpp = RT_FMT[col]
        if name in ("X8R8G8B8", "R5G6B5"):
            self.card.unverified.add(f"render target {name}")
        base, limit = self.card.ctxdma_range(self.dma.get(0x194), "DMA_COLOR")
        pitch = m[RT_PITCH >> 2] & 0xFFFF
        return name, cpp, base + m[COLOR_OFFSET >> 2], pitch, base, limit

    def clip(self):
        m = self.m
        h, v = m[RT_HORIZ >> 2], m[RT_VERT >> 2]
        x0, x1 = h & 0xFFFF, (h & 0xFFFF) + (h >> 16)
        y0, y1 = v & 0xFFFF, (v & 0xFFFF) + (v >> 16)
        ch, cv = m[CLIP_H >> 2], m[CLIP_V >> 2]
        cx0, cx1 = (ch & 0xFFFF) - 2048, (ch >> 16) - 2048 + 1      # (max << 16 | min), both +2048, max inclusive
        cy0, cy1 = (cv & 0xFFFF) - 2048, (cv >> 16) - 2048 + 1
        return max(x0, cx0), min(x1, cx1), max(y0, cy0), min(y1, cy1)

    # ---- primitives -------------------------------------------------------------------------------------------
    def quad(self, v0, v1, v2, v3):
        """fast path for an axis-aligned rectangle whose two triangles share one attribute plane (every LLM pass);
        otherwise two triangles"""
        xs, ys = (v0.x, v1.x, v2.x, v3.x), (v0.y, v1.y, v2.y, v3.y)
        rect = (len(set(xs)) == 2 and len(set(ys)) == 2 and v0.iw == v1.iw == v2.iw == v3.iw and
                ((v0.x == v1.x and v2.x == v3.x and v1.y == v2.y and v3.y == v0.y) or
                 (v0.y == v1.y and v2.y == v3.y and v1.x == v2.x and v3.x == v0.x)) and
                v0.col == v1.col == v2.col == v3.col and v0.col2 == v1.col2 == v2.col2 == v3.col2)
        if rect:
            a, b, c = (v0.x, v0.y), (v1.x, v1.y), (v2.x, v2.y)
            d = (v3.x, v3.y)
            f1 = plane(v0.attr, v1.attr, v2.attr, a, b, c)
            f2 = plane(v0.attr, v2.attr, v3.attr, a, c, d)
            if np.array_equal(f1[1], f2[1]) and np.array_equal(f1[2], f2[2]) and self.cull_ok(v0, v1, v2):
                xmin, xmax, ymin, ymax = min(xs), max(xs), min(ys), max(ys)
                cx0, cx1, cy0, cy1 = self.clip()
                px0 = max(int(np.ceil(xmin - 0.5)), cx0)
                px1 = min(int(np.ceil(xmax - 0.5)), cx1)
                py0 = max(int(np.ceil(ymin - 0.5)), cy0)
                py1 = min(int(np.ceil(ymax - 0.5)), cy1)
                self.stats["rects"] += 1
                if px1 <= px0 or py1 <= py0:
                    return
                yy, xx = np.mgrid[py0:py1, px0:px1]
                xx, yy = xx.ravel(), yy.ravel()
                self.shade(xx, yy, f1, a, None, v0, rect=(px0, py0, px1, py1))
                return
        self.triangles([(v0, v1, v2), (v0, v2, v3)])

    def cull_ok(self, a, b, c):
        if not self.m[CULL_FACE_ENABLE >> 2]:
            return True
        area = (b.x - a.x) * (c.y - a.y) - (b.y - a.y) * (c.x - a.x)
        # window y grows downwards: area > 0 here is clockwise on screen
        ccw = area < 0
        front = ccw if self.m[FRONT_FACE >> 2] == 0x901 else not ccw
        mode = self.m[CULL_FACE >> 2]
        self.card.unverified.add("face culling")
        if mode == 0x408:
            return False
        return not front if mode == 0x404 else front

    def triangles(self, tris):
        cx0, cx1, cy0, cy1 = self.clip()
        for v0, v1, v2 in tris:
            self.stats["triangles"] += 1
            a, b, c = (v0.x, v0.y), (v1.x, v1.y), (v2.x, v2.y)
            area = (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
            if area == 0 or not self.cull_ok(v0, v1, v2):
                continue
            if area < 0:                                   # orient so that the edge functions are positive inside
                v1, v2, b, c = v2, v1, c, b
                area = -area
            X0 = max(int(np.floor(min(a[0], b[0], c[0]))), cx0)
            X1 = min(int(np.ceil(max(a[0], b[0], c[0]))) + 1, cx1)
            Y0 = max(int(np.floor(min(a[1], b[1], c[1]))), cy0)
            Y1 = min(int(np.ceil(max(a[1], b[1], c[1]))) + 1, cy1)
            if X1 <= X0 or Y1 <= Y0:
                continue
            if fast.lib() is not None:                     # same expression, same float64 rounding, in C
                xx, yy = fast.cover_tri((a[0], a[1], b[0], b[1], c[0], c[1]), X0, X1, Y0, Y1)
                if not len(xx):
                    continue
            else:
                yy, xx = np.mgrid[Y0:Y1, X0:X1]
                px, py = xx.ravel() + 0.5, yy.ravel() + 0.5
                inside = np.ones(px.shape, bool)
                for p, q in ((a, b), (b, c), (c, a)):
                    dx, dy = q[0] - p[0], q[1] - p[1]
                    e = dx * (py - p[1]) - dy * (px - p[0])
                    topleft = dy < 0 or (dy == 0 and dx > 0)
                    inside &= (e >= 0) if topleft else (e > 0)
                if not inside.any():
                    continue
                xx, yy = xx.ravel()[inside], yy.ravel()[inside]
            persp = not (v0.iw == v1.iw == v2.iw)
            if persp:
                fa = plane(v0.attr * v0.iw, v1.attr * v1.iw, v2.attr * v2.iw, a, b, c)
                fw = plane(v0.iw, v1.iw, v2.iw, a, b, c)
            else:
                fa, fw = plane(v0.attr, v1.attr, v2.attr, a, b, c), None
            smooth = not (v0.col == v1.col == v2.col and v0.col2 == v1.col2 == v2.col2)
            self.shade(xx, yy, fa, a, fw, v2, smooth=smooth)

    # ---- fragments --------------------------------------------------------------------------------------------
    def shade(self, xx, yy, fa, origin, fw, pv, rect=None, smooth=False):
        """fragments at integer pixels (xx, yy): texture, combine, test, blend, write"""
        card = self.card
        self.check_state()
        m = self.m
        n = len(xx)
        self.stats["pixels"] += n
        words = tuple(m[(RC_IN_ALPHA >> 2) + k] for k in range(12))
        used = RC.inputs_used(words)
        base0 = card.ctxdma_range(self.dma.get(0x184), "DMA_TEXTURE0", need=False)[0]
        base1 = card.ctxdma_range(self.dma.get(0x188), "DMA_TEXTURE1", need=False)[0]
        gen = card.begin_draw()
        units = [None, None]
        for u in range(2):
            if not m[(TEX_ENABLE >> 2) + u] & 0x40000000:
                if f"tex{u}" in used:
                    raise SimUnsupported(f"combiners read tex{u} but texture unit {u} is disabled")
                continue
            st = dict(offset=m[(TEX_OFFSET >> 2) + u], format=m[(TEX_FORMAT >> 2) + u],
                      npot_pitch=m[(TEX_NPOT_PITCH >> 2) + u], npot_size=m[(TEX_NPOT_SIZE >> 2) + u],
                      filter=m[(TEX_FILTER >> 2) + u], palette=m[(TEX_PALETTE_OFFSET >> 2) + u])
            units[u] = Unit(u, st, (base0, base1), card.unverified)
        colours = {}
        if used & {"primary", "secondary", "spare0_sec"}:
            if smooth and m[SHADE_MODEL >> 2] != 0x1D00:
                raise SimUnsupported("smooth-shaded vertex colours (interpolation precision not modelled)")
            card.unverified.add("vertex colour float -> 8-bit conversion (round)")
            to8 = lambda v: int(np.floor(min(max(v, 0.0), 1.0) * 255 + 0.5))   # noqa: E731
            c, c2 = pv.col, pv.col2
            colours["primary"] = [to8(c[2]), to8(c[1]), to8(c[0]), to8(c[3])]
            colours["secondary"] = [to8(c2[2]), to8(c2[1]), to8(c2[0]), 0]
        if "fog" in used:
            raise SimUnsupported("combiner input FOG")
        if card.draw_log is not None:
            card.draw_log[gen] = dict(
                draw=self.stats["draws"], prim=PRIMS.get(self.prim, self.prim), pixels=n,
                fa=[np.array(f, np.float64).tolist() for f in fa], origin=tuple(origin),
                fw=None if fw is None else [float(v) for v in fw], colours=colours,
                units=[None if u is None else dict(name=u.name, base=u.base, w=u.w, h=u.h, pitch=u.pitch,
                                                   wrap=(u.ws, u.wt), palette=u.palette) for u in units],
                state={k: m[v >> 2] for k, v in (("RT_FORMAT", RT_FORMAT), ("RT_PITCH", RT_PITCH),
                                                 ("COLOR_OFFSET", COLOR_OFFSET), ("BLEND_ENABLE", BLEND_FUNC_ENABLE),
                                                 ("BLEND_EQUATION", BLEND_EQUATION), ("BLEND_SRC", BLEND_FUNC_SRC),
                                                 ("BLEND_DST", BLEND_FUNC_DST), ("ALPHA_ENABLE", ALPHA_FUNC_ENABLE),
                                                 ("ALPHA_FUNC", ALPHA_FUNC_FUNC), ("ALPHA_REF", ALPHA_FUNC_REF),
                                                 ("COLOR_MASK", COLOR_MASK))},
                rc=[f"{w:08x}" for w in words])
        if fast.lib() is not None and self.shade_c(xx, yy, fa, origin, fw, units, colours, words, gen):
            return
        self.stats["numpy_prims"] += 1
        px = xx + (0.5 - origin[0])
        py = yy + (0.5 - origin[1])
        A = fa[0][None, :] + px[:, None] * fa[1][None, :] + py[:, None] * fa[2][None, :]
        if fw is not None:
            W = fw[0] + px * fw[1] + py * fw[2]
            A = A / W[:, None]
        regs = {}
        for u, unit in enumerate(units):
            if unit is None:
                continue
            s, t, q = A[:, 4 * u], A[:, 4 * u + 1], A[:, 4 * u + 3]
            if not (q == 1.0).all():
                s, t = s / q, t / q
            texels, reads = unit.fetch(card.vram, card.vram32, s, t)
            card.check_fetch(u, reads, gen, unit)
            regs[f"tex{u}"] = texels
        for k, v in colours.items():
            regs[k] = np.broadcast_to(np.array(v, np.int32), (n, 4))
        out = RC.combine(words, regs, n)
        # alpha test (MEASURED: on the combiner output alpha, before blending)
        if m[ALPHA_FUNC_ENABLE >> 2]:
            func = m[ALPHA_FUNC_FUNC >> 2]
            if func not in ALPHA_FUNCS:
                raise SimUnsupported(f"ALPHA_FUNC {func:#x}")
            keep = ALPHA_FUNCS[func](out[:, 3], m[ALPHA_FUNC_REF >> 2] & 0xFF)
            if not keep.all():
                xx, yy, out = xx[keep], yy[keep], out[keep]
            if len(xx) == 0:
                return
        self.rop(xx, yy, out, gen)

    # ---- the C kernel (frag.c): the same pipeline for the common cases; numpy (above) is the reference ---------
    C_KIND = {"A8R8G8B8_RECT": 0, "A8R8G8B8": 1, "X8R8G8B8": 1, "INDEX8": 2, "I8_RECT": 3, "I8": 4, "L8": 5}
    C_WRAP = {"repeat": 0, "mirror": 1, "edge": 2, "clamp": 2}
    C_BLEND = {0x8006: 0, 0x8007: 1, 0x8008: 2, 0x800A: 3, 0x800B: 4}

    def shade_c(self, xx, yy, fa, origin, fw, units, colours, words, gen):
        """-> True when the C kernel ran this primitive, False when numpy must (state it does not cover)"""
        card, m = self.card, self.m
        c = fast.Ctx()
        for u, unit in enumerate(units):
            if unit is None:
                continue
            kind = self.C_KIND.get(unit.name)
            if kind is None or (unit.cpp == 4 and unit.base & 3):
                return False
            for mode, size in ((unit.ws, unit.w), (unit.wt, unit.h)):
                if mode in ("repeat", "mirror") and size & (size - 1):
                    return False                               # numpy raises the SimUnsupported
            cu = c.u[u]
            cu.enabled, cu.kind, cu.xrgb, cu.lw, cu.lh = 1, kind, unit.name == "X8R8G8B8", unit.lw, unit.lh
            cu.wrap_s, cu.wrap_t = self.C_WRAP[unit.ws], self.C_WRAP[unit.wt]
            cu.base, cu.pitch, cu.w, cu.h, cu.palette = unit.base, unit.pitch or 0, unit.w, unit.h, unit.palette
            cu.epoch, cu.pepoch = card.epoch[f"t{u}"], card.epoch[f"p{u}"]
            cu.cepoch, cu.cgen = fast.ptr(card.cache_epoch[f"t{u}"]), fast.ptr(card.cache_gen[f"t{u}"])
            cu.pcepoch, cu.pcgen = fast.ptr(card.cache_epoch[f"p{u}"]), fast.ptr(card.cache_gen[f"p{u}"])
        # the combiner programme is validated once per (words, inputs) by a 1-fragment numpy evaluation
        key = (words, tuple(u is not None for u in units), tuple(sorted(colours)))
        ok = self.rc_ok.get(key)
        if ok is None:
            regs = {f"tex{u}": np.zeros((1, 4), np.int32) for u in range(2) if units[u] is not None}
            regs.update({k: np.array([v], np.int32) for k, v in colours.items()})
            try:
                RC.combine(words, regs, 1)
                ok = RC.stage_count(words[9])
            except SimUnsupported:
                ok = 0
            self.rc_ok[key] = ok
        if not ok:
            return False
        c.stages = ok
        name, cpp, off, pitch, dbase, dlimit = self.target()
        kind = {"A8R8G8B8": 0, "B8": 1, "X8R8G8B8": 2}.get(name)
        if kind is None or (cpp == 4 and off & 3):
            return False
        c.blend = -1
        if m[BLEND_FUNC_ENABLE >> 2]:
            eq = self.C_BLEND.get(m[BLEND_EQUATION >> 2])
            if eq is None or (eq not in (1, 2) and (m[BLEND_FUNC_SRC >> 2], m[BLEND_FUNC_DST >> 2]) != (1, 1)):
                return False
            c.blend = eq
        c.atest = -1
        if m[ALPHA_FUNC_ENABLE >> 2]:
            func = m[ALPHA_FUNC_FUNC >> 2]
            if func not in ALPHA_FUNCS:
                return False
            c.atest, c.atest_ref = func - 0x200, m[ALPHA_FUNC_REF >> 2] & 0xFF
        if card.push_ctx is not None and len(xx):          # writes into the pushbuffer: numpy keeps the shadow
            lo, hi = card.push_ctx[0], card.push_ctx[0] + card.push_ctx[1] + 1
            if off + (int(yy.max()) + 1) * pitch > lo and off + int(yy.min()) * pitch < hi:
                return False
        mask = m[COLOR_MASK >> 2]
        c.bytemask = sum(0xFF << (8 * k) for k in range(4) if mask >> (8 * k) & 1)
        c.rt_kind, c.rt_off, c.rt_pitch, c.rt_lo, c.rt_hi = kind, off, pitch, dbase, dbase + dlimit
        c.vram = card.vram.ctypes.data_as(fast.ct.POINTER(fast.ct.c_uint8))
        c.byte_gen, c.word_gen = fast.ptr(card.byte_gen), fast.ptr(card.word_gen)
        c.vram_size = len(card.vram)
        c.gen, c.drained_tex = gen, card.drained_tex
        c.stop = card.policy.mode == "raise"
        for k in range(12):
            c.rc[k] = words[k]
        if colours:
            c.have_prim = c.have_sec = 1
            c.prim[:], c.sec[:] = colours["primary"], colours["secondary"]
        for k in range(8):
            c.f0[k], c.fdx[k], c.fdy[k] = float(fa[0][k]), float(fa[1][k]), float(fa[2][k])
        if fw is not None:
            c.persp, c.w0, c.wdx, c.wdy = 1, float(fw[0]), float(fw[1]), float(fw[2])
        c.ox, c.oy = float(origin[0]), float(origin[1])
        xs = np.ascontiguousarray(xx, np.int32)
        ys = np.ascontiguousarray(yy, np.int32)
        r = fast.lib().shade(fast.ct.byref(c), fast.ptr(xs), fast.ptr(ys), len(xs))
        self.stats["c_prims"] += 1
        if c.raw_hits:
            u = c.raw_unit
            card.policy.hit("texture-read-before-drain",
                            f"unit {u} ({units[u].name} at {units[u].base:#x}) reads {c.raw_hits} texels rendered "
                            f"since the last REF_CNT / render-target change, e.g. byte {c.raw_addr:#x}; the card "
                            f"returns old data here (needs REF_CNT between the passes)", dict(unit=u, addr=c.raw_addr))
        if c.stale_hits:
            u = c.stale_unit
            card.policy.hit("stale-texture-cache",
                            f"unit {u} ({'palette' if c.stale_pal else units[u].name} at {units[u].base:#x}) reads "
                            f"{c.stale_hits} texels whose bytes changed after this unit cached them, e.g. byte "
                            f"{c.stale_addr:#x}, with no TEX_OFFSET/FORMAT/ENABLE"
                            f"{'/PALETTE_OFFSET' if c.stale_pal else ''} rewrite in between (rebind needed)",
                            dict(unit=u, addr=c.stale_addr))
        if r == 1:
            raise SimError("C kernel stopped on a hazard that the policy did not raise")
        if c.err == 2:
            raise SimError(f"texel / palette read outside VRAM at {c.err_addr:#x}")
        if c.err == 3:
            card.pgraph_error(INTR_ERROR, NS_LIMIT_COLOR, NST_PROTECTION_FAULT, 0, BEGIN_END, 0,
                              "render target write outside DMA_COLOR (assumed error)")
        elif c.err:
            raise SimError(f"C kernel error {c.err}")
        return True

    def rop(self, xx, yy, out, gen):
        card = self.card
        m = self.m
        name, cpp, off, pitch, dbase, dlimit = self.target()
        addr = off + yy.astype(np.int64) * pitch + xx.astype(np.int64) * cpp
        if len(addr) and (addr.min() < dbase or addr.max() + cpp - 1 > dbase + dlimit or
                          addr.max() + cpp > len(card.vram)):
            return card.pgraph_error(INTR_ERROR, NS_LIMIT_COLOR, NST_PROTECTION_FAULT, 0, BEGIN_END, 0,
                                     "render target write outside DMA_COLOR (assumed error)")
        mask = m[COLOR_MASK >> 2]
        cmask = [bool(mask >> (8 * c) & 1) for c in range(4)]     # bytes B, G, R, A
        vram, vram32 = card.vram, card.vram32
        if name == "B8":
            if not cmask[0]:
                return
            src = out[:, 0]
            dst = vram[addr].astype(np.int32) if m[BLEND_FUNC_ENABLE >> 2] else None
            res = self.blend(src[:, None], None if dst is None else dst[:, None], out[:, 3:4], None)[:, 0]
            card.note_write(addr, 1, gen)
            vram[addr] = res.astype(np.uint8)
            return
        if cpp == 4:
            if off & 3:
                raise SimUnsupported("misaligned 32-bit render target")
            w = addr >> 2
            old = vram32[w].astype(np.int64)
            dst = None
            if m[BLEND_FUNC_ENABLE >> 2]:
                dst = np.stack([(old >> (8 * c)) & 255 for c in range(4)], 1).astype(np.int32)
            res = self.blend(out, dst, out[:, 3:4], None if dst is None else dst[:, 3:4])
            if name == "X8R8G8B8":
                res[:, 3] = 255
            new = (res[:, 0].astype(np.int64) | (res[:, 1].astype(np.int64) << 8) |
                   (res[:, 2].astype(np.int64) << 16) | (res[:, 3].astype(np.int64) << 24))
            bm = sum(0xFF << (8 * c) for c in range(4) if cmask[c])
            if bm != 0xFFFFFFFF:
                new = (old & ~bm & 0xFFFFFFFF) | (new & bm)
            card.note_write(addr, 4, gen)
            vram32[w] = new.astype(np.uint32)
            return
        # R5G6B5 (unverified: truncation, blending on 8-bit expanded values)
        old = vram[addr].astype(np.int32) | (vram[addr + 1].astype(np.int32) << 8)
        dst = None
        if m[BLEND_FUNC_ENABLE >> 2]:
            r, g, b = old >> 11 & 31, old >> 5 & 63, old & 31
            dst = np.stack([(b << 3) | (b >> 2), (g << 2) | (g >> 4), (r << 3) | (r >> 2), np.full_like(b, 255)], 1)
        res = self.blend(out, dst, out[:, 3:4], None if dst is None else dst[:, 3:4])
        new = ((res[:, 2] >> 3) << 11) | ((res[:, 1] >> 2) << 5) | (res[:, 0] >> 3)
        if not all(cmask[:3]):
            raise SimUnsupported("colour mask on an R5G6B5 target")
        card.note_write(addr, 2, gen)
        vram[addr] = (new & 255).astype(np.uint8)
        vram[addr + 1] = (new >> 8).astype(np.uint8)

    def blend(self, src, dst, sa, da):
        """src, dst: (n, k) int32 0..255; sa, da: (n, 1) source / destination alpha"""
        m = self.m
        if dst is None:
            return np.clip(src, 0, 255)
        eq = m[BLEND_EQUATION >> 2]
        if eq not in BLEND_EQ:
            raise SimUnsupported(f"BLEND_EQUATION {eq:#x}")
        e = BLEND_EQ[eq]
        if e == "min":
            return np.minimum(src, dst)
        if e == "max":
            return np.maximum(src, dst)
        sf, df = m[BLEND_FUNC_SRC >> 2], m[BLEND_FUNC_DST >> 2]
        if (sf, df) == (1, 1):
            if e == "add":
                return np.minimum(src + dst, 255)
            if e == "rsub":
                return np.maximum(dst - src, 0)
            return np.maximum(src - dst, 0)
        self.card.unverified.add(f"blend factors {sf:#x}/{df:#x} with {e} (rounding not measured)")
        bc = m[BLEND_COLOR >> 2]
        bcol = np.array([bc & 255, bc >> 8 & 255, bc >> 16 & 255, bc >> 24 & 255], np.int32)[:src.shape[1]]
        if da is None:
            da = np.full_like(sa, 255)

        def factor(f, is_src):
            if f == 0:
                return 0
            if f == 1:
                return 255
            if f == 0x300:
                return src
            if f == 0x301:
                return 255 - src
            if f == 0x302:
                return sa
            if f == 0x303:
                return 255 - sa
            if f == 0x304:
                return da
            if f == 0x305:
                return 255 - da
            if f == 0x306:
                return dst
            if f == 0x307:
                return 255 - dst
            if f == 0x308:
                return np.minimum(sa, 255 - da) if is_src else 255
            if f == 0x8001:
                return bcol
            if f == 0x8002:
                return 255 - bcol
            if f == 0x8003:
                return bc >> 24 & 255
            if f == 0x8004:
                return 255 - (bc >> 24 & 255)
            raise SimUnsupported(f"blend factor {f:#x}")
        s = src * factor(sf, True)
        d = dst * factor(df, False)
        v = s + d if e == "add" else (s - d if e == "sub" else d - s)
        return np.clip(np.floor_divide(2 * v + 255, 510), 0, 255)
