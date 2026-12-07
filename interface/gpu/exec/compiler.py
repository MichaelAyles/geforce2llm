"""The model program: compiles a calibrated gpu_model.GPUModel (llama2.c stories260K) into the Passes of one
token, with an explicit VRAM layout.

Arithmetic: the same as gpu_model.py, op for op: every constant (units, gains, reduction schedules, rescale
bytes, offsets, palettes, weights) is computed by gpu_model's own code/objects, and every GPU-side step is a
combiner programme whose rounding and saturation equal the gpusim stage() calls gpu_model makes (verified bit for
bit by verify.py against gpu_model's own forward pass).

VRAM
  WS     the live working set, one contiguous block of 640 x 480 bytes (pitch 640, = a 640x480 8-bit screen):
         KV cache, activations, scratch, logits, the token-id result. Every WS pass renders through one render
         target binding (the whole block: 160x480 A8R8G8B8, or 640x480 B8) and reads it through one texture
         binding, so surfaces are just rectangles and the state hardly changes.
  CONST  right after it: weights (E8, a row per texel row), per-row rescale bytes, smoothing vectors, the
         embedding, cos/sin tables, the softmax mask table, the token-index table, palettes.

Data layout conventions (bytes in memory order = vector elements in order, see passes.py):
  vector of n S8/U8 values   n consecutive bytes in one WS row (n/4 pixels)
  K cache                    rows = key groups of 4 (key t in byte t % 4 of row t // 4), columns = layer, kv
                             head, element: pixel (32 l + 8 g + j, t // 4)
  V cache                    rows = layer, kv head, element; columns = key groups: pixel (t // 4, 32 l + 8 g + r)
  matvec product image       pixel (j, i) = dot of weight row 4 i + c (byte c) with texel j of x
  per-head softmax rows      one WS row per head: the head's Tp values (scores, d, e, p)

Per token only Slots change: the embedding row, the cos/sin row, the K/V write position and colour mask, the
softmax mask row (T = pos + 1). The pass list itself depends only on Tp = pow2(T) (10 variants).
"""
import os
import sys
from dataclasses import dataclass

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "ref"))

import gpu_model as GM  # noqa: E402
from passes import (In, Portion, Programme, prod, sum2, ONE, NEG_ONE, HALF, T0, T1, C0, C1,  # noqa: E402
                    Target, Tex, Map, Quad, Pass, Upload, Slot, splat, bytes4, final_words, TEX_OFFSET_ALIGN)

WS_BASE = 0x00C00000          # 12 MB: above nv11.py's ring/test areas, below 16 MB
WS_PITCH = 640
WS_ROWS = 480
CONST_BASE = WS_BASE + WS_PITCH * WS_ROWS     # weights etc. right after the working set
O = 255

S0s = In("spare0", map="s")                    # spare0 read signed (it holds negative values)
RT_WS = Target(WS_BASE, WS_PITCH, WS_PITCH // 4, WS_ROWS)
RT_WS8 = Target(WS_BASE, WS_PITCH, WS_PITCH, WS_ROWS, "B8")
TEX_WS = Tex(WS_BASE, WS_PITCH, WS_PITCH // 4, WS_ROWS)


def pow2(n):
    return GM.pow2(n)


def log2i(n):
    return int(np.log2(n))


# ---------------------------------------------------------------------------------------------------------------
# layout

@dataclass
class Img:
    """A rectangle of the working set, in WS pixel coordinates (4 bytes a pixel, pitch 640)."""
    name: str
    x: int
    y: int
    w: int
    h: int
    base: int = WS_BASE
    pitch: int = WS_PITCH

    def off(self, px=0, row=0):
        return self.base + (self.y + row) * self.pitch + 4 * (self.x + px)

    def sub(self, name, dx, dy, w, h):
        return Img(name, self.x + dx, self.y + dy, w, h, self.base, self.pitch)


class Shelf:
    """Shelf allocator for the 640 x 480 working set; x aligned to 32 pixels (128 bytes) so every surface start is
    128-byte aligned (TEX_OFFSET must be: measured, texalign.py); the pitch 640 = 5 x 128 keeps every row of a
    surface aligned too."""

    def __init__(self, base=WS_BASE, pitch=WS_PITCH, max_rows=WS_ROWS, width=None):
        """width: the bytes of each row used (default: the pitch)"""
        self.y = 0
        self.rows = 0
        self.x = 0
        self.items = []
        self.base, self.pitch, self.max_rows = base, pitch, max_rows
        self.width = width or pitch

    def alloc(self, name, wpx, h):
        wal = (wpx + 31) // 32 * 32
        if self.x + wal > self.width // 4 or h > self.rows and self.x > 0:
            self.y += self.rows
            self.x, self.rows = 0, 0
        img = Img(name, self.x, self.y, wpx, h, self.base, self.pitch)
        self.x += wal
        self.rows = max(self.rows, h)
        assert self.y + self.rows <= self.max_rows, f"working set full at {name}"
        self.items.append(img)
        return img

    def newline(self):
        self.y += self.rows
        self.x, self.rows = 0, 0


class ConstMem:
    """Bump allocator for load-time data after the working set."""

    def __init__(self, base=CONST_BASE):
        self.base = self.cur = base
        self.uploads = []

    def put(self, name, data, align=TEX_OFFSET_ALIGN):
        self.cur = (self.cur + align - 1) // align * align
        off = self.cur
        data = bytes(data)
        self.uploads.append(Upload(off, data, name))
        self.cur += len(data)
        return off

    def table(self, name, rows_bytes, pitch=None):
        """2-D byte table [rows, n] -> (offset, pitch); the pitch is a multiple of 128 so that every row is a valid
        TEX_OFFSET (embedding / cos / sin / mask rows are selected per token by offset)"""
        a = np.asarray(rows_bytes, np.uint8)
        if a.ndim == 1:
            a = a[None, :]
        r, n = a.shape
        pitch = pitch or (n + TEX_OFFSET_ALIGN - 1) // TEX_OFFSET_ALIGN * TEX_OFFSET_ALIGN
        buf = np.zeros((r, pitch), np.uint8)
        buf[:, :n] = a
        return self.put(name, buf.tobytes()), pitch

    def palette(self, name, entries):
        e = np.asarray(entries, np.uint32)
        assert len(e) == 256
        return self.put(name, e.astype("<u4").tobytes(), align=1024)


def pal_splat(lut):
    v = np.asarray(lut, np.uint32) & 255
    return v * 0x01010101


# ---------------------------------------------------------------------------------------------------------------
# combiner programmes (each mirrors a gpusim/gpu_model computation)

def const_in(c, reg):
    """the register value c (-255..255) from a constant colour (or HALF for 128) -> (In, colour dword)"""
    c = int(c)
    if c == 128:
        return HALF, None
    if 0 <= c <= 255:
        return In(reg), splat(c)
    if -255 <= c < 0:
        return In(reg, map="sneg"), splat(-c)
    raise ValueError(f"constant {c} outside a register")


def scalar(v):
    a = np.unique(np.asarray(v))
    assert len(a) == 1, f"expected one value, got {a[:5]}"
    return a[0]


def prog_mul(A, B, g, out="S8", off=0, creg="c1", c0=0, c1=0):
    """gpu_model.pass_mul: stage 0 = A*B at scale s0 (one rounding); S8: stage 1 = (r + c) * s1 with
    c = round((128 - off) / s1) (gpu_model.rebias); U8: stage 1 = r * s1 if s1 != 1."""
    s0, s1 = GM.gain_stages(g)
    rgb0 = prod(A, B, scale=s0)
    al0 = prod(A.A(), B.A(), scale=s0)
    consts = {"c0": c0, "c1": c1}
    if out == "S8":
        c = scalar(np.round((128 - np.asarray(off, np.float64)) / s1).astype(np.int64))
        Cin, cw = const_in(c, creg)
        if cw is not None:
            consts[creg] = cw
        rgb1 = sum2(S0s, ONE, Cin, ONE, scale=s1)
        al1 = sum2(S0s.A(), ONE, Cin.A(), ONE, scale=s1)
        return Programme(rgb0, al0, rgb1, al1, consts["c0"], consts["c1"])
    if s1 != 1:
        return Programme(rgb0, al0, prod(S0s, ONE, scale=s1), prod(S0s.A(), ONE, scale=s1), c0, c1)
    return Programme(rgb0, al0, const0=c0, const1=c1)


def prog_copy():
    return Programme(prod(T0, ONE), prod(T0.A(), ONE))


def prog_const(c):
    return Programme(prod(C0, ONE), prod(C0.A(), ONE), const0=c)


def prog_pair(op, fmt):
    """gpu_model.pass_pair for sum/avg: tex0 = a, tex1 = b."""
    sc = 0.5 if op == "avg" else 1
    if fmt == "S8":
        hb0, hb1 = T0.m("hb"), T1.m("hb")
        return Programme(sum2(hb0, ONE, hb1, ONE, scale=sc), sum2(hb0.A(), ONE, hb1.A(), ONE, scale=sc),
                         sum2(S0s, ONE, HALF, ONE), sum2(S0s.A(), ONE, HALF.A(), ONE))
    return Programme(sum2(T0, ONE, T1, ONE, scale=sc), sum2(T0.A(), ONE, T1.A(), ONE, scale=sc))


FIN_REPL = final_words(g=In("spare0"))          # alpha = spare0.blue: replicate the rgb result into alpha


def prog_dot3_pair(op, fmt, chans):
    """one cross-channel reduction step: out = op(byte i, byte j) for chans = (i, j) of tex0, by DOT3 against a
    constant with 255 in those channels (one rounding, as gpusim.stage(a*O + b*O, scale))."""
    sc = 0.5 if op == "avg" else 1
    cb = [0, 0, 0, 0]
    for c in chans:
        cb[c] = 255
    cw = bytes4(*cb)
    A = T0.m("hb") if fmt == "S8" else T0
    rgb0 = prod(A, C0, scale=sc, dot=True)
    f0, f1 = FIN_REPL
    if fmt == "S8":
        return Programme(rgb0, Portion(), sum2(S0s, ONE, HALF, ONE), Portion(), cw, 0, f0, f1)
    return Programme(rgb0, Portion(), const0=cw, final0=f0, final1=f1)


def prog_ga_pair(op, fmt):
    """out.G = op(byte 1, byte 3): per channel tex.rgb + tex.alpha (only G is kept, by the colour mask)."""
    sc = 0.5 if op == "avg" else 1
    if fmt == "S8":
        A, B = T0.m("hb"), T0.A().m("hb")
        return Programme(sum2(A, ONE, B, ONE, scale=sc), Portion(), sum2(S0s, ONE, HALF, ONE), Portion())
    return Programme(sum2(T0, ONE, T0.A(), ONE, scale=sc), Portion())


def prog_select(c):
    """replicate byte c of tex0 into all four bytes (exact: u * 255 / 255)"""
    f0, f1 = FIN_REPL
    if c == 3:
        return Programme(prod(T0.A(), ONE), Portion(), final0=f0, final1=f1)
    cb = [0, 0, 0, 0]
    cb[c] = 255
    return Programme(prod(T0, C0, dot=True), Portion(), const0=bytes4(*cb), final0=f0, final1=f1)


def prog_dot4(g):
    """gpu_model.pass_dot4: stage 0 RGB = DOT3(E8 w, S8 x) at s0, alpha = w3*x3 + cd*1 at s0; stage 1 =
    rgb + alpha at s1 (both portions, so every byte of the pixel gets the result; colour masks pick one)."""
    s0, s1 = GM.gain_stages(g)
    assert s0 >= 1
    cd = int(round(128 / (s0 * s1)))
    w, x = T0.m("ex"), T1.m("hb")
    rgb0 = prod(w, x, scale=s0, dot=True)
    al0 = sum2(w.A(), x.A(), C0.A(), ONE, scale=s0)
    rgb1 = sum2(S0s, ONE, S0s.A(), ONE, scale=s1)
    al1 = sum2(S0s, ONE, S0s.A(), ONE, scale=s1)          # (alpha portion: spare0's blue = the DOT3 result)
    return Programme(rgb0, al0, rgb1, al1, splat(cd), 0)


# ---------------------------------------------------------------------------------------------------------------

@dataclass
class Vec:
    img: Img
    n: int
    unit: object = 1.0
    fmt: str = "S8"
    off: float = 0.0

    @property
    def x(self):
        return self.img.x

    @property
    def y(self):
        return self.img.y

    @property
    def addr(self):
        return self.img.off()


class Compiler:
    def __init__(self, gm, cfg, pitch=WS_PITCH):
        """pitch: the working set's row stride (default 640; e.g. 1664 to show it in a 1600 x 1200 mode, whose
        scanout pitch is 1664 there): the layout itself stays 640 bytes wide"""
        self.gm, self.cfg, self.hw = gm, cfg, gm.hw
        c = cfg
        assert c.head_size == 8 and c.kv_dim == 32 and c.dim % 4 == 0, "layout written for stories260K"
        assert pitch % 128 == 0 and pitch >= WS_PITCH
        self.pitch = pitch
        if pitch == WS_PITCH:
            self.RT, self.RT8, self.TEX = RT_WS, RT_WS8, TEX_WS
        else:
            self.RT = Target(WS_BASE, pitch, WS_PITCH // 4, WS_ROWS)
            self.RT8 = Target(WS_BASE, pitch, WS_PITCH, WS_ROWS, "B8")
            self.TEX = Tex(WS_BASE, pitch, WS_PITCH // 4, WS_ROWS)
        self.mem = ConstMem(WS_BASE + pitch * WS_ROWS)
        self.ws = Shelf(WS_BASE, pitch, WS_ROWS, WS_PITCH)
        self._layout()
        self._constants()
        self.programs = {}

    def ws_addr(self, x, y):
        return self.ws.base + y * self.ws.pitch + 4 * x

    # ---- layout ---------------------------------------------------------------------------------------------
    def _layout(self):
        c, ws = self.cfg, self.ws
        L, kvd, S = c.n_layers, c.kv_dim, c.seq_len
        # KV cache: K 128 rows x 160 px (layer l at px 32 l), V 160 rows x 128 px
        self.K = ws.alloc("K cache", L * kvd, S // 4)          # 160 px: a pixel per (layer, kv element)
        ws.newline()
        self.V = ws.alloc("V cache", S // 4, L * kvd)
        ws.newline()
        # zone A: product images and their reduction ping-pong (shared by every dot product, one at a time)
        self.ZA = ws.alloc("products", 160, 128)
        ws.newline()
        # softmax rows (8 heads x Tp bytes each)
        H = c.n_heads
        self.SC = ws.alloc("scores / p", 128, H)        # scores, later p (B8)
        self.COLS = ws.alloc("columns", 16, H)          # per-head 1-px columns: ex, m, lse, finishing
        self.COLS2 = ws.alloc("columns 2", 16, H)       # av (INDEX8-read columns start 64-byte aligned)
        ws.newline()
        self.D = ws.alloc("d", 128, H)
        ws.newline()
        self.E = ws.alloc("e0 / max / d2", 128, H)
        ws.newline()
        self.SB = ws.alloc("sum tree A", 64, H)
        self.SA = ws.alloc("sum tree B", 32, H)
        self.AA = ws.alloc("avg tree A", 64, H)
        ws.newline()
        self.AB = ws.alloc("avg tree B", 32, H)
        ws.newline()
        # vectors
        d, hd = c.dim, c.hidden_dim
        V = {}
        for name, n in [("xa", d), ("xb", d), ("xs", d), ("sq", pow2(d)), ("xn", d), ("qq", 2 * d), ("kk", 2 * kvd),
                        ("v", kvd), ("m1", d), ("m2", d), ("qr", d), ("kr", kvd), ("att", d), ("o", d),
                        ("h1", pow2(hd)), ("h3", pow2(hd)), ("sw", pow2(hd)), ("w2", d),
                        ("rq", 4 * 4), ("rr", 4), ("mask", S), ("logits", c.vocab_size), ("am", c.vocab_size),
                        ("eq", c.vocab_size), ("res1", 128), ("res", 4)]:
            V[name] = ws.alloc(name, max(1, (n + 3) // 4), 1)
        self.v = V
        self.ws_rows = ws.y + ws.rows

    # ---- constants ------------------------------------------------------------------------------------------
    def _constants(self):
        gm, c, mem = self.gm, self.cfg, self.mem
        self.pal_id = mem.palette("identity", pal_splat(np.arange(256)))
        # weights: E8, a row per texel row, columns padded to pow2 with 128 (any byte: x's padding is 0)
        self.W = {}
        for name, Wu in gm.Wu.items():
            rows, n = Wu.shape
            npad = max(pow2(n), 4)
            a = np.full((rows, npad), 128, np.uint8)
            a[:, :n] = Wu
            off, pitch = mem.table("W." + name, a)
            self.W[name] = Tex(off, pitch, npad // 4, rows)
        # embedding (S8), cos/sin (E8), softmax masks, token index table
        off, pitch = mem.table("emb", gm.emb_u)
        self.emb = (off, pitch)
        self.cos = mem.table("cos", gm.cos_u)
        self.sin = mem.table("sin", gm.sin_u)
        S = c.seq_len
        m = (np.arange(S)[None, :] < np.arange(S + 1)[:, None]).astype(np.uint8) * 255     # row T
        self.masktab = mem.table("mask", m)
        idx = np.arange(c.vocab_size)
        it = np.stack([idx & 255, idx >> 8, np.zeros_like(idx), np.full_like(idx, 255)], 1).astype(np.uint8)
        off, pitch = mem.table("index", it.reshape(1, -1))
        self.idxtab = Tex(off, pitch, c.vocab_size, 1)
        self.vecs = {}            # name -> Tex of a constant byte vector

    def const_vec(self, name, b):
        if name not in self.vecs:
            b = np.asarray(b, np.uint8)
            off, pitch = self.mem.table(name, b)
            self.vecs[name] = Tex(off, pitch, (len(b) + 3) // 4, 1)
        return self.vecs[name]

    def pal(self, key, lut):
        k = ("pal",) + tuple(key) if isinstance(key, tuple) else ("pal", key)
        if k not in self.vecs:
            self.vecs[k] = self.mem.palette(str(key), pal_splat(lut))
        return self.vecs[k]

    # ---- pass emission helpers ----------------------------------------------------------------------------------
    def emit(self, name, prog, quads, tex=(None, None), target=None, blend="off", mask=0xF, alpha_test=None):
        self.out.append(Pass(name, target or self.RT, prog, quads, tex, blend, mask, alpha_test))

    @staticmethod
    def idx8(addr, n, pal):
        assert addr % TEX_OFFSET_ALIGN == 0, hex(addr)
        n = pow2(n)
        return Tex(addr, max(n, 64), n, 1, "INDEX8", pal)

    def site(self, name, vec, fac=None, value=None):
        """a named intermediate: valid right after pass number len(self.out) - 1 (buffers are reused later)"""
        self.sites.append((name, vec, fac, value, len(self.out)))

    # ---- elementwise ------------------------------------------------------------------------------------------
    def px(self, n):
        return (n + 3) // 4

    def ew(self, name, prog, out: Img, n, t0=None, t1=None, tex=None, segments=None):
        """elementwise pass over n bytes (n/4 pixels): t0/t1 = (Img or Tex, s, t) sources at the same index."""
        quads = []
        segs = segments or [(0, n)]
        for a, b in segs:
            assert a % 4 == 0 and b % 4 == 0 or b == n, (name, a, b)
            pa, pb = a // 4, self.px(b)
            ms = []
            for src in (t0, t1):
                if src is None:
                    ms.append(None)
                    continue
                _, sx, sy, bcast = src
                ms.append(Map(s0=sx + 0.5, sx=0, t0=sy + 0.5, ty=0) if bcast
                          else Map(s0=sx + pa, t0=sy + 0.5, ty=0))
            quads.append(Quad(out.x + pa, out.y, out.x + pb, out.y + 1, ms[0], ms[1]))
        self.emit(name, prog, quads, tex or (self.TEX if t0 else None, self.TEX if t1 else None))

    @staticmethod
    def src(img, bcast=False):
        return ("ws", img.x, img.y, bcast)

    # ---- trees -------------------------------------------------------------------------------------------------
    def tree_px(self, name, lanes, w, h, ops, fmt, bufs):
        """pixel-level reduction levels (out(k) = in(k) op in(k + w/2), every byte separately) on lanes of
        w x h pixels; lanes = [(x, y)] of the source. Level i writes bufs[i % 2] (lanes side by side).
        Returns (lanes, w) after len(ops) levels."""
        for i, op in enumerate(ops):
            hw_ = w // 2
            dst = bufs[i % 2]
            new = []
            quads = []
            for k, (x, y) in enumerate(lanes):
                dx, dy = dst.x + k * hw_, dst.y
                assert k * hw_ + hw_ <= dst.w and h <= dst.h, (name, dst, w, h, len(lanes))
                quads.append(Quad(dx, dy, dx + hw_, dy + h, Map(s0=x, t0=y), Map(s0=x + hw_, t0=y)))
                new.append((dx, dy))
            self.emit(f"{name} reduce {op}", prog_pair(op, fmt), quads, (self.TEX, self.TEX))
            lanes, w = new, hw_
        return lanes, w

    def finish(self, name, col, rows, ops, fmt, q, r):
        """the last (<= 2) element levels of a reduction inside each pixel of a column (x, y) x rows:
        4 -> 2: byte0 op byte2 (into q.B), byte1 op byte3 (into q.G); 2 -> 1: B op G (into r, replicated).
        Returns the column holding the result (in byte 0; replicated when a level ran)."""
        x, y = col
        if len(ops) == 0:
            return col
        if len(ops) == 2:
            quad = [Quad(q[0], q[1], q[0] + 1, q[1] + rows, Map(s0=x, t0=y))]
            self.emit(f"{name} finish {ops[0]} B,R", prog_dot3_pair(ops[0], fmt, (0, 2)), quad, (self.TEX, None),
                      mask=0x1)
            self.emit(f"{name} finish {ops[0]} G,A", prog_ga_pair(ops[0], fmt), quad, (self.TEX, None), mask=0x2)
            x, y = q
        assert len(ops) >= 1
        quad = [Quad(r[0], r[1], r[0] + 1, r[1] + rows, Map(s0=x, t0=y))]
        self.emit(f"{name} finish {ops[-1]} B,G", prog_dot3_pair(ops[-1], fmt, (0, 1)), quad, (self.TEX, None))
        return r

    def finish_max(self, name, col, rows, valid, r):
        """max of the first `valid` bytes of each pixel of a column, replicated into r (exact, any order)."""
        x, y = col
        quad = [Quad(r[0], r[1], r[0] + 1, r[1] + rows, Map(s0=x, t0=y))]
        for c in range(valid):
            self.emit(f"{name} max byte {c}", prog_select(c), quad, (self.TEX, None), blend="off" if c == 0 else "max")
        return r

    def max_tree(self, name, src: Img, w, rows, work: Img, valid, r):
        """max over each row of src (w pixels, all bytes; `valid` bytes when w == 1): copy, in-place halving with
        MAX blending, then the in-pixel max."""
        self.emit(f"{name} copy", prog_copy(), [Quad(work.x, work.y, work.x + w, work.y + rows,
                                                     Map(s0=src.x, t0=src.y))], (self.TEX, None))
        while w > 1:
            h = w // 2
            self.emit(f"{name} max", prog_copy(), [Quad(work.x, work.y, work.x + h, work.y + rows,
                                                        Map(s0=work.x + h, t0=work.y))], (self.TEX, None), blend="max")
            w = h
        return self.finish_max(name, (work.x, work.y), rows, valid, r)

    # ---- dot products --------------------------------------------------------------------------------------------
    def matvec(self, name, x: Vec, out: Img, site_out=None):
        """gpu_model.matvec = dot(k4=4): 4 colour-masked dot4 product passes, the reduction, the rescale."""
        gm, hw = self.gm, self.hw
        Wq = gm.Wu[name]
        rows, n = Wq.shape
        npad = max(pow2(n), 4)
        W = npad // 4
        rows_px = (rows + 3) // 4
        out_unit = gm.unit(site_out or name)
        g, ops = gm.plan(name).get(W)
        g = max(g, 1)
        wt = self.W[name]
        P0 = self.ZA.sub("P0", 0, 0, W, rows_px)
        P1 = self.ZA.sub("P1", 64, 0, max(W // 2, 1), rows_px)
        prog = prog_dot4(g)
        for k in range(4):
            hk = (rows - k + 3) // 4                                  # pixel rows whose row 4i+k exists
            if hk <= 0:
                continue
            q = Quad(P0.x, P0.y, P0.x + W, P0.y + hk,
                     Map(s0=0, t0=k - 1.5, ty=4), Map(s0=x.x, t0=x.y + 0.5, ty=0))
            self.emit(f"{name} product dot4 byte {k}", prog, [q], (wt, self.TEX), mask=1 << k)
        lanes, w = self.tree_px(name, [(P0.x, P0.y)], W, rows_px, ops, "S8", (P1, P0))
        col = lanes[0]
        # rescale (gpu_model.dot, non-calibration branch)
        um = np.broadcast_to(np.asarray(gm.Wunit[name], np.float64), (rows,))
        unit_y = O * um * x.unit / g * 2 ** ops.count("avg")
        bias = GM.tree_bias(hw, ops, 0.0)
        cfl, Gn = GM.const_for(hw, unit_y, out_unit)
        cb = GM.byte_near(cfl)
        corr = bias * np.mean(cb.astype(np.float64) * Gn / O)
        off = np.round(0.0 / np.asarray(out_unit) + corr)
        cbt = self.const_vec(f"cb.{name}", cb)
        prog = prog_mul(T0.m("hb"), T1, Gn, "S8", off)
        q = Quad(out.x, out.y, out.x + rows_px, out.y + 1,
                 Map(s0=col[0] + 0.5, sx=0, t0=col[1], tx=1, ty=0), Map(s0=0, t0=0.5, ty=0))
        self.emit(f"{name} rescale", prog, [q], (self.TEX, cbt))
        return Vec(out, rows, out_unit, "S8")

    # ---- norms --------------------------------------------------------------------------------------------------
    def scale_vec(self, name, x: Vec, vec, out_unit, out: Img):
        hw = self.hw
        for g in GM.GAINS[1:]:
            c = vec * hw.one * x.unit / (g * out_unit)
            if np.max(c) <= 255.0:
                break
        t = self.const_vec(f"smooth.{name}", GM.byte_near(c))
        q = Quad(out.x, out.y, out.x + self.px(x.n), out.y + 1, Map(s0=x.x, t0=x.y + 0.5, ty=0),
                 Map(s0=0, t0=0.5, ty=0))
        self.emit(f"{name} x*s", prog_mul(T0.m("hb"), T1, g, "S8"), [q], (self.TEX, t))
        return Vec(out, x.n, out_unit)

    def rmsnorm(self, name, x: Vec, xs: Vec, out_unit, out: Img):
        gm, hw = self.gm, self.hw
        n = x.n
        npad = pow2(n)
        g, ops = gm.plan(name + ".sumsq").get(npad)
        sq = self.v["sq"]
        q = Quad(sq.x, sq.y, sq.x + self.px(n), sq.y + 1, Map(s0=x.x, t0=x.y + 0.5, ty=0))
        self.emit(f"{name} square", prog_mul(T0.m("hb"), T0.m("hb"), g, "U8"), [q], (self.TEX, None))
        pl = log2i(npad // 4) if npad >= 4 else 0
        ra = self.v["rq"]
        bufA = Img("rA", ra.x, ra.y, 8, 1, WS_BASE, self.pitch)
        bufB = Img("rB", ra.x + 8, ra.y, 4, 1, WS_BASE, self.pitch)
        lanes, w = self.tree_px(name, [(sq.x, sq.y)], npad // 4, 1, ops[:pl], "U8", (bufA, bufB))
        rr = self.v["rr"]
        s = self.finish(name, lanes[0], 1, ops[pl:], "U8", (rr.x + 1, rr.y), (rr.x, rr.y))
        lut, Gn = gm.luts[name + ".lut"]
        pal = self.pal(name, lut)
        sbyte = self.idx8(self.ws_addr(*s), 1, pal)
        q = Quad(out.x, out.y, out.x + self.px(n), out.y + 1, Map(s0=xs.x, t0=xs.y + 0.5, ty=0),
                 Map(s0=0.5, sx=0, t0=0.5, ty=0))
        self.emit(f"{name} normalise (rsqrt palette)", prog_mul(T0.m("hb"), T1, Gn, "S8"), [q], (self.TEX, sbyte))
        return Vec(out, n, out_unit)

    def norm_block(self, name, x, s_key, x_site, out_site):
        gm = self.gm
        xs = self.scale_vec(name + ".smooth", x, gm.fac[s_key], gm.unit(x_site), self.v["xs"])
        return self.rmsnorm(name, x, xs, gm.unit(out_site), self.v["xn"])

    # ---- elementwise ops -----------------------------------------------------------------------------------------
    def mul_tex(self, name, a: Vec, btex, b_unit, target_unit, out: Img):
        """gpu_model.mul(a, b E8 table row) -> S8"""
        hw = self.hw
        base = hw.one * np.asarray(a.unit) * np.asarray(b_unit)
        ratio = float(np.min(base / np.asarray(target_unit)))
        g = GM.GAINS[1]
        for gg in GM.GAINS[1:]:
            if ratio / gg >= 0.999:
                g = gg
        q = Quad(out.x, out.y, out.x + self.px(a.n), out.y + 1, Map(s0=a.x, t0=a.y + 0.5, ty=0),
                 Map(s0=0, t0=0.5, ty=0))
        self.emit(f"{name} mul", prog_mul(T0.m("hb"), T1.m("ex"), g, "S8"), [q], (self.TEX, btex))
        return Vec(out, a.n, base / g)

    def add(self, name, a: Vec, b: Vec, target_unit, out: Img):
        """gpu_model.add: (ya*ca + yb*cb) * Gn / 255 -> S8, ca/cb constant colours (one pass per distinct pair)"""
        hw = self.hw
        for Gn in GM.GAINS[1:]:
            ca = hw.one * np.asarray(a.unit) / (Gn * np.asarray(target_unit))
            cb = hw.one * np.asarray(b.unit) / (Gn * np.asarray(target_unit))
            if max(np.max(ca), np.max(cb)) <= 255.0:
                break
        ca, cb = GM.byte_near(ca), GM.byte_near(cb)
        n = a.n
        ca = np.broadcast_to(ca, (n,)) if ca.size == 1 else ca
        cb = np.broadcast_to(cb, (n,)) if cb.size == 1 else cb
        s0, s1 = GM.gain_stages(Gn)
        assert s1 == 1, "add with a gain above 4 needs a third constant for the re-bias (not needed so far)"
        groups = {}
        start = 0
        for i in range(1, n + 1):
            if i == n or (ca[i], cb[i]) != (ca[start], cb[start]):
                groups.setdefault((int(ca[start]), int(cb[start])), []).append((start, i))
                start = i
        for (pa, pb), segs in groups.items():
            prog = Programme(sum2(T0.m("hb"), C0, T1.m("hb"), C1, scale=s0),
                             sum2(T0.m("hb").A(), C0.A(), T1.m("hb").A(), C1.A(), scale=s0),
                             sum2(S0s, ONE, HALF, ONE), sum2(S0s.A(), ONE, HALF.A(), ONE), splat(pa), splat(pb))
            self.ew(f"{name} add", prog, out, n, self.src(a.img), self.src(b.img), segments=segs)
        return Vec(out, n, target_unit)

    # ---- the token --------------------------------------------------------------------------------------------
    def compile(self, Tp):
        """-> (passes, sites) for any token with pow2(pos + 1) == Tp"""
        if Tp in self.programs:
            return self.programs[Tp]
        self.out, self.sites = [], []
        gm, c, hw = self.gm, self.cfg, self.hw
        f = gm.fac
        hs, L, n, kvd, H = c.head_size, c.n_layers, c.dim, c.kv_dim, c.n_heads
        V = self.v
        # embedding row -> xa
        eo, ep = self.emb
        emb = Tex(Slot("emb row", lambda e, eo=eo, ep=ep: eo + e["token"] * ep), ep, n // 4, 1)
        xa = V["xa"]
        self.emit("embedding", prog_copy(), [Quad(xa.x, xa.y, xa.x + n // 4, xa.y + 1, Map(t0=0.5, ty=0))],
                  (emb, None))
        x = Vec(xa, n, gm.unit("emb"))
        self.site("emb", x)
        # softmax mask row T -> mask (Tp bytes; 255 for keys < T)
        mo, mp = self.masktab
        mtex = Tex(Slot("mask row", lambda e, mo=mo, mp=mp: mo + (e["pos"] + 1) * mp), mp, mp // 4, 1)
        mk = V["mask"]
        self.emit("softmax mask", prog_copy(), [Quad(mk.x, mk.y, mk.x + self.px(Tp), mk.y + 1, Map(t0=0.5, ty=0))],
                  (mtex, None))
        xbuf = [V["xa"], V["xb"]]
        xi = 0
        for l in range(L):
            P = f"L{l}."
            h = self.norm_block(P + "attn_norm", x, P + "attn_s", P + "attn_x", P + "attn_norm_n")
            self.site(P + "attn_norm", h, f[P + "attn_norm"])
            qq = self.matvec(P + "q", h, V["qq"], P + "q_both")
            kk = self.matvec(P + "k", h, V["kk"], P + "k_both")
            v = self.matvec(P + "v", h, V["v"])
            q = Vec(qq.img, n, qq.unit[:n])
            qs = Vec(qq.img.sub("qs", n // 4, 0, n // 4, 1), n, qq.unit[n:])
            k = Vec(kk.img, kvd, kk.unit[:kvd])
            ks = Vec(kk.img.sub("ks", kvd // 4, 0, kvd // 4, 1), kvd, kk.unit[kvd:])
            self.site(P + "q", q, f[P + "q"])
            self.site(P + "k", k, f[P + "k"])
            self.site(P + "v", v, f[P + "v"])
            q = self.rope(P + "q", q, qs, gm.unit(P + "q_rope_s"), V["qr"])
            k = self.rope(P + "k", k, ks, gm.unit(P + "k_rope"), V["kr"])
            self.site(P + "q_rope", q, f[P + "q"])
            self.site(P + "k_rope", k, f[P + "k"])
            self.cache_write(l, k, v)
            att = self.attention(l, q, Tp)
            self.site(P + "att_out", att, f[P + "att_out"])
            o = self.matvec(P + "wo", att, V["o"])
            self.site(P + "wo", o)
            xi ^= 1
            x = self.add(P + "resid1", x, o, gm.unit(P + "x_mid"), xbuf[xi])
            self.site(P + "x_mid", x)
            h = self.norm_block(P + "ffn_norm", x, P + "ffn_s", P + "ffn_x", P + "ffn_norm_n")
            self.site(P + "ffn_norm", h, f[P + "ffn_norm"])
            h1 = self.matvec(P + "h1", h, V["h1"])
            h3 = self.matvec(P + "h3", h, V["h3"])
            self.site(P + "h1", h1)
            self.site(P + "h3", h3, f[P + "h3"])
            sw = self.swiglu(P + "swiglu", h1, h3, gm.unit(P + "swiglu"), V["sw"])
            self.site(P + "swiglu", sw, f[P + "swiglu"])
            d = self.matvec(P + "w2", sw, V["w2"])
            self.site(P + "w2", d)
            xi ^= 1
            x = self.add(P + "resid2", x, d, gm.unit(P + "x_out"), xbuf[xi])
            self.site(P + "x_out", x)
        h = self.norm_block("final_norm", x, "final_s", "final_x", "final_norm_n")
        self.site("final_norm", h, f["final_norm"])
        lg = self.matvec("cls", h, V["logits"], "logits")
        self.site("logits", lg)
        self.argmax(lg)
        self.programs[Tp] = (self.out, self.sites)
        return self.programs[Tp]

    def rope(self, name, a: Vec, a_sw: Vec, out_unit, out: Img):
        gm, nn = self.gm, a.n
        co, cp = self.cos
        so, sp = self.sin
        ct = Tex(Slot("cos row", lambda e, co=co, cp=cp: co + e["pos"] * cp), cp, nn // 4, 1)
        st = Tex(Slot("sin row", lambda e, so=so, sp=sp: so + e["pos"] * sp), sp, nn // 4, 1)
        m1 = self.mul_tex(name + ".rope", a, ct, gm.trig_unit, out_unit, self.v["m1"])
        m2 = self.mul_tex(name + ".rope", a_sw, st, gm.trig_unit, out_unit, self.v["m2"])
        return self.add(name + ".rope", m1, m2, out_unit, out)

    def cache_write(self, l, k: Vec, v: Vec):
        kvd = self.cfg.kv_dim
        K, V = self.K, self.V
        kin = self.idx8(k.addr, kvd, self.pal_id)
        vin = self.idx8(v.addr, kvd, self.pal_id)
        ky = Slot("K row", lambda e, y=K.y: y + e["pos"] // 4)
        ky1 = Slot("K row+1", lambda e, y=K.y: y + e["pos"] // 4 + 1)
        cm = Slot("cache byte mask", lambda e: 1 << (e["pos"] % 4))
        self.emit(f"L{l} K cache write", prog_copy(), [Quad(K.x + l * kvd, ky, K.x + l * kvd + kvd, ky1,
                                                            Map(t0=0.5, ty=0))],
                  (kin, None), mask=cm)
        vx = Slot("V col", lambda e, x=V.x: x + e["pos"] // 4)
        vx1 = Slot("V col+1", lambda e, x=V.x: x + e["pos"] // 4 + 1)
        self.emit(f"L{l} V cache write", prog_copy(), [Quad(vx, V.y + l * kvd, vx1, V.y + l * kvd + kvd,
                                                            Map(s0=0, sx=0, sy=1, t0=0.5, ty=0))],
                  (vin, None), mask=cm)

    def attention(self, l, q: Vec, Tp):
        gm, hw, c = self.gm, self.hw, self.cfg
        hs, H, kvm = c.head_size, c.n_heads, c.kv_mul
        T_lo = Tp // 2 + 1 if Tp > 1 else 1          # every T with pow2(T) == Tp
        Tpx = self.px(Tp)
        Lv = log2i(Tp)
        ku, vu = gm.unit(f"L{l}.k_rope"), gm.unit(f"L{l}.v")
        win = gm.o["win"]
        P = f"L{l}."
        ZA, SC, D, E, COLS, mk = self.ZA, self.SC, self.D, self.E, self.COLS, self.v["mask"]
        # ---- scores: one product pass (a quad per head), reduction over the 8 elements, rescale per head
        g_s, ops_s = gm.plan(P + "scores").get(hs)
        qin = self.idx8(q.addr, q.n, self.pal_id)
        A = ZA.sub("SA", 0, 0, H * hs, Tpx)
        B = ZA.sub("SB", 64, 0, H * hs // 2, Tpx)
        quads = []
        for h in range(H):
            g = h // kvm
            quads.append(Quad(A.x + hs * h, A.y, A.x + hs * h + hs, A.y + Tpx,
                              Map(s0=self.K.x + l * c.kv_dim + hs * g, t0=self.K.y),
                              Map(s0=hs * h, t0=0.5, ty=0)))
        self.emit(P + "scores product", prog_mul(T0.m("hb"), T1.m("hb"), g_s, "S8"), quads, (self.TEX, qin))
        lanes, w = self.tree_px(P + "scores", [(A.x + hs * h, A.y) for h in range(H)], hs, Tpx, ops_s, "S8",
                                (B, A.sub("SA2", 96, 0, 32, Tpx)))
        # scores rows start as the mask (MIN blending keeps 0 on keys >= T, as gpu_model's padding)
        self.emit(P + "scores pre-mask", prog_copy(), [Quad(SC.x, SC.y, SC.x + Tpx, SC.y + H,
                                                            Map(s0=mk.x, t0=mk.y + 0.5, ty=0))], (self.TEX, None))
        su_h, nav = [], ops_s.count("avg")
        for h in range(H):
            hi, lo = gm.cal["win"][(l, h)]
            lo = lo - win
            su = (hi - lo) / 255.0 * gm.o["margin"]
            off = (hi + lo) / 2.0
            su_h.append(su)
            g = h // kvm
            consts = set()
            for T in range(T_lo, Tp + 1):        # gpu_model computes these over T rows: check they don't vary
                um = np.broadcast_to(np.asarray(ku[g * hs], np.float64), (T,))
                unit_y = O * um * q.unit[h * hs] / g_s * 2 ** nav
                bias = GM.tree_bias(hw, ops_s, 0.0)
                cfl, Gn = GM.const_for(hw, unit_y, su)
                cb = GM.byte_near(cfl)
                corr = bias * np.mean(cb.astype(np.float64) * Gn / O)
                offr = np.round(off / np.asarray(su) + corr)
                consts.add((int(scalar(cb)), Gn, float(offr)))
            assert len(consts) == 1, (l, h, consts)
            cbv, Gn, offr = consts.pop()
            prog = prog_mul(T0.m("hb"), C0, Gn, "S8", offr, c0=splat(cbv))
            x0, y0 = lanes[h]
            self.emit(P + f"scores rescale h{h}", prog,
                      [Quad(SC.x, SC.y + h, SC.x + Tpx, SC.y + h + 1, Map(s0=x0 + 0.5, sx=0, t0=y0, tx=1, ty=0))],
                      (self.TEX, None), blend="min")
        # ---- softmax (all heads per pass, except where the palette is per head)
        valid = min(Tp, 4)
        mcol = (COLS.x + 1, COLS.y)
        self.max_tree(P + "softmax", SC, Tpx, H, E, valid, mcol)
        self.emit(P + "softmax d = m - s", Programme(sum2(T0.m("hb"), ONE, T1.m("hbneg"), ONE),
                                                     sum2(T0.m("hb").A(), ONE, T1.m("hbneg").A(), ONE)),
                  [Quad(D.x, D.y, D.x + Tpx, D.y + H, Map(s0=mcol[0] + 0.5, sx=0, t0=mcol[1]),
                        Map(s0=SC.x, t0=SC.y))], (self.TEX, self.TEX))
        mk8 = self.idx8(mk.off(), Tp, self.pal_id)
        for h in range(H):
            pe = self.pal(("exp", l, h), gm._lut_exp(su_h[h]))
            self.emit(P + f"softmax exp h{h}", Programme(prod(T0, T1), prod(T0.A(), T1.A())),
                      [Quad(4 * E.x, E.y + h, 4 * E.x + Tp, E.y + h + 1, Map(t0=0.5, ty=0), Map(t0=0.5, ty=0))],
                      (self.idx8(D.off(0, h), Tp, pe), mk8), target=self.RT8)
        pl = max(Lv - 2, 0)
        cols = {}
        for kind, op, bufs, rc in (("sum", "sum", (self.SB, self.SA), (COLS.x, COLS.y)),
                                   ("avg", "avg", (self.AA, self.AB), (self.COLS2.x, self.COLS2.y))):
            lanes, w = self.tree_px(P + f"softmax {kind}", [(E.x, E.y)], Tpx, H, [op] * pl, "U8", bufs)
            cols[kind] = self.finish(P + f"softmax {kind}", lanes[0], H, [op] * (Lv - pl), "U8",
                                     (COLS.x + 5, COLS.y), rc)
        lse = (COLS.x + 3, COLS.y)
        for h in range(H):
            p0 = self.pal(("lse", l, h, 0), gm._lut_lse(su_h[h], 0))
            pN = self.pal(("lse", l, h, Lv), gm._lut_lse(su_h[h], Lv))
            ex = cols["sum"]
            av = cols["avg"]
            q1 = [Quad(lse[0], lse[1] + h, lse[0] + 1, lse[1] + h + 1, Map(t0=0.5, ty=0))]
            self.emit(P + f"softmax lse h{h}", prog_copy(), q1,
                      (self.idx8(self.ws_addr(ex[0], ex[1] + h), 1, p0), None))
            self.emit(P + f"softmax lse h{h} (avg)", prog_copy(), q1,
                      (self.idx8(self.ws_addr(av[0], av[1] + h), 1, pN), None), blend="max")
        self.emit(P + "softmax d + lse", prog_pair("sum", "U8"),
                  [Quad(E.x, E.y, E.x + Tpx, E.y + H, Map(s0=D.x, t0=D.y), Map(s0=lse[0] + 0.5, sx=0, t0=lse[1]))],
                  (self.TEX, self.TEX))
        for h in range(H):
            pe = self.pal(("exp", l, h), gm._lut_exp(su_h[h]))
            self.emit(P + f"softmax p h{h}", Programme(prod(T0, T1), prod(T0.A(), T1.A())),
                      [Quad(4 * SC.x, SC.y + h, 4 * SC.x + Tp, SC.y + h + 1, Map(t0=0.5, ty=0), Map(t0=0.5, ty=0))],
                      (self.idx8(E.off(0, h), Tp, pe), mk8), target=self.RT8)
        self.site(P + "att_p", None, None, ("att_p", SC, H))
        # ---- p . V: product (a quad per head), reduction over keys, rescale (one pass: constants are shared)
        g_v, ops_v = gm.plan(P + "pv").get(Tp)
        PV = ZA.sub("PV", 0, 0, Tpx, H * hs)
        PB = ZA.sub("PVB", 0, H * hs, max(Tpx // 2, 1), H * hs)
        quads = []
        for h in range(H):
            g = h // kvm
            quads.append(Quad(PV.x, PV.y + hs * h, PV.x + Tpx, PV.y + hs * h + hs,
                              Map(s0=self.V.x, t0=self.V.y + l * c.kv_dim + hs * g),
                              Map(s0=SC.x, t0=SC.y + h + 0.5, ty=0)))
        self.emit(P + "pv product", prog_mul(T0.m("hb"), T1, g_v, "S8"), quads, (self.TEX, self.TEX))
        lanes, w = self.tree_px(P + "pv", [(PV.x, PV.y)], Tpx, H * hs, ops_v[:pl], "S8", (PB, PV))
        col = self.finish(P + "pv", lanes[0], H * hs, ops_v[pl:], "S8", (150, PV.y), (151, PV.y))
        rows = hs
        um = np.broadcast_to(np.asarray(vu, np.float64), (rows,))
        unit_y = O * um * (1.0 / 255.0) / g_v * 2 ** ops_v.count("avg")
        bias = GM.tree_bias(hw, ops_v, 0.0)
        out_unit = gm.unit(P + "att_out")
        cfl, Gn = GM.const_for(hw, unit_y, out_unit)
        cb = GM.byte_near(cfl)
        corr = bias * np.mean(cb.astype(np.float64) * Gn / O)
        offr = np.round(0.0 / np.asarray(out_unit) + corr)
        att = self.v["att"]
        prog = prog_mul(T0.m("hb"), C0, Gn, "S8", offr, c0=splat(scalar(cb)))
        self.emit(P + "pv rescale", prog, [Quad(4 * att.x, att.y, 4 * att.x + H * hs, att.y + 1,
                                                Map(s0=col[0] + 0.5, sx=0, t0=col[1], tx=1, ty=0))],
                  (self.TEX, None), target=self.RT8)
        return Vec(att, H * hs, out_unit)

    def swiglu(self, name, h1: Vec, h3: Vec, out_unit, out: Img):
        gm = self.gm
        lut, g = gm.luts[(name, "silu")]
        pal = self.pal((name, "silu"), lut)
        self.emit(f"{name} silu(palette)*h3", prog_mul(T0.m("ex"), T1.m("hb"), g, "S8"),
                  [Quad(4 * out.x, out.y, 4 * out.x + h1.n, out.y + 1, Map(t0=0.5, ty=0), Map(t0=0.5, ty=0))],
                  (self.idx8(h1.addr, h1.n, pal), self.idx8(h3.addr, h3.n, self.pal_id)), target=self.RT8)
        return Vec(out, h1.n, out_unit)

    def argmax(self, lg: Vec):
        """gpu_model: the first index whose logit byte equals the maximum -> res (B = id & 255, G = id >> 8)."""
        V = self.v
        nv = lg.n
        top = (V["rr"].x, V["rr"].y)
        am = V["am"]
        self.max_tree("argmax", lg.img, self.px(nv), 1, am, min(nv, 4), top)
        eq = V["eq"]
        # eq = 255 + logit - max (255 exactly where equal)
        self.emit("argmax equal", Programme(sum2(T0, ONE, T1, NEG_ONE), sum2(T0.A(), ONE, T1.A(), NEG_ONE),
                                            sum2(S0s, ONE, ONE, ONE), sum2(S0s.A(), ONE, ONE, ONE)),
                  [Quad(eq.x, eq.y, eq.x + self.px(nv), eq.y + 1, Map(s0=lg.x, t0=lg.y + 0.5, ty=0),
                        Map(s0=top[0] + 0.5, sx=0, t0=top[1] + 0.5, ty=0))], (self.TEX, self.TEX))
        # two painter levels: later quads overwrite earlier ones, drawn from the highest index down, alpha test
        # EQUAL 255 keeps only equal entries: each group keeps its lowest matching index
        r1, res = V["res1"], V["res"]
        fan = 16
        ng = (nv + fan - 1) // fan
        assert ng <= 32
        self.emit("argmax clear", prog_const(0), [Quad(r1.x, r1.y, r1.x + ng, r1.y + 1),
                                                  Quad(res.x, res.y, res.x + 1, res.y + 1)])
        eq8 = self.idx8(eq.off(), nv, self.pal_id)
        quads = []
        for r in reversed(range(fan)):
            m = Map(s0=r - 7.5, sx=fan, t0=0.5, ty=0)
            quads.append(Quad(r1.x, r1.y, r1.x + ng, r1.y + 1, m, m))
        self.emit("argmax groups", Programme(prod(T1, ONE), prod(T0.A(), ONE)), quads, (eq8, self.idxtab),
                  alpha_test=(0x202, 255))
        quads = [Quad(res.x, res.y, res.x + 1, res.y + 1, Map(s0=r1.x + g_ + 0.5, t0=r1.y + 0.5, sx=0, ty=0))
                 for g_ in reversed(range(ng))]
        self.emit("argmax result", prog_copy(), quads, (self.TEX, None), alpha_test=(0x202, 255))
        self.result_addr = res.off()

    # ---- load time ------------------------------------------------------------------------------------------
    def load_uploads(self):
        """everything the host writes once: constants, palettes, weights, and the working set's initial state
        (KV cache and padding = 128, i.e. S8 zero)."""
        for Tp in [1 << i for i in range(log2i(self.cfg.seq_len) + 1)]:
            self.compile(Tp)                      # creates every palette and constant vector
        ws = np.zeros((WS_ROWS, self.pitch), np.uint8)
        for img in (self.K, self.V):
            ws[img.y:img.y + img.h, 4 * img.x:4 * (img.x + img.w)] = 128
        sw = self.v["sw"]
        ws[sw.y, 4 * sw.x:4 * (sw.x + sw.w)] = 128
        return [Upload(WS_BASE, ws.tobytes(), "working set")] + self.mem.uploads

    def reset_uploads(self):
        """a new sequence: clear the KV cache (only the cache carries state between tokens)."""
        out = []
        for img in (self.K, self.V):
            for r in range(img.h):
                out.append(Upload(img.off(0, r), bytes([128]) * (4 * img.w), "cache"))
        return out
