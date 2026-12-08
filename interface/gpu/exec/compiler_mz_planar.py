"""Planar matvecs for Minueza: compiler_mz.MzCompiler with every matrix-vector product's product image and
reduction tree held as four 8-bit planes (one per output row residue k = r mod 4) instead of one A8R8G8B8 image
written by four colour-masked passes.

Why: the card is memory-bound (copy chain: 148 Mpixel/s = 1.18 GB/s at 8 B a pixel, about an MX200's 64-bit SDR
peak). A dot4 product pixel today moves 4 B of weights + a 4 B colour-masked write (+ 4 B read back if the ROP
read-modify-writes partial masks); into a B8 plane it is 4 B + 1 B. Products are ~60% of a Minueza token.

Arithmetic is unchanged, op for op (so the token ids and every vector are bit-identical to MzCompiler):
  * product pass k: the same dot4 programme, into B8 plane k (B8 stores blue; dot4 puts the result in every
    channel)
  * reduction tree: the same per-element pairing (column c with c + ceil(w/2), the odd tail with the S8 zero
    texel), on I8_RECT reads of the planes (measured: an I8_RECT texel arrives in blue), the 4 planes as 4 quads
    of one pass per level
  * rescale per plane into a B8 row (blue arithmetic only), then 4 colour-masked "select blue" passes (DOT3 with
    (255, 0, 0) and alpha = spare0.blue: exact) interleave the planes into the S8 output vector. If the card
    replicates I8 into G, R, A as well (unmeasured), i8_direct=True rescales straight into the vector instead.

Only blue of an I8 texel is used (SimCard models G = R = A = 0 for I8 unless told otherwise), so nothing here
depends on the unmeasured channels unless i8_direct is set.

  comp = PlanarMzCompiler(gm, cfg)       # drop-in for MzCompiler (pieces, token_uploads, ...)
"""
import numpy as np

import compiler as C
import compiler_mz as CM
from compiler import Vec, prog_mul, prog_dot4, prog_pair, prog_select, O
from passes import T0, T1, Tex, Map, Quad

GM = C.GM


class PlanarMzCompiler(CM.MzCompiler):
    def __init__(self, gm, cfg, *args, i8_direct=False, **kw):
        super().__init__(gm, cfg, *args, **kw)
        self.i8_direct = i8_direct
        pitch = getattr(self, "pitch", CM.PITCH)            # (the 1600 layout on main: pitch, width, za_rows)
        self.width8 = getattr(self, "width", pitch)
        self.za_rows8 = getattr(self, "za_rows", CM.ZA_ROWS)
        self.TEX8 = Tex(CM.WS_BASE, pitch, self.width8, self.ws_rows, "I8_RECT")
        self.ZB = (4 * self.ZA.x, self.ZA.y)          # the product zone in byte coordinates
        self.vec8 = {}

    def const_vec8(self, name, b):
        """a constant byte vector as a 1-row I8_RECT texture (element i = texel i, in blue)"""
        if name not in self.vec8:
            b = np.asarray(b, np.uint8)
            off, pitch = self.mem.table(name, b)
            self.vec8[name] = Tex(off, pitch, max(len(b), 2), 1, "I8_RECT")
        return self.vec8[name]

    def _pack(self, W, h):
        """byte rectangles in ZA, shelves of height h across the 640-byte rows: 4 product planes (W x h), 4 tree
        buffers (ceil(W/2) x h), 4 rescale columns (1 x h)"""
        x0, y0 = self.ZB
        x, y = 0, 0
        out = []
        for w in [W] * 4 + [(W + 1) // 2] * 4 + [1] * 4:
            if x + w > self.width8:
                x, y = 0, y + h
            out.append((x0 + x, y0 + y))
            x += w
        assert y + h <= self.za_rows8, f"planes do not fit in the product zone: {W} x {h}"
        return out[:4], out[4:8], out[8:]

    def tree8(self, name, lanes, w, hs, ops, bufs):
        """gpu_model's odd tree on byte lanes (one per plane, heights hs): level i writes bufs[i % 2][k]"""
        zx, zy = 4 * (self.z8[0] - 0.5) + 0.5, self.z8[1]
        for i, op in enumerate(ops):
            hh = (w + 1) // 2
            full = w - hh
            quads, new = [], []
            for k, ((x, y), h) in enumerate(zip(lanes, hs)):
                if h <= 0:
                    new.append(None)
                    continue
                dx, dy = bufs[i % 2][k]
                if full:
                    quads.append(Quad(dx, dy, dx + full, dy + h, Map(s0=x, t0=y), Map(s0=x + hh, t0=y)))
                if hh > full:
                    quads.append(Quad(dx + full, dy, dx + hh, dy + h, Map(s0=x + full, t0=y),
                                      Map(s0=zx, sx=0, t0=zy, ty=0)))
                new.append((dx, dy))
            self.emit(f"{name} reduce {op} (planes)", prog_pair(op, "S8"), quads, (self.TEX8, self.TEX8),
                      target=self.RT8)
            lanes, w = new, hh
        assert w == 1, (name, w)
        return lanes

    def matvec(self, name, x: Vec, out, site_out=None):
        gm, hw = self.gm, self.hw
        rows, n = gm.Wu[name].shape
        npad = -(-n // 4) * 4
        W = npad // 4
        out_unit = gm.unit(site_out or name)
        g, ops = gm.plan(name).get(W)
        g = max(g, 1)
        prog = prog_dot4(g)
        um = np.broadcast_to(np.asarray(gm.Wunit[name], np.float64), (rows,))
        unit_y = O * um * x.unit / g * 2 ** ops.count("avg")
        bias = gm.tbias.get((name, W), GM.tree_bias(hw, ops, 0.0))
        cfl, Gn = GM.const_for(hw, unit_y, out_unit)
        cb = GM.byte_near(cfl)
        corr = bias * np.mean(cb.astype(np.float64) * Gn / O)
        off = np.round(0.0 / np.asarray(out_unit) + corr)
        rprog = prog_mul(T0.m("hb"), T1, Gn, "S8", off)
        sel = prog_select(0)
        for t, (r0, r1, wt) in enumerate(self.W[name]):
            trows = r1 - r0
            rows_px = (trows + 3) // 4
            A, Bf, R = self._pack(W, rows_px)
            hs = [(trows - k + 3) // 4 for k in range(4)]
            for k in range(4):
                if hs[k] <= 0:
                    continue
                ax, ay = A[k]
                quads = []
                for a, b in self.wrap_runs(x.img, 0, W):
                    tx, ty = self.texel(x.img, a)
                    quads.append(Quad(ax + a, ay, ax + b, ay + hs[k],
                                      Map(s0=a, t0=k - 1.5, ty=4), Map(s0=tx, t0=ty + 0.5, ty=0)))
                self.emit(f"{name}.{t} product dot4 plane {k}", prog, quads, (wt, self.TEX), target=self.RT8)
            cols = self.tree8(f"{name}.{t}", A, W, hs, ops, (Bf, A))
            pb = r0 // 4
            for k in range(4):
                if hs[k] <= 0:
                    continue
                cx, cy = cols[k]
                cbt = self.const_vec8(f"cb8.{name}.{t}.{k}", cb[r0:r1][k::4])
                if self.i8_direct:
                    quads = []
                    for a, b in self.wrap_runs(out, pb, pb + hs[k]):
                        X, Y = self.texel(out, a)
                        quads.append(Quad(X, Y, X + b - a, Y + 1,
                                          Map(s0=cx + 0.5, sx=0, t0=cy + a - pb, tx=1, ty=0),
                                          Map(s0=a - pb, t0=0.5, ty=0)))
                    self.emit(f"{name}.{t} rescale plane {k}", rprog, quads, (self.TEX8, cbt), mask=1 << k)
                    continue
                rx, ry = R[k]                     # a B8 column: element i at row ry + i
                self.emit(f"{name}.{t} rescale plane {k}", rprog,
                          [Quad(rx, ry, rx + 1, ry + hs[k], Map(s0=cx + 0.5, sx=0, t0=cy),
                                Map(s0=0, sx=0, sy=1, t0=0.5, ty=0))], (self.TEX8, cbt), target=self.RT8)
                quads = []
                for a, b in self.wrap_runs(out, pb, pb + hs[k]):
                    X, Y = self.texel(out, a)
                    quads.append(Quad(X, Y, X + b - a, Y + 1, Map(s0=rx + 0.5, sx=0, t0=ry + a - pb, tx=1, ty=0)))
                self.emit(f"{name}.{t} interleave plane {k}", sel, quads, (self.TEX8, None), mask=1 << k)
        return Vec(out, rows, out_unit, "S8")


def build(net="minueza", planar=True, wide=False, cal_len=80, **layout):
    """compiler_mz.build for either class (mz_calib imported first by the caller): -> (cfg, w, tok, gm, comp)"""
    import mz_calib
    cfg, w, tok, gm = mz_calib.calibrated(cal_len=cal_len, net=net)
    kw = dict(CM.MODELS[net]["layout"])
    if wide:
        kw.update(CM.WIDE)
        if net == "minueza":
            kw.pop("screen_rows")
    kw.update(layout)
    return cfg, w, tok, gm, (PlanarMzCompiler if planar else CM.MzCompiler)(gm, cfg, **kw)
