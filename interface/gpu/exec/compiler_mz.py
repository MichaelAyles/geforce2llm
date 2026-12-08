"""The model program for Minueza-32M-Chat (dim 312, 10 layers, 12 heads / 4 kv heads of 26, hidden 1092,
vocab 32002, ctx 256): compiler.Compiler generalised to the current simulator (gpu/sim/gpu_model.py, calibrated by
mz_calib.py, plan D), op for op the same arithmetic, verified bit for bit by verify_mz.py.

What differs from stories260K (compiler.py):
  * any-width reductions (gpu_model odd_tree): an odd level pairs its last column with a zero texel; that read
    goes to a permanent zero pixel of the working set (S8 128 or U8 0) through the same pass's second quad
  * vectors longer than a working-set row (h1, h3, swiglu: 1092 bytes; the logits: 32002) are contiguous bytes
    that wrap at the row end (pitch 640): an INDEX8 view of them is still linear, and every pass over them is
    split into one quad per row segment
  * the w2 product image (273 columns) is two stacked halves, the first reduction level reads one from each
  * the lm_head (32002 rows) runs in 16 tiles of up to 2044 rows (a RECT texture must be under 2048 rows), each tile's
    rescale writing its 512 logit pixels straight into the wrapped logits vector
  * RoPE partner by channel routing (gpu_model rope_swizzle): 4 DOT3 / alpha passes, one per output byte
  * per-head units in the RoPE add: pixels that straddle two heads (26 is not a multiple of 4) get per-channel
    constant colours, so one pass per distinct (ca, cb) 4-tuple
  * the RMSNorm sum of squares: pixel-level tree over the 78 pixels, then the two in-pixel levels (gpu_model
    norm_px)
  * argmax over a 2-D logits image (160 x 51 pixels): MAX halving of the width, then the height, in-pixel max;
    then an index painter: per pixel the lowest byte equal to the max (4 alpha-tested passes, highest byte
    first, index = a 2-D index table + byte), per row the lowest pixel (160 one-column quads), the lowest row
    (51 quads)
  * plan D: no embedding pass; the host writes the token's 312-byte S8 embedding row into x (token_uploads)

VRAM (32 MB card)
  0x0000000  WS: the working set, pitch 640 (= an 8-bit 640-wide scanout at start address 0 shows it raw):
             vectors, softmax rows, logits, then the product / reduction zone, then the K and V caches
  WS end     CONST: weights (E8, a row per texel row, pitch = row bytes rounded up to 64), tables, palettes,
             skipping the hole [PUSH_VRAM, SEG_END) that holds nv11.py's ring, the notifier and the resident
             command segments; up to 31 MB (the top 1 MB is RAMIN)
"""
import numpy as np

import compiler as C
import nv11  # noqa: E402  (on the path via passes)
from compiler import (Compiler, Img, Shelf, ConstMem, Vec, pow2, prog_mul, prog_copy, prog_const, prog_pair,
                      prog_dot4, scalar, splat, S0s, O, FIN_REPL)
from passes import (Portion, Programme, prod, sum2, ONE, NEG_ONE, HALF, T0, T1, C0, C1, In, Target, Tex, Map,
                    Quad, Upload, Slot, bytes4, final_words, ALPHA_ONE)

GM = C.GM
PITCH = 640
PX = PITCH // 4
MAX_ROWS = 2048
TILE = 2044                       # lm_head tiles: a RECT texture 2048 rows high is rejected (measured: TEX_NPOT_SIZE
                                  # DATA_ERROR / BAD_ARGUMENT; 1781 rows works), so 2044 = the largest multiple of 4
ZA_ROWS = 512
NOISE_K = 2048                    # sampling: noise windows (128 bytes apart) in the Gumbel table
NOISE_SCALE = 12.0                # sampling: Gumbel noise bytes per unit (S8: g in [-10.6, 10.6])
WS_BASE = 0
SEG_BASE = nv11.NOTIFY_VRAM + 0x1000          # resident command segments, inside the push ctxdma
SEG_END = 0x00D00000
VRAM_END = 0x01F00000                         # RAMIN above
SEG_END_Q28 = 0x00960000                      # q28 (ctx 128, min_tp 32): 1.10 MB of segments in 1.24 MB (run_mz --dry)


class HoleMem(ConstMem):
    """ConstMem that skips reserved ranges and stops at an end address"""

    def __init__(self, base, holes, end, pack=False):
        """pack: first fit -- an upload goes into the lowest gap left before a hole (or by alignment) that holds
        it, not only at the end (q28: an h3 tile that does not fit below the hole otherwise leaves 0.7 MB unused);
        and constants with the same bytes are stored once (read-only: q28's exp / lse palettes repeat, 87 KB)"""
        super().__init__(base)
        self.holes, self.end, self.pack = holes, end, pack
        self.gaps = []                  # [start, end) left unused below the current end
        self.same = {}                  # (bytes, align) -> offset

    def put(self, name, data, align=C.TEX_OFFSET_ALIGN):
        data = bytes(data)
        if self.pack and (data, align) in self.same:
            return self.same[(data, align)]
        if self.pack:
            self.same[(data, align)] = off = self._place(name, data, align)
            return off
        return self._place(name, data, align)

    def _place(self, name, data, align):
        n = len(data)
        if self.pack:
            for i, (a, b) in enumerate(self.gaps):
                off = (a + align - 1) // align * align
                if off + n <= b:
                    self.uploads.append(Upload(off, data, name))
                    self.gaps[i:i + 1] = [g for g in ((a, off), (off + n, b)) if g[1] - g[0] >= 64]
                    return off
        cur = (self.cur + align - 1) // align * align
        for a, b in self.holes:
            if cur < b and a < cur + n:
                cur = (b + align - 1) // align * align
        assert cur + n <= self.end, f"VRAM full at {name} ({cur:#x} + {n})"
        if self.pack and cur > self.cur:          # skipped: the bytes before the next hole (or before cur)
            top = min([a for a, b in self.holes if self.cur <= a < cur] + [cur])
            if top - self.cur >= 64:
                self.gaps.append((self.cur, top))
        self.cur = cur
        return super().put(name, data, align)


def runs(keys):
    """consecutive runs of equal keys -> [(key, start, end)]"""
    out = []
    s = 0
    for i in range(1, len(keys) + 1):
        if i == len(keys) or keys[i] != keys[s]:
            out.append((keys[s], s, i))
            s = i
    return out


class MzCompiler(Compiler):
    def __init__(self, gm, cfg, seg_end=SEG_END, pitch=PITCH, tile=TILE, za_rows=ZA_ROWS, temperature=0.0,
                 noise_k=NOISE_K, width=None, screen_rows=0, pack=False):
        """pitch: the working set's row stride in bytes (= the scanout pitch that shows it); width: the bytes of
        each row used (default: all; 1600 with pitch 1664 for a 1600 x 1200 screen: 1600 = 12.5 x 128, so odd
        rows would not start 128-byte aligned and per-row TEX_OFFSETs (softmax rows, vectors) would be refused);
        tile: lm_head rows per tile; za_rows: the product / reduction zone's height;
        screen_rows: pad the working set to this many rows (everything on screen not written by a pass is 128);
        pack: fill the gaps below the hole first (HoleMem);
        temperature > 0: sample (Gumbel-max on the card, env["noise"] in [0, noise_k) picks the noise per token)
        instead of the greedy argmax"""
        self.gm, self.cfg, self.hw = gm, cfg, gm.hw
        self.min_tp = int(gm.o.get("min_tp", 1))     # gpu_model option: attention at least this wide
        self.temperature, self.noise_k = float(temperature), noise_k
        assert pitch % 64 == 0, "TEX_NPOT_PITCH and the render-target pitch: a multiple of 64"
        self.width = width or pitch
        assert self.width <= pitch and self.width % 4 == 0
        self.pitch, self.PX, self.tile, self.za_rows = pitch, self.width // 4, tile, za_rows
        assert tile % 4 == 0 and tile < 2048
        c = cfg
        assert c.dim % 4 == 0 and c.kv_dim % 4 == 0 and c.hidden_dim % 4 == 0
        assert gm.o["odd_tree"] and gm.o["rope_swizzle"] and gm.o["norm_px"] and not gm.o["score_expand"]
        assert gm.emb_u is not None and not gm.cb, "plan D: every matrix and the embedding at 8 bits"
        self.ws = Shelf(WS_BASE, self.pitch, MAX_ROWS, self.width)
        self._layout()
        self.ws_rows = max(self.ws_rows, screen_rows)
        rows = self.ws_rows
        assert rows < 2048, f"working set {rows} rows: a RECT texture must be under 2048"
        self.RT = Target(WS_BASE, self.pitch, self.PX, rows)
        self.RT8 = Target(WS_BASE, self.pitch, self.width, rows, "B8")
        self.TEX = Tex(WS_BASE, self.pitch, self.PX, rows)
        self.seg_end = seg_end
        self.mem = HoleMem(WS_BASE + rows * self.pitch, [(nv11.PUSH_VRAM, seg_end)], VRAM_END, pack)
        self._constants()
        self.programs = {}
        self.marks = {}

    def tp(self, pos):
        """the attention width (pass-list variant) of position pos: pow2(pos + 1), at least min_tp"""
        return max(pow2(pos + 1), self.min_tp)

    def tps(self):
        """every Tp variant up to the context"""
        return sorted({self.tp(p) for p in range(self.cfg.seq_len)})

    def pieces(self, Tp):
        """the token's passes as resident pieces: common piece i (identical for every Tp: key ("C", i)) and layer
        l's attention for this Tp (key ("A", l, Tp)), alternating: C0 A0 C1 A1 ... A9 C10"""
        passes, _ = self.compile(Tp)
        m = [0] + self.marks[Tp] + [len(passes)]
        out = []
        for i in range(len(m) - 1):
            key = ("C", i // 2) if i % 2 == 0 else ("A", i // 2, Tp)
            out.append((key, passes[m[i]:m[i + 1]]))
        return out

    # ---- layout ---------------------------------------------------------------------------------------------
    def _vec(self, name, nbytes):
        px = (nbytes + 3) // 4
        if px <= self.PX:
            return self.ws.alloc(name, px, 1)
        self.ws.newline()
        img = self.ws.alloc(name, self.PX, (px + self.PX - 1) // self.PX)
        self.ws.newline()
        img.w = px
        img.row_bytes = self.width          # wraps every `width` bytes (rows `pitch` apart)
        return img

    def _layout(self):
        c, ws = self.cfg, self.ws
        L, kvd, S, H, hs = c.n_layers, c.kv_dim, c.seq_len, c.n_heads, c.head_size
        d, hd = c.dim, c.hidden_dim
        V = {}
        for name, n in [("xa", d), ("xb", d), ("xs", d), ("sq", d), ("xn", d), ("q", d), ("qs", d), ("m1", d),
                        ("m2", d), ("qr", d), ("att", H * hs), ("o", d), ("w2", d),
                        ("k", kvd), ("ks", kvd), ("v", kvd), ("kr", kvd), ("mask", S),
                        ("rA", 2 * d // 4), ("rB", d // 4), ("rr", 4), ("top", 4), ("res", 4), ("z8", 4), ("z0", 4)]:
            V[name] = self._vec(name, n)
        ws.newline()
        for name in ("h1", "h3", "sw"):
            V[name] = self._vec(name, hd)
        self.v = V
        self.SC = ws.alloc("scores / p", S // 4, H)
        self.COLS = ws.alloc("columns", 16, H)
        self.COLS2 = ws.alloc("columns 2", 16, H)
        ws.newline()
        self.D = ws.alloc("d", S // 4, H)
        self.E = ws.alloc("e0 / max / d2", S // 4, H)
        ws.newline()
        self.SB = ws.alloc("sum tree A", S // 8, H)
        self.SA = ws.alloc("sum tree B", S // 16, H)
        self.AA = ws.alloc("avg tree A", S // 8, H)
        self.AB = ws.alloc("avg tree B", S // 16, H)
        ws.newline()
        V["logits"] = self._vec("logits", c.vocab_size)
        self.LR = V["logits"].h                                   # rows of the 2-D logits image
        ws.newline()
        if self.temperature > 0:
            V["logits_s"] = self._vec("logits + noise", c.vocab_size)
            ws.newline()
        self.ZA = ws.alloc("products", self.PX, self.za_rows)
        ws.newline()
        self.Kc = []
        for l in range(L):
            self.Kc.append(ws.alloc(f"K cache L{l}", kvd, S // 4))      # side by side if the row is wide enough
        ws.newline()
        self.Vc = [ws.alloc(f"V cache L{l}", S // 4, kvd) for l in range(L)]
        ws.newline()
        self.ws_rows = ws.y + ws.rows
        self.z8 = (V["z8"].x + 0.5, V["z8"].y + 0.5)
        self.z0 = (V["z0"].x + 0.5, V["z0"].y + 0.5)

    # ---- constants ------------------------------------------------------------------------------------------
    def _constants(self):
        gm, c, mem = self.gm, self.cfg, self.mem
        self.pal_id = mem.palette("identity", C.pal_splat(np.arange(256)))
        self.W = {}
        for name, Wu in gm.Wu.items():
            rows, n = Wu.shape
            npad = -(-n // 4) * 4
            pitch = -(-npad // 64) * 64
            tiles = []
            for r0 in range(0, rows, self.tile):
                r1 = min(r0 + self.tile, rows)
                a = np.full((r1 - r0, npad), 128, np.uint8)
                a[:, :n] = Wu[r0:r1]
                off, _ = mem.table(f"W.{name}.{r0 // self.tile}", a, pitch)
                tiles.append((r0, r1, Tex(off, pitch, npad // 4, r1 - r0)))
            self.W[name] = tiles
        self.cos = mem.table("cos", gm.cos_u)
        self.sin = mem.table("sin", gm.sin_u)
        S = c.seq_len
        m = (np.arange(S)[None, :] < np.arange(S + 1)[:, None]).astype(np.uint8) * 255
        self.masktab = mem.table("mask", m)
        # 2-D index table over the logits image: pixel p (row-major, 160 a row) -> (4p & 255, 4p >> 8, 0, 255)
        p = np.arange(self.LR * self.PX)
        it = np.stack([(4 * p) & 255, (4 * p) >> 8, np.zeros_like(p), np.full_like(p, 255)], 1).astype(np.uint8)
        off, _ = mem.table("index2d", it.reshape(self.LR, self.width), self.pitch)
        self.idx2d = Tex(off, self.pitch, self.PX, self.LR)
        if self.temperature > 0:
            # Gumbel noise, S8 at NOISE_SCALE a unit; token t reads the logits-shaped window starting 128 * k
            # bytes in (k = env["noise"]), so consecutive tokens see independent-looking noise
            rng = np.random.default_rng(20261207)
            n = self.LR * self.pitch + 128 * self.noise_k
            u = rng.random(n).clip(1e-12, 1 - 1e-12)
            g = -np.log(-np.log(u))
            nb = (np.clip(np.round(g * NOISE_SCALE), -127, 127) + 128).astype(np.uint8)
            self.noise_off = mem.put("gumbel noise", nb.tobytes())
        self.vecs = {}

    # ---- helpers ----------------------------------------------------------------------------------------------
    def texel(self, img, j):
        """WS pixel of element-pixel j of a (possibly wrapped) vector"""
        p = img.x + j
        return p % self.PX, img.y + p // self.PX

    def wrap_runs(self, img, a, b):
        """[a, b) pixel range of a vector -> sub-ranges that don't cross a row end"""
        out = []
        while a < b:
            p = img.x + a
            e = min(b, a + self.PX - p % self.PX)
            out.append((a, e))
            a = e
        return out

    def zero(self, fmt):
        return self.z8 if fmt == "S8" else self.z0

    def tree_odd(self, name, lanes, w, rows, ops, fmt, bufs, split=None):
        """pixel-level reduction levels of any width (gpu_model.tree): out(k) = in(k) op in(k + h), h = ceil(w/2),
        the last output of an odd level paired with a zero texel. lanes = [(x, y)] side by side in the outputs.
        split[k] = where lane k's columns h.. are at level 0 (a product image stored as two halves)."""
        zx, zy = self.zero(fmt)
        for i, op in enumerate(ops):
            hh = (w + 1) // 2
            full = w - hh
            dst = bufs[i % 2]
            new, quads = [], []
            for k, (x, y) in enumerate(lanes):
                dx, dy = dst.x + k * hh, dst.y
                assert k * hh + hh <= dst.w and rows <= dst.h, (name, dst, w, rows, len(lanes))
                bx, by = split[k] if (i == 0 and split) else (x + hh, y)
                if full:
                    quads.append(Quad(dx, dy, dx + full, dy + rows, Map(s0=x, t0=y), Map(s0=bx, t0=by)))
                if hh > full:
                    quads.append(Quad(dx + full, dy, dx + hh, dy + rows, Map(s0=x + full, t0=y),
                                      Map(s0=zx, sx=0, t0=zy, ty=0)))
                new.append((dx, dy))
            self.emit(f"{name} reduce {op}", prog_pair(op, fmt), quads, (self.TEX, self.TEX))
            lanes, w = new, hh
        assert w == 1, (name, w)
        return lanes

    # ---- dot products ------------------------------------------------------------------------------------------
    def matvec(self, name, x: Vec, out: Img, site_out=None):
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
        ZA = self.ZA
        for t, (r0, r1, wt) in enumerate(self.W[name]):
            trows = r1 - r0
            rows_px = (trows + 3) // 4
            if W <= self.PX:
                segs = [(0, W, ZA.x, ZA.y)]
            else:
                hh = (W + 1) // 2
                segs = [(0, hh, ZA.x, ZA.y), (hh, W, ZA.x, ZA.y + rows_px)]
            wal = -(-W // 32) * 32
            if W <= 96:
                P1 = ZA.sub("P1", 96, 0, 64, rows_px)
            elif len(segs) == 1 and wal + (W + 1) // 2 <= self.PX:
                # beside the products when the first level's half fits there (q28: W 128 in a 512-pixel zone);
                # below them, h1/h3 (352 rows) and the lm_head tiles (511) would run past the zone's 512 rows
                P1 = ZA.sub("P1", wal, 0, self.PX - wal, rows_px)
            else:
                P1 = ZA.sub("P1", 0, len(segs) * rows_px, self.PX, rows_px)
            P0 = ZA.sub("P0", 0, 0, self.PX, rows_px)
            assert P1.y + P1.h <= ZA.y + ZA.h and len(segs) * rows_px <= ZA.h, \
                f"{name}: products / reduction past the {ZA.h}-row product zone"
            for k in range(4):
                hk = (trows - k + 3) // 4
                if hk <= 0:
                    continue
                quads = []
                for c0, c1, sx, sy in segs:
                    for a, b in self.wrap_runs(x.img, c0, c1):
                        tx, ty = self.texel(x.img, a)
                        quads.append(Quad(sx + a - c0, sy, sx + b - c0, sy + hk,
                                          Map(s0=a, t0=k - 1.5, ty=4), Map(s0=tx, t0=ty + 0.5, ty=0)))
                self.emit(f"{name}.{t} product dot4 byte {k}", prog, quads, (wt, self.TEX), mask=1 << k)
            split = [(segs[1][2], segs[1][3])] if len(segs) > 1 else None
            lanes = self.tree_odd(f"{name}.{t}", [(ZA.x, ZA.y)], W, rows_px, ops, "S8", (P1, P0), split)
            cx, cy = lanes[0]
            cbt = self.const_vec(f"cb.{name}.{t}", cb[r0:r1])
            pb = r0 // 4
            last = trows % 4
            main, tail = (rows_px - 1, rows_px) if last else (rows_px, rows_px)
            for lo, hi, mask in ((0, main, 0xF), (main, tail, (1 << last) - 1)):
                quads = []
                for a, b in self.wrap_runs(out, pb + lo, pb + hi):
                    X, Y = self.texel(out, a)
                    quads.append(Quad(X, Y, X + b - a, Y + 1,
                                      Map(s0=cx + 0.5, sx=0, t0=cy + a - pb, tx=1, ty=0),
                                      Map(s0=a - pb, t0=0.5, ty=0)))
                if quads:
                    self.emit(f"{name}.{t} rescale", rprog, quads, (self.TEX, cbt), mask=mask)
        return Vec(out, rows, out_unit, "S8")

    # ---- norms --------------------------------------------------------------------------------------------------
    def rmsnorm(self, name, x: Vec, xs: Vec, out_unit, out: Img):
        gm = self.gm
        n = x.n
        g, ops = gm.plan(name + ".sumsq").get(n)
        sq = self.v["sq"]
        npx = n // 4
        q = Quad(sq.x, sq.y, sq.x + npx, sq.y + 1, Map(s0=x.x, t0=x.y + 0.5, ty=0))
        self.emit(f"{name} square", prog_mul(T0.m("hb"), T0.m("hb"), g, "U8"), [q], (self.TEX, None))
        k = GM.nlev(npx)
        lanes = self.tree_odd(name, [(sq.x, sq.y)], npx, 1, ops[:k], "U8", (self.v["rA"], self.v["rB"])) \
            if k else [(sq.x, sq.y)]
        rr = self.v["rr"]
        s = self.finish(name, lanes[0], 1, ops[k:], "U8", (rr.x + 1, rr.y), (rr.x, rr.y))
        lut, Gn = gm.luts[name + ".lut"]
        pal = self.pal(name, lut)
        sbyte = self.idx8(self.ws_addr(*s), 1, pal)
        q = Quad(out.x, out.y, out.x + npx, out.y + 1, Map(s0=xs.x, t0=xs.y + 0.5, ty=0),
                 Map(s0=0.5, sx=0, t0=0.5, ty=0))
        self.emit(f"{name} normalise (rsqrt palette)", prog_mul(T0.m("hb"), T1, Gn, "S8"), [q], (self.TEX, sbyte))
        return Vec(out, n, out_unit)

    # ---- elementwise ---------------------------------------------------------------------------------------------
    def add(self, name, a: Vec, b: Vec, target_unit, out: Img):
        """gpu_model.add with per-element constants: one pass per distinct per-pixel (ca, cb) 4-tuple
        (per-channel constant colours)"""
        hw = self.hw
        for Gn in GM.GAINS[1:]:
            ca = hw.one * np.asarray(a.unit) / (Gn * np.asarray(target_unit))
            cb = hw.one * np.asarray(b.unit) / (Gn * np.asarray(target_unit))
            if max(np.max(ca), np.max(cb)) <= 255.0:
                break
        ca, cb = GM.byte_near(ca), GM.byte_near(cb)
        n = a.n
        assert n % 4 == 0 and n // 4 <= self.PX
        ca = np.broadcast_to(ca, (n,)) if ca.size == 1 else ca
        cb = np.broadcast_to(cb, (n,)) if cb.size == 1 else cb
        s0, s1 = GM.gain_stages(Gn)
        assert s1 == 1
        keys = [(tuple(int(v) for v in ca[4 * p:4 * p + 4]), tuple(int(v) for v in cb[4 * p:4 * p + 4]))
                for p in range(n // 4)]
        groups = {}
        for key, p0, p1 in runs(keys):
            groups.setdefault(key, []).append((p0, p1))
        for (k0, k1), segs in groups.items():
            prog = Programme(sum2(T0.m("hb"), C0, T1.m("hb"), C1, scale=s0),
                             sum2(T0.m("hb").A(), C0.A(), T1.m("hb").A(), C1.A(), scale=s0),
                             sum2(S0s, ONE, HALF, ONE), sum2(S0s.A(), ONE, HALF.A(), ONE), bytes4(*k0), bytes4(*k1))
            quads = [Quad(out.x + p0, out.y, out.x + p1, out.y + 1, Map(s0=a.x + p0, t0=a.y + 0.5, ty=0),
                          Map(s0=b.x + p0, t0=b.y + 0.5, ty=0)) for p0, p1 in segs]
            self.emit(f"{name} add", prog, quads, (self.TEX, self.TEX))
        return Vec(out, n, target_unit)

    def swizzle(self, name, a: Vec, out: Img):
        """gpu_model.swizzle: out[2i] = -a[2i+1], out[2i+1] = a[2i]; one colour-masked pass per output byte"""
        f0, f1 = FIN_REPL
        rb = sum2(S0s, ONE, HALF, ONE)
        q = [Quad(out.x, out.y, out.x + a.n // 4, out.y + 1, Map(s0=a.x, t0=a.y + 0.5, ty=0))]
        for byte, src, neg in ((0, 1, True), (1, 0, False), (2, 3, True), (3, 2, False)):
            mp = "hbneg" if neg else "hb"
            if src == 3:
                rgb0 = prod(T0.A().m(mp), ONE)
                cw = 0
            else:
                cs = [0, 0, 0, 0]
                cs[src] = 255
                rgb0 = prod(T0.m(mp), C0, dot=True)
                cw = bytes4(*cs)
            self.emit(f"{name} swizzle byte {byte}", Programme(rgb0, Portion(), rb, Portion(), cw, 0, f0, f1), q,
                      (self.TEX, None), mask=1 << byte)
        un = np.asarray(a.unit)
        if un.ndim:
            un2 = np.empty_like(un)
            un2[0::2], un2[1::2] = un[1::2], un[0::2]
            un = un2
        return Vec(out, a.n, un)

    def swiglu(self, name, h1: Vec, h3: Vec, out_unit, out: Img):
        gm = self.gm
        lut, g = gm.luts[(name, "silu")]
        pal = self.pal((name, "silu"), lut)
        n = h1.n
        quads = []
        assert n <= self.width or self.width == self.pitch, "a wrapped vector read linearly must be contiguous"
        for b0 in range(0, n, self.width):
            b1 = min(n, b0 + self.width)
            X, Y = 4 * out.x + b0 % self.width, out.y + b0 // self.width
            assert out.x == 0 or n <= self.width - 4 * out.x
            quads.append(Quad(X, Y, X + b1 - b0, Y + 1, Map(s0=b0, t0=0.5, ty=0), Map(s0=b0, t0=0.5, ty=0)))
        self.emit(f"{name} silu(palette)*h3", prog_mul(T0.m("ex"), T1.m("hb"), g, "S8"), quads,
                  (self.idx8(h1.addr, n, pal), self.idx8(h3.addr, n, self.pal_id)), target=self.RT8)
        return Vec(out, n, out_unit)

    # ---- the token --------------------------------------------------------------------------------------------
    def compile(self, Tp):
        if Tp in self.programs:
            return self.programs[Tp]
        self.out, self.sites = [], []
        gm, c = self.gm, self.cfg
        f = gm.fac
        L, n, kvd = c.n_layers, c.dim, c.kv_dim
        V = self.v
        x = Vec(V["xa"], n, gm.unit("emb"))          # written by the host (token_uploads)
        self.site("emb", x)
        marks = []
        xbuf = [V["xa"], V["xb"]]
        xi = 0
        for l in range(L):
            P = f"L{l}."
            h = self.norm_block(P + "attn_norm", x, P + "attn_s", P + "attn_x", P + "attn_norm_n")
            self.site(P + "attn_norm", h, f[P + "attn_norm"])
            q = self.matvec(P + "q", h, V["q"], P + "q_both")
            k = self.matvec(P + "k", h, V["k"], P + "k_both")
            v = self.matvec(P + "v", h, V["v"])
            self.site(P + "q", q, f[P + "q"])
            self.site(P + "k", k, f[P + "k"])
            self.site(P + "v", v, f[P + "v"])
            qs = self.swizzle(P + "q", q, V["qs"])
            ks = self.swizzle(P + "k", k, V["ks"])
            q = self.rope(P + "q", q, qs, gm.unit(P + "q_rope_s"), V["qr"])
            k = self.rope(P + "k", k, ks, gm.unit(P + "k_rope"), V["kr"])
            self.site(P + "q_rope", q, f[P + "q"])
            self.site(P + "k_rope", k, f[P + "k"])
            self.cache_write(l, k, v)
            marks.append(len(self.out))
            if l == 0:
                mo, mp = self.masktab
                mtex = Tex(Slot("mask row", lambda e, mo=mo, mp=mp: mo + (e["pos"] + 1) * mp), mp, mp // 4, 1)
                mk = V["mask"]
                self.emit("softmax mask", prog_copy(),
                          [Quad(mk.x, mk.y, mk.x + self.px(Tp), mk.y + 1, Map(t0=0.5, ty=0))], (mtex, None))
            att = self.attention(l, q, Tp)
            marks.append(len(self.out))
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
        if self.temperature > 0:
            lg = self.sample_noise(lg)
        self.argmax(lg)
        self.programs[Tp] = (self.out, self.sites)
        self.marks[Tp] = marks
        return self.programs[Tp]

    def cache_write(self, l, k: Vec, v: Vec):
        kvd = self.cfg.kv_dim
        K, Vc = self.Kc[l], self.Vc[l]
        kin = self.idx8(k.addr, kvd, self.pal_id)
        vin = self.idx8(v.addr, kvd, self.pal_id)
        ky = Slot("K row", lambda e, y=K.y: y + e["pos"] // 4)
        ky1 = Slot("K row+1", lambda e, y=K.y: y + e["pos"] // 4 + 1)
        cm = Slot("cache byte mask", lambda e: 1 << (e["pos"] % 4))
        self.emit(f"L{l} K cache write", prog_copy(), [Quad(K.x, ky, K.x + kvd, ky1, Map(t0=0.5, ty=0))],
                  (kin, None), mask=cm)
        vx = Slot("V col", lambda e, x=Vc.x: x + e["pos"] // 4)
        vx1 = Slot("V col+1", lambda e, x=Vc.x: x + e["pos"] // 4 + 1)
        self.emit(f"L{l} V cache write", prog_copy(), [Quad(vx, Vc.y, vx1, Vc.y + kvd,
                                                            Map(s0=0, sx=0, sy=1, t0=0.5, ty=0))],
                  (vin, None), mask=cm)

    def attention(self, l, q: Vec, Tp):
        gm, hw, c = self.gm, self.hw, self.cfg
        hs, H, kvm = c.head_size, c.n_heads, c.kv_mul
        T_lo = Tp // 2 + 1 if Tp > self.min_tp else 1          # every T this variant runs
        Tpx = self.px(Tp)
        Lv = GM.nlev(Tp)
        ku, vu = gm.unit(f"L{l}.k_rope"), gm.unit(f"L{l}.v")
        win = gm.o["win"]
        P = f"L{l}."
        ZA, SC, D, E, COLS, mk = self.ZA, self.SC, self.D, self.E, self.COLS, self.v["mask"]
        Kc, Vc = self.Kc[l], self.Vc[l]
        # ---- scores: product (a lane of hs x Tpx pixels per head), reduction over the hs elements, rescale
        g_s, ops_s = gm.plan(P + "scores").get(hs)
        qin = self.idx8(q.addr, q.n, self.pal_id)
        per = self.PX // hs
        nb = (H + per - 1) // per
        lanes0 = [(ZA.x + hs * (h % per), ZA.y + (h // per) * Tpx) for h in range(H)]
        quads = []
        for h, (lx, ly) in enumerate(lanes0):
            g = h // kvm
            quads.append(Quad(lx, ly, lx + hs, ly + Tpx, Map(s0=Kc.x + hs * g, t0=Kc.y),
                              Map(s0=hs * h, t0=0.5, ty=0)))
        self.emit(P + "scores product", prog_mul(T0.m("hb"), T1.m("hb"), g_s, "S8"), quads, (self.TEX, qin))
        B1 = ZA.sub("SB1", 0, nb * Tpx, self.PX, Tpx)
        B2 = ZA.sub("SB2", 0, (nb + 1) * Tpx, self.PX, Tpx)
        lanes = self.tree_odd(P + "scores", lanes0, hs, Tpx, ops_s, "S8", (B1, B2))
        self.emit(P + "scores pre-mask", prog_copy(), [Quad(SC.x, SC.y, SC.x + Tpx, SC.y + H,
                                                            Map(s0=mk.x, t0=mk.y + 0.5, ty=0))], (self.TEX, None))
        su_h, nav = [], ops_s.count("avg")
        bias = gm.tbias.get((P + "scores", hs), GM.tree_bias(hw, ops_s, 0.0))
        for h in range(H):
            hi, lo = gm.cal["win"][(l, h)]
            lo = lo - win
            su = (hi - lo) / 255.0 * gm.o["margin"]
            off = (hi + lo) / 2.0
            su_h.append(su)
            g = h // kvm
            consts = set()
            for T in range(T_lo, Tp + 1):
                um = np.broadcast_to(np.asarray(ku[g * hs], np.float64), (T,))
                unit_y = O * um * q.unit[h * hs] / g_s * 2 ** nav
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
        # ---- softmax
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
            ln, w = self.tree_px(P + f"softmax {kind}", [(E.x, E.y)], Tpx, H, [op] * pl, "U8", bufs)
            cols[kind] = self.finish(P + f"softmax {kind}", ln[0], H, [op] * (Lv - pl), "U8",
                                     (COLS.x + 5, COLS.y), rc)
        lse = (COLS.x + 3, COLS.y)
        for h in range(H):
            p0 = self.pal(("lse", l, h, 0), gm._lut_lse(su_h[h], 0))
            pN = self.pal(("lse", l, h, Lv), gm._lut_lse(su_h[h], Lv))
            ex, av = cols["sum"], cols["avg"]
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
        # ---- p . V
        g_v, ops_v = gm.plan(P + "pv").get(Tp)
        PV = ZA.sub("PV", 0, 0, Tpx, H * hs)
        S4 = self.cfg.seq_len // 4
        pbx, fx = max(64, S4), max(150, max(64, S4) + S4 // 2 + 1)      # (64, 150) up to ctx 256
        assert fx + 2 <= self.PX and H * hs <= ZA.h, (fx, H * hs, ZA.h)
        PB = ZA.sub("PVB", pbx, 0, max(Tpx // 2, 1), H * hs)
        quads = []
        for h in range(H):
            g = h // kvm
            quads.append(Quad(PV.x, PV.y + hs * h, PV.x + Tpx, PV.y + hs * h + hs,
                              Map(s0=Vc.x, t0=Vc.y + hs * g),
                              Map(s0=SC.x, t0=SC.y + h + 0.5, ty=0)))
        self.emit(P + "pv product", prog_mul(T0.m("hb"), T1, g_v, "S8"), quads, (self.TEX, self.TEX))
        ln, w = self.tree_px(P + "pv", [(PV.x, PV.y)], Tpx, H * hs, ops_v[:pl], "S8", (PB, PV))
        col = self.finish(P + "pv", ln[0], H * hs, ops_v[pl:], "S8", (ZA.x + fx, PV.y), (ZA.x + fx + 1, PV.y))
        um = np.broadcast_to(np.asarray(vu, np.float64), (hs,))
        unit_y = O * um * (1.0 / 255.0) / g_v * 2 ** ops_v.count("avg")
        bias = gm.tbias.get((P + "pv", Tp), GM.tree_bias(hw, ops_v, 0.0))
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

    def sample_constants(self, lg: Vec):
        """(ca, cb): logits_s = (logit * ca + noise * cb) / 255, so that argmax(logits_s) = argmax(logit / T + g):
        cb / ca = T / (NOISE_SCALE * unit); ca = 128 (half the logit bytes: no saturation at the top)"""
        u = float(np.max(np.asarray(lg.unit)))
        ratio = self.temperature / (NOISE_SCALE * u)
        ca, cb = (128, 128 * ratio) if 128 * ratio <= 255 else (255 / ratio, 255)
        return int(round(ca)), max(1, int(round(cb)))

    def sample_noise(self, lg: Vec):
        """Gumbel-max sampling: logits_s = logits / 2 + (T / 2 unit) g, one pass over the 2-D logits image"""
        L_, Ls = lg.img, self.v["logits_s"]
        ca, cb = self.sample_constants(lg)
        prog = Programme(sum2(T0.m("hb"), C0, T1.m("hb"), C1), sum2(T0.m("hb").A(), C0.A(), T1.m("hb").A(), C1.A()),
                         sum2(S0s, ONE, HALF, ONE), sum2(S0s.A(), ONE, HALF.A(), ONE), splat(ca), splat(cb))
        no = self.noise_off
        nt = Tex(Slot("noise window", lambda e, no=no: no + 128 * e.get("noise", 0)), self.pitch, self.PX, self.LR)
        self.emit("sample: logits + T gumbel", prog, [Quad(Ls.x, Ls.y, Ls.x + self.PX, Ls.y + self.LR,
                                                          Map(s0=L_.x, t0=L_.y), Map(s0=0, t0=0))], (self.TEX, nt))
        return Vec(Ls, lg.n, lg.unit, "S8")

    def argmax(self, lg: Vec):
        """the first index whose logit byte equals the maximum -> res (byte 0 = id & 255, byte 1 = id >> 8)"""
        V, ZA, R = self.v, self.ZA, self.LR
        L_ = lg.img
        am = ZA.sub("argmax max", 0, 0, self.PX, R)
        eq = ZA.sub("argmax eq", 0, R, self.PX, R)
        M = ZA.sub("argmax index", 0, 2 * R, self.PX, R)
        R1 = ZA.sub("argmax rows", 0, 3 * R, 1, R)
        top, res = V["top"], V["res"]
        self.emit("argmax copy", prog_copy(), [Quad(am.x, am.y, am.x + self.PX, am.y + R, Map(s0=L_.x, t0=L_.y))],
                  (self.TEX, None))
        w = self.PX
        while w > 1:
            hh = (w + 1) // 2
            self.emit("argmax max (width)", prog_copy(), [Quad(am.x, am.y, am.x + w - hh, am.y + R,
                                                               Map(s0=am.x + hh, t0=am.y))], (self.TEX, None),
                      blend="max")
            w = hh
        r = R
        while r > 1:
            hh = (r + 1) // 2
            self.emit("argmax max (height)", prog_copy(), [Quad(am.x, am.y, am.x + 1, am.y + r - hh,
                                                                Map(s0=am.x, t0=am.y + hh))], (self.TEX, None),
                      blend="max")
            r = hh
        self.finish_max("argmax", (am.x, am.y), 1, 4, (top.x, top.y))
        self.emit("argmax equal", Programme(sum2(T0, ONE, T1, NEG_ONE), sum2(T0.A(), ONE, T1.A(), NEG_ONE),
                                            sum2(S0s, ONE, ONE, ONE), sum2(S0s.A(), ONE, ONE, ONE)),
                  [Quad(eq.x, eq.y, eq.x + self.PX, eq.y + R, Map(s0=L_.x, t0=L_.y),
                        Map(s0=top.x + 0.5, sx=0, t0=top.y + 0.5, ty=0))], (self.TEX, self.TEX))
        self.emit("argmax clear", prog_const(0), [Quad(M.x, M.y, M.x + self.PX, M.y + R),
                                                  Quad(R1.x, R1.y, R1.x + 1, R1.y + R),
                                                  Quad(res.x, res.y, res.x + 1, res.y + 1)])
        fin = final_words(a=ALPHA_ONE, b=In("spare1"), g=In("spare0"))
        q = [Quad(M.x, M.y, M.x + self.PX, M.y + R, Map(s0=eq.x, t0=eq.y), Map(s0=0, t0=0))]
        for c in (3, 2, 1, 0):
            if c == 3:
                rgb0, c0 = prod(T0.A(), ONE), 0
            else:
                cs = [0, 0, 0, 0]
                cs[c] = 255
                rgb0, c0 = prod(T0, C0, dot=True), bytes4(*cs)
            prog = Programme(rgb0, Portion(), sum2(T1, ONE, C1, ONE, out="spare1"), Portion(), c0,
                             bytes4(c, 0, 0, 0), fin[0], fin[1])
            self.emit(f"argmax index byte {c}", prog, q, (self.TEX, self.idx2d), alpha_test=(0x202, 255))
        cp = Programme(prod(T0, ONE), prod(T0.A(), ONE))
        quads = [Quad(R1.x, R1.y, R1.x + 1, R1.y + R, Map(s0=M.x + xx + 0.5, sx=0, t0=M.y))
                 for xx in reversed(range(self.PX))]
        self.emit("argmax lowest pixel per row", cp, quads, (self.TEX, None), alpha_test=(0x202, 255))
        quads = [Quad(res.x, res.y, res.x + 1, res.y + 1, Map(s0=R1.x + 0.5, sx=0, t0=R1.y + r_ + 0.5, ty=0))
                 for r_ in reversed(range(R))]
        self.emit("argmax lowest row", cp, quads, (self.TEX, None), alpha_test=(0x202, 255))
        self.result_addr = res.off()

    # ---- host side ------------------------------------------------------------------------------------------
    def token_uploads(self, token):
        """plan D: the token's S8 embedding row, written into x before the token's passes"""
        return [Upload(self.v["xa"].off(), self.gm.emb_u[token].tobytes(), "embedding row")]

    def load_uploads(self, fill=128):
        """constants, palettes, weights, and the working set's initial state: everything 128 (S8 zero, black on
        the diverging scanout palette) except the U8 zero texel and the logits image (0: argmax padding)"""
        for Tp in self.tps():
            self.compile(Tp)
        ws = np.full((self.ws_rows, self.pitch), fill, np.uint8)
        z0, lg = self.v["z0"], self.v["logits"]
        ws[z0.y, 4 * z0.x:4 * z0.x + 4] = 0
        ws[lg.y:lg.y + lg.h, :] = 0
        return [Upload(WS_BASE, ws.tobytes(), "working set")] + self.mem.uploads

    def reset_uploads(self):
        out = []
        for img in self.Kc + self.Vc:
            for r in range(img.h):
                out.append(Upload(img.off(0, r), bytes([128]) * (4 * img.w), "cache"))
        return out

    # ---- the scanout window as a labelled map (the capture page's overlay) -------------------------------------
    DESCR = {
        "xa": "residual stream x (ping), S8: one byte per channel", "xb": "residual stream x (pong)",
        "xs": "x / smoothing (the RMSNorm input)", "sq": "x squared (RMSNorm sum of squares, U8)",
        "xn": "normalised x (attention / FFN input)", "q": "query (after wq)", "qs": "query, pairs swapped (RoPE)",
        "m1": "RoPE: x * cos", "m2": "RoPE: swapped x * sin", "qr": "query after RoPE",
        "att": "attention output (all heads)", "o": "attention output projection (wo)", "w2": "FFN output (w2)",
        "k": "key (after wk)", "ks": "key, pairs swapped (RoPE)", "v": "value (after wv)", "kr": "key after RoPE",
        "mask": "softmax mask row (255 = visible position)", "rA": "RMSNorm reduction ping", "rB": "RMSNorm reduction pong",
        "rr": "RMSNorm sum", "top": "argmax: the maximum byte", "res": "the next token id (the one dword read back)",
        "z8": "permanent S8 zero (odd reduction levels read it)", "z0": "permanent U8 zero",
        "h1": "FFN gate (w1)", "h3": "FFN up (w3)", "sw": "SwiGLU: silu(h1) * h3",
        "columns": "per-head columns: softmax max, sum, log-sum-exp", "columns 2": "per-head column: softmax average",
        "sum tree A": "softmax sum reduction (ping)", "sum tree B": "softmax sum reduction (pong)",
        "avg tree A": "softmax average reduction (ping)", "avg tree B": "softmax average reduction (pong)",
        "logits": "logits, one byte per vocabulary entry (wrapped rows)",
        "logits + noise": "logits / 2 + T x Gumbel noise: the argmax of this samples at temperature T",
        "products": "product / reduction zone: every matvec's 4-MACs-a-pixel products and their halving trees, "
                    "attention q.K and p.V products, the argmax buffers (reused pass by pass)",
    }

    def layout_map(self, screen=(1600, 1200)):
        """every region of the working set inside the scanout window: name, VRAM address, x/y/w/h in screen pixels
        (1 byte = 1 pixel, row = working-set row), description; for the capture page's overlay"""
        c = self.cfg
        W, Hs = screen
        out = []

        def add(name, x, y, w, h, descr, group, addr=None):
            if y >= Hs or x >= W:
                return
            out.append(dict(name=name, addr=addr if addr is not None else WS_BASE + y * self.pitch + x,
                            x=int(x), y=int(y), w=int(min(w, W - x)), h=int(min(h, Hs - y)), descr=descr,
                            group=group))

        S, H, hs = c.seq_len, c.n_heads, c.head_size
        for it in self.ws.items:
            n = it.name
            if n.startswith("K cache"):
                l = n.split("L")[-1]
                add(f"L{l} K cache", 4 * it.x, it.y, 4 * it.w, it.h,
                    f"layer {l} keys: channel -> column (4 bytes = 4 positions), position / 4 -> row; "
                    f"{c.kv_dim} channels x {S} positions", "cache")
            elif n.startswith("V cache"):
                l = n.split("L")[-1]
                add(f"L{l} V cache", 4 * it.x, it.y, 4 * it.w, it.h,
                    f"layer {l} values: position -> column, channel -> row; {S} positions x {c.kv_dim} channels",
                    "cache")
            elif n in ("scores / p", "d", "e0 / max / d2"):
                what = {"scores / p": "attention scores, then probabilities p", "d": "softmax: max - score",
                        "e0 / max / d2": "softmax: exp / max tree / d + lse"}[n]
                for h in range(it.h):
                    add(f"{n} head {h}", 4 * it.x, it.y + h, 4 * it.w, 1, f"{what}, head {h}: one byte per position",
                        "attention")
            elif n in ("logits", "logits + noise"):
                add(n, 4 * it.x, it.y, 4 * self.PX, it.h, self.DESCR[n], "logits")
            elif n == "products":
                add(n, 4 * it.x, it.y, 4 * it.w, it.h, self.DESCR[n], "products")
            else:
                grp = "attention" if ("tree" in n or "columns" in n) else "vector"
                add(n, 4 * it.x, it.y, 4 * it.w, it.h, self.DESCR.get(n, n), grp)
        # logits tiles: which rows of the lm_head (and so which bytes of the logits) each tile produces
        lg = self.v["logits"]
        for t, (r0, r1, _) in enumerate(self.W["cls"]):
            a = r0
            while a < r1:
                p0 = lg.x * 4 + a
                y, x = lg.y + p0 // self.width, p0 % self.width
                e = min(r1, a + self.width - x)
                add(f"logits tile {t}", x, y, e - a, 1, f"lm_head tile {t}: vocabulary ids {r0}..{r1 - 1}", "logits")
                a = e
        # inside the product zone: the layouts of its main users (largest variant)
        ZA = self.ZA
        zx, zy = 4 * ZA.x, ZA.y
        mv = [(n, *self.gm.Wu[n].shape) for n in ("L0.q", "L0.h1", "L0.w2")]
        for n, rows, ncol in mv:
            Wp = -(-ncol // 4)
            add(f"{n.split('.')[1]} products", zx, zy, 4 * min(Wp, self.PX), min(rows, self.tile) // 4,
                f"matvec {n.split('.')[1]} ({rows} x {ncol}): pixel (j, i) = weight row 4i+c . x texel j, "
                f"then halving reductions to one column", "products")
        Tpx = S // 4
        add("q.K products", zx, zy, 4 * hs * min(H, self.PX // hs), Tpx,
            f"attention scores: per head a {hs}-column lane, 4 positions a pixel", "products")
        add("p.V products", zx, zy, 4 * Tpx, H * hs, f"attention p.V: positions -> columns, {H} heads x {hs} "
            f"channels -> rows", "products")
        return dict(model=None, screen=dict(w=W, h=Hs), pitch=self.pitch, width=self.width, ws_rows=self.ws_rows,
                    regions=out)

    def vram_map(self):
        rows = [(WS_BASE, self.ws_rows * self.pitch, f"working set ({self.ws_rows} rows of {self.pitch})")]
        rows += sorted((u.offset, len(u.data), u.name) for u in self.mem.uploads)
        return rows


# ---- the models this compiler runs ----------------------------------------------------------------------------
# label, and the MzCompiler layout arguments (the working set's pitch = the scanout pitch that shows it)
MODELS = {
    "minueza": dict(label="Minueza-32M-Chat", layout=dict()),
    # our 12M Q&A model (gpu/train): K cache rows are 384 pixels wide, so it needs the wide pitch; lm_head tiles
    # of 1536 rows and a 384-row product zone (the p.V product image is 6 heads x 64 rows)
    "q12": dict(label="Q&A-12M", layout=dict(pitch=1664, width=1600, tile=1536, za_rows=384,
                                                           screen_rows=1200)),
    # its 28M successor (gpu/train v2, dim 512, 8 layers, 8 heads of 64, hidden 1408): K cache rows are 512 pixels
    # wide, so the pitch is 2048 (a 1600 x 1200 screen at CRTC pitch 2048 shows the left 1600 bytes of each row);
    # lm_head in tiles of 2044 rows, and a 512-row product zone (the p.V product image is 8 heads x 64 rows)
    "q28": dict(label="Q&A-28M", layout=dict(pitch=2048, za_rows=512, pack=True, seg_end=SEG_END_Q28,
                                             noise_k=256)),     # sampling: 2048 windows (~270 KB) do not fit
}


WIDE = dict(pitch=1664, width=1600, screen_rows=1200)      # the 1600 x 1200 screen (VBE 145h, CRTC pitch 1664)


def build(net="minueza", temperature=0.0, cal_len=80, wide=False, **layout):
    """-> (cfg, w, tok, gm, comp): the calibrated model (mz_calib, imported first by the caller) and its compiler;
    wide: lay the working set out for the 1600 x 1200 screen (q12 always is)"""
    import mz_calib
    cfg, w, tok, gm = mz_calib.calibrated(cal_len=cal_len, net=net)
    kw = dict(MODELS[net]["layout"])
    if wide and net == "minueza":       # the others have their own wide layouts
        kw.update(WIDE)
        if net == "minueza":            # 1041 rows; padding to 1200 does not fit in VRAM with its 24 MB of weights
            kw.pop("screen_rows")       # (rows 1041.. of the screen show the start of the constants)
    kw.update(layout)
    return cfg, w, tok, gm, MzCompiler(gm, cfg, temperature=temperature, **kw)
