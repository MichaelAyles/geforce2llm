"""SimCard: a simulated NV11 that executes Passes per pixel from their raw method words.

  * 32 MB of VRAM as a byte array.
  * Textures: A8R8G8B8_RECT (linear, texel units, NEAREST = floor) and INDEX8 (POT, swizzled, normalised
    coordinates: texel = floor(s * w)), 256-entry A8R8G8B8 palette. Coordinates are clamped to the edge; the
    `strict` flag (default) instead raises on any fetch outside the texture, which catches layout bugs.
  * Register combiners decoded from RC_IN_*/RC_OUT_*/RC_COLOR/RC_FINAL*: inputs, the 8 mappings, RGB/alpha/blue
    component usage, AB / CD / AB+CD / DOT3 outputs to any register, scale x1/2 x1 x2 x4, bias -1/2. Arithmetic
    is gpusim's measured model: registers are integers (1.0 = 255) clamped to [-255, 255]; all products of an
    output are summed exactly and rounded once to nearest after the scale; the final combiner clamps to [0, 255].
  * Colour mask, blending ONE/ONE with ADD (saturating), MIN, MAX, REVERSE_SUBTRACT (dst - src, floored at 0),
    alpha test (output alpha against REF, before blending), A8R8G8B8 and B8 (stores the blue channel) targets.
    These were measured exact on the card (measure_more.py).
Mux and the fog/primary/secondary registers are not modelled (raise).

Texture cache (cache_check=True): the card serves texels written since the last barrier stale (measured), so every
byte a pass or a host upload writes is "dirty" until a Barrier marker (barrier_sched.Barrier, anything with
is_barrier) in the pass list; a texel or palette fetch that touches a dirty byte (or a dirty granule-byte block)
raises StaleRead. Off by default: lists without explicit barriers rely on the Emitter's own insertion.
"""
import numpy as np

from passes import REG_NAME, SCALE_OF, val, Pass, Upload, check_tex_offset, check_rt_offset, check_tex_pitch
import nv11

O = 255
HALF = 128
MAPI = {0: "u", 1: "inv", 2: "ex", 3: "exneg", 4: "hb", 5: "hbneg", 6: "s", 7: "sneg"}
BLEND_EQ = {"add", "min", "max", "rsub"}
ALPHA_FUNCS = {0x200: lambda a, r: np.zeros_like(a, bool), 0x201: np.less, 0x202: np.equal,
               0x203: np.less_equal, 0x204: np.greater, 0x205: np.not_equal, 0x206: np.greater_equal,
               0x207: lambda a, r: np.ones_like(a, bool)}


def mapping(r, m):
    p = np.maximum(r, 0)
    if m == "u":
        return p
    if m == "inv":
        return O - np.minimum(p, O)
    if m == "ex":
        return 2 * p - O
    if m == "exneg":
        return O - 2 * p
    if m == "hb":
        return p - HALF
    if m == "hbneg":
        return HALF - p
    if m == "s":
        return r
    if m == "sneg":
        return -r
    raise ValueError(m)


class StaleRead(RuntimeError):
    """a texture fetch of bytes written since the last barrier (the card would read them stale)"""


def round_scale(s, scale):
    """gpusim.stage's single rounding: (sum * scale) / 255 to nearest, half up; clamp to +-1."""
    sn, sd = {0.5: (1, 2), 1: (1, 1), 2: (2, 1), 4: (4, 1)}[scale]
    den = O * sd
    r = np.floor_divide(2 * s * sn + den, 2 * den)
    return np.clip(r, -O, O)


class SimCard:
    def __init__(self, vram_mb=32, strict=True, cache_check=False, granule=1):
        self.vram = np.zeros(vram_mb << 20, np.uint8)
        self.strict = strict
        self.stats = dict(passes=0, quads=0, pixels=0, barriers=0)
        self.cache_check, self.granule = cache_check, granule
        self.dirty = np.zeros(((vram_mb << 20) + granule - 1) // granule, bool) if cache_check else None
        self.dirty_list = []          # (who, granule index array) since the last barrier
        self.cur_pass = None

    # ---- texture cache model ----------------------------------------------------------------------------------
    def barrier(self):
        self.stats["barriers"] += 1
        if self.cache_check:
            for _, g in self.dirty_list:
                self.dirty[g] = False
            self.dirty_list = []

    def _mark(self, addrs, who):
        if self.cache_check:
            g = np.unique(np.asarray(addrs, np.int64).ravel() // self.granule)
            self.dirty[g] = True
            self.dirty_list.append((who, g))

    def _mark_range(self, off, n, who):
        if n:
            g = slice(off // self.granule, (off + n - 1) // self.granule + 1)
            self.dirty[g] = True
            self.dirty_list.append((who, g))

    def _check(self, addrs, what):
        if self.cache_check:
            g = np.asarray(addrs, np.int64).ravel() // self.granule
            bad = self.dirty[g]
            if bad.any():
                a = int(g[np.argmax(bad)])
                who = [w for w, gg in self.dirty_list
                       if (gg.start <= a < gg.stop if isinstance(gg, slice) else np.any(gg == a))]
                raise StaleRead(f"pass {self.cur_pass!r} fetches {what} at {a * self.granule:#x} (granule "
                                f"{self.granule}), written since the last barrier by {who[-3:]}")

    # ---- host access ----------------------------------------------------------------------------------------
    def upload(self, u):
        if isinstance(u, Upload):
            u = [u]
        for x in u:
            b = np.frombuffer(bytes(x.data), np.uint8)
            self.vram[x.offset:x.offset + len(b)] = b
            if self.cache_check:
                self._mark_range(x.offset, len(b), "upload " + x.name)

    def write_bytes(self, off, data):
        b = np.frombuffer(bytes(data), np.uint8)
        self.vram[off:off + len(b)] = b
        if self.cache_check:
            self._mark_range(off, len(b), "host write")

    def read_bytes(self, off, n):
        return self.vram[off:off + n].copy()

    def read32(self, off):
        return int(self.vram[off:off + 4].view(np.uint32)[0])

    # ---- textures ----------------------------------------------------------------------------------------------
    def fetch(self, tex, s, t, env):
        off = val(tex.offset, env)
        if tex.fmt == "INDEX8":
            w, h = tex.w, tex.h
            assert w & (w - 1) == 0 and h & (h - 1) == 0
            # normalised coordinates on the card: s/w, then texel floor(s_n * w); exact for POT w
            i = np.floor((s / w) * w).astype(np.int64)
            j = np.floor((t / h) * h).astype(np.int64)
            i, j = self._clamp(i, w, tex, "s"), self._clamp(j, h, tex, "t")
            idx = np.array([nv11.swizzle_offset(int(a), int(b), w, h) for a, b in zip(i, j)], np.int64) \
                if h > 1 else i
            self._check(off + idx, "INDEX8 texels")
            byte = self.vram[off + idx].astype(np.int64)
            pal = tex.palette
            addr = pal + 4 * byte
            self._check(addr[:, None] + np.arange(4)[None, :], "palette entries")
            return np.stack([self.vram[addr + c] for c in range(4)], 1).astype(np.int64)
        if tex.fmt == "I8_RECT":
            # one byte a texel (measured, doom_probe t_i8rect: the byte arrives in blue). Whether it is also
            # replicated into G, R and A is not measured: modelled as blue only (G = R = A = 0), or replicated
            # with i8_replicates=True, so a programme that relies on the other channels fails in simulation.
            i = self._clamp(np.floor(s).astype(np.int64), tex.w, tex, "s")
            j = self._clamp(np.floor(t).astype(np.int64), tex.h, tex, "t")
            addr = off + j * tex.pitch + i
            self._check(addr, "I8 texels")
            v = self.vram[addr].astype(np.int64)
            z = v if getattr(self, "i8_replicates", False) else np.zeros_like(v)
            return np.stack([v, z, z, z], 1)
        assert tex.fmt == "A8R8G8B8_RECT", tex.fmt
        i = self._clamp(np.floor(s).astype(np.int64), tex.w, tex, "s")
        j = self._clamp(np.floor(t).astype(np.int64), tex.h, tex, "t")
        addr = off + j * tex.pitch + 4 * i
        self._check(addr[:, None] + np.arange(4)[None, :], "texels")
        return np.stack([self.vram[addr + c] for c in range(4)], 1).astype(np.int64)

    def _clamp(self, i, n, tex, axis):
        if self.strict and (i.min() < 0 or i.max() >= n):
            raise IndexError(f"texture fetch outside {tex} on {axis}: {i.min()}..{i.max()}")
        return np.clip(i, 0, n - 1)

    # ---- combiners -------------------------------------------------------------------------------------------
    @staticmethod
    def _field(word, k):
        return (word >> (24 - 8 * k)) & 0xFF

    def _input(self, regs, f, alpha_portion, n):
        src, use, m = f & 0xF, (f >> 4) & 1, MAPI[f >> 5]
        name = REG_NAME.get(src)
        if name not in regs:
            raise NotImplementedError(f"combiner input register {src:#x} ({name}) not modelled/available")
        r = regs[name]
        if alpha_portion:
            v = r[:, 3:4] if use else r[:, 0:1]
        else:
            v = np.repeat(r[:, 3:4], 3, 1) if use else r[:, 0:3]
        return mapping(v, m)

    def _portion(self, regs, inw, outw, alpha_portion, n):
        A, B, C, D = (self._input(regs, self._field(inw, k), alpha_portion, n) for k in range(4))
        cd_out, ab_out, sum_out = outw & 0xF, (outw >> 4) & 0xF, (outw >> 8) & 0xF
        cd_dot, ab_dot, mux = bool(outw & 0x1000), bool(outw & 0x2000), bool(outw & 0x4000)
        bias = bool(outw & 0x8000)
        scale = SCALE_OF[(outw >> 16) & 3]
        if mux:
            raise NotImplementedError("mux")
        ab = A * B
        cd = C * D
        if ab_dot:
            assert not alpha_portion
            ab = np.repeat(ab.sum(1, keepdims=True), 3, 1)
        if cd_dot:
            assert not alpha_portion
            cd = np.repeat(cd.sum(1, keepdims=True), 3, 1)
        if (ab_dot or cd_dot) and sum_out:
            raise ValueError("a dot product with a sum output (the spec forbids it)")

        def fin(s):
            if bias:
                s = s - HALF * O
            return round_scale(s, scale)
        res = []
        if ab_out:
            res.append((ab_out, fin(ab)))
        if cd_out:
            res.append((cd_out, fin(cd)))
        if sum_out:
            res.append((sum_out, fin(ab + cd)))
        return res

    def _stage(self, regs, ia, ic, oa, oc, n):
        rgb = self._portion(regs, ic, oc, False, n)
        al = self._portion(regs, ia, oa, True, n)
        for reg, v in rgb:
            name = REG_NAME[reg]
            regs[name] = regs.get(name, np.zeros((n, 4), np.int64)).copy()
            regs[name][:, 0:3] = v
        for reg, v in al:
            name = REG_NAME[reg]
            regs[name] = regs.get(name, np.zeros((n, 4), np.int64)).copy()
            regs[name][:, 3:4] = v

    def _final(self, regs, f0, f1, n):
        def inp(f, alpha_portion):
            src, use, m = f & 0xF, (f >> 4) & 1, f >> 5
            name = REG_NAME.get(src)
            if name == "ef":
                r = ef
            elif name == "spare0_sec":
                r = regs["spare0"]          # secondary colour = 0
            elif name in regs:
                r = regs[name]
            else:
                raise NotImplementedError(f"final combiner input {name}")
            if alpha_portion:
                v = r[:, 3:4] if use else r[:, 0:1]
            else:
                v = np.repeat(r[:, 3:4], 3, 1) if use else r[:, 0:3]
            v = np.clip(v, 0, O)
            if m == 1:
                return O - v
            if m != 0:
                raise ValueError("final combiner mapping must be unsigned identity/invert")
            return v
        E, F = inp(f1 >> 24 & 0xFF, False), inp(f1 >> 16 & 0xFF, False)
        ef = np.zeros((n, 4), np.int64)
        ef[:, 0:3] = np.floor_divide(2 * E * F + O, 2 * O)
        A, B, C, D = (inp(self._field(f0, k), False) for k in range(4))
        rgb = np.floor_divide(2 * (A * B + (O - A) * C) + O, 2 * O) + D
        G = inp(f1 >> 8 & 0xFF, True)
        out = np.zeros((n, 4), np.int64)
        out[:, 0:3] = np.clip(rgb, 0, O)
        out[:, 3:4] = G
        return out

    def combine(self, words, t0, t1, n):
        ia0, ia1, ic0, ic1, c0, c1, oa0, oa1, oc0, oc1, f0, f1 = words
        const = lambda c: np.tile(np.array([c & 255, c >> 8 & 255, c >> 16 & 255, c >> 24 & 255], np.int64), (n, 1))
        regs = {"zero": np.zeros((n, 4), np.int64), "c0": const(c0), "c1": const(c1)}
        if t0 is not None:
            regs["tex0"] = t0
            sp = np.zeros((n, 4), np.int64)
            sp[:, 3] = t0[:, 3]                 # spare0.alpha starts as texture 0's alpha (spec)
            regs["spare0"] = sp
        if t1 is not None:
            regs["tex1"] = t1
        count = (oc1 >> 27) & 7
        stages = {3: 1, 5: 2}.get(count)
        if stages is None:
            raise ValueError(f"RC_OUT_RGB(1) combiner count field {count}")
        self._stage(regs, ia0, ic0, oa0, oc0, n)
        if stages == 2:
            self._stage(regs, ia1, ic1, oa1, oc1, n)
        return self._final(regs, f0, f1, n)

    # ---- a pass ------------------------------------------------------------------------------------------------
    def run(self, p: Pass, env=None):
        env = env or {}
        tg = p.target
        toff = check_rt_offset(val(tg.offset, env), p.name)
        for tx in p.tex:
            if tx is not None:
                check_tex_offset(val(tx.offset, env), p.name)
                if tx.fmt != "INDEX8":
                    check_tex_pitch(tx.pitch, p.name)
        mask = val(p.mask, env)
        self.stats["passes"] += 1
        self.cur_pass = p.name
        wrote = []
        for q in p.quads:
            x0, y0, x1, y1 = (int(val(v, env)) for v in (q.x0, q.y0, q.x1, q.y1))
            assert 0 <= x0 < x1 <= tg.w and 0 <= y0 < y1 <= tg.h, (p.name, (x0, y0, x1, y1), tg)
            ys, xs = np.mgrid[y0:y1, x0:x1]
            xs, ys = xs.ravel(), ys.ravel()
            n = len(xs)
            dx, dy = xs - x0 + 0.5, ys - y0 + 0.5
            tex = []
            for unit, (tx, mp) in enumerate(zip(p.tex, (q.m0, q.m1))):
                if tx is None:
                    tex.append(None)
                    continue
                mp = mp or ident()
                s, t = mp.at(dx, dy)
                tex.append(self.fetch(tx, np.asarray(s, np.float64), np.asarray(t, np.float64), env))
            out = self.combine(p.words, tex[0], tex[1], n)
            keep = np.ones(n, bool)
            if p.alpha_test is not None:
                func, ref = p.alpha_test
                keep = ALPHA_FUNCS[func](out[:, 3], ref)
            if tg.fmt == "B8":
                addr = toff + ys * tg.pitch + xs
                src = out[:, 0:1]
                chans = [0]
                addrs = addr[:, None]
            else:
                addr = toff + ys * tg.pitch + 4 * xs
                src = out
                chans = [c for c in range(4) if mask >> c & 1]
                addrs = addr[:, None] + np.arange(4)[None, :]
            dst = self.vram[addrs].astype(np.int64)
            if p.blend == "off":
                res = src
            elif p.blend == "add":
                res = np.minimum(dst + src, 255)
            elif p.blend == "max":
                res = np.maximum(dst, src)
            elif p.blend == "min":
                res = np.minimum(dst, src)
            elif p.blend == "rsub":
                res = np.maximum(dst - src, 0)
            else:
                raise ValueError(p.blend)
            res = np.clip(res, 0, 255).astype(np.uint8)
            if tg.fmt == "B8":
                if mask & 1:
                    sel = addrs[keep, 0]
                    self.vram[sel] = res[keep, 0]
                    wrote.append(sel)
            else:
                for c in chans:
                    self.vram[addrs[keep, c]] = res[keep, c]
                    wrote.append(addrs[keep, c])
            if self.cache_check and wrote:          # per quad: a later quad of the same pass reading it is a hazard too
                self._mark(np.concatenate(wrote), p.name)
                wrote = []
            self.stats["quads"] += 1
            self.stats["pixels"] += n

    def run_all(self, passes, env=None):
        for p in passes:
            if getattr(p, "is_barrier", False):
                self.barrier()
                continue
            self.run(p, env)
