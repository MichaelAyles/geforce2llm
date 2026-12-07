"""Nv11Card: emits Passes as celsius (class 0x96) methods through nv11.py, with the same interface as SimCard.

  * State is emitted only when it differs from the previous pass (render target, each texture unit's fields,
    the two 6-word combiner groups, blend, colour mask, alpha test). Slot-carrying fields are always emitted
    (their dwords get patched in resident streams).
  * Quads: one BEGIN_END(QUADS) per pass with every quad of the pass; per vertex TX0_2F / TX1_2F (only for
    enabled units) and POS_3F, as nv11.Nv11.draw_quad does. INDEX8 coordinates are normalised (s / w).
  * No fence per pass. `barrier()` is the single place that decides what goes between a pass that writes a
    surface and a later pass that reads it (hardware test M10: 200 dependent passes need nothing, so the default
    mode is "none"); it is only called when a pass reads bytes written since the last barrier.
  * Three ways to run a token:
      stream    re-emit the token's methods into nv11's ring, fence, wait, read the token id (works today)
      resident  build each Tp variant's stream once in VRAM; per token patch the slot dwords (a few dozen),
                JUMP into it from the ring and back, fence, wait, read (needs the push ctxdma to cover the
                resident area: Nv11.extend_push_dma; untested on hardware)
      dry       count dwords and state changes, touch nothing
"""
import struct

import nv11
from passes import Slot, val, color_mask_word, Map, check_tex_offset, check_rt_offset, check_tex_pitch

S, M = nv11.SUBC_3D, nv11.C3D
BLEND_EQ = {"add": 0x8006, "min": 0x8007, "max": 0x8008, "sub": 0x800A, "rsub": 0x800B}


def f32(x):
    return struct.unpack("<I", struct.pack("<f", float(x)))[0]


class SlotWord:
    """a method data word computed from a Slot at run time"""

    def __init__(self, slot, enc):
        self.slot, self.enc = slot, enc

    def resolve(self, env):
        return self.enc(self.slot(env)) & 0xFFFFFFFF


def word(v, enc=lambda x: int(x)):
    return SlotWord(v, enc) if isinstance(v, Slot) else enc(v) & 0xFFFFFFFF


UNKNOWN = object()


class Emitter:
    """Turns Passes into (method, [data words]) lists, keeping the state cache."""

    def __init__(self, barrier_mode="none"):
        self.barrier_mode = barrier_mode
        self.ref_value = lambda: 0       # Nv11Card: the gpu's current REF, so a barrier's REF write leaves sync() valid
        self.reset_state()

    def reset_state(self):
        """forget what the card holds: the next pass emits every piece of state"""
        self.rt = UNKNOWN
        self.tex = [UNKNOWN, UNKNOWN]
        self.rc_in = UNKNOWN
        self.rc_out = UNKNOWN
        self.blend = UNKNOWN
        self.mask = UNKNOWN
        self.atest = UNKNOWN
        self.dirty = []            # byte intervals written since the last barrier
        self.stats = dict(passes=0, barriers=0, state=0, quads=0)

    # ---- hazards ------------------------------------------------------------------------------------------------
    @staticmethod
    def _rect_interval(off, pitch, x0, y0, x1, y1, cpp):
        return (off + y0 * pitch + x0 * cpp, off + (y1 - 1) * pitch + x1 * cpp)

    def _reads(self, p, env):
        out = []
        for unit, t in enumerate(p.tex):
            if t is None:
                continue
            off = val(t.offset, env)
            for q in p.quads:
                mp = (q.m0, q.m1)[unit] or Map()
                x0, y0, x1, y1 = (val(v, env) for v in (q.x0, q.y0, q.x1, q.y1))
                corners = [mp.at(dx, dy) for dx in (0, x1 - x0) for dy in (0, y1 - y0)]
                ss = [c[0] for c in corners]
                ts = [c[1] for c in corners]
                cpp = 1 if t.fmt == "INDEX8" else 4
                si0, si1 = max(int(min(ss)), 0), min(int(max(ss)) + 1, t.w)
                ti0, ti1 = max(int(min(ts)), 0), min(int(max(ts)) + 1, t.h)
                out.append(self._rect_interval(off, t.pitch if t.fmt != "INDEX8" else t.w, si0, ti0, si1, ti1, cpp))
        return out

    def _writes(self, p, env):
        tg = p.target
        off = val(tg.offset, env)
        cpp = 1 if tg.fmt == "B8" else 4
        return [self._rect_interval(off, tg.pitch, *(val(v, env) for v in (q.x0, q.y0, q.x1, q.y1)), cpp)
                for q in p.quads]

    def barrier(self):
        """What separates a render from a later texture read of the same bytes. Tunable on hardware:
          none   nothing (measured: 200 dependent passes ping-ponging give the right answer)
          nop    a NOP method (lets the puller see a method boundary; cheap)
          ref    REF_CNT (0x50): the puller waits for the engine to go idle before it writes REF
                 (envytools fifo/puller.rst) -- a full serialisation, the strongest option without a fence
                 round trip to the host. NV1x celsius has no texture-cache invalidate method in nouveau's
                 rnndb (nv10_3d.xml) or Mesa nouveau_vieux; render-to-texture there relies on the engine
                 draining in order."""
        self.stats["barriers"] += 1
        if self.barrier_mode in ("rebind", "rebind+ref", "rebind+nop"):
            # measured (bisect pos 0, pass 6): with the working set bound as one texture for many passes, a texel
            # cached before a pass wrote it is read stale (0s). Forget the texture state so the next pass re-sends
            # TEX_OFFSET/FORMAT/... for both units, which is what invalidates the texture cache.
            self.tex = [UNKNOWN, UNKNOWN]
            if self.barrier_mode == "rebind+ref":
                return [(nv11.M_REF_CNT, [self.ref_value()])]
            if self.barrier_mode == "rebind+nop":
                return [(nv11.M_NOP, [0])]
            return []
        if self.barrier_mode == "nop":
            return [(nv11.M_NOP, [0])]
        if self.barrier_mode == "ref":
            return [(nv11.M_REF_CNT, [self.ref_value()])]
        return []

    # ---- emission ------------------------------------------------------------------------------------------------
    def methods(self, p, env=None, resident=False):
        """-> list of (method, [words or SlotWord]) for one pass. env is used only for hazard tracking."""
        env = env or {}
        out = []
        st = self.stats
        st["passes"] += 1
        if self.barrier_mode != "none":
            rd = self._reads(p, env)
            if any(a < d1 and d0 < b for a, b in rd for d0, d1 in self.dirty):
                out += self.barrier()
                self.dirty = []
        # render target (nv11.Nv11.set_render_target)
        tg = p.target
        key = (tg.offset if isinstance(tg.offset, Slot) else tg.offset, tg.pitch, tg.w, tg.h, tg.fmt)
        if key != self.rt or isinstance(tg.offset, Slot):
            out += [(nv11.M_NOP, [0])] * 6
            out.append((M["RT_FORMAT"], [nv11.RT_TYPE_LINEAR | nv11.RT_COLOR[tg.fmt], (tg.pitch << 16) | tg.pitch,
                                         word(tg.offset, lambda x, nm=p.name: check_rt_offset(int(x), nm))]))
            out.append((M["RT_HORIZ"], [(tg.w << 16), (tg.h << 16)]))
            out.append((M["VIEWPORT_CLIP_HORIZ"], [((tg.w - 1) << 16) | 0x08000800]))
            out.append((M["VIEWPORT_CLIP_VERT"], [((tg.h - 1) << 16) | 0x08000800]))
            self.rt = key
            st["state"] += 1
        # textures (nv11.Nv11.set_texture), field by field
        for unit, t in enumerate(p.tex):
            cur = self.tex[unit]
            if t is None:
                if cur is not None:              # (also when UNKNOWN)
                    out.append((M["TEX_ENABLE"] + 4 * unit, [0]))
                    self.tex[unit] = None
                continue
            code, cpp, rect = nv11.TEX_FMT[t.fmt]
            lw, lh = max(t.w - 1, 0).bit_length(), max(t.h - 1, 0).bit_length()
            tf = (0x3 << 28) | (0x3 << 24) | (lh << 20) | (lw << 16) | (1 << 12) | (5 << 4) | code | 0x1
            fields = dict(offset=t.offset, fmt=tf,
                          pitch=(t.pitch << 16) if rect else None,
                          size=((((t.w + 1) & ~1) << 16) | t.h) if rect else None,
                          palette=t.palette)
            if cur is UNKNOWN:
                cur = None
            c = cur or {}
            if isinstance(t.offset, Slot) or c.get("offset") != t.offset:
                out.append((M["TEX_OFFSET"] + 4 * unit,
                            [word(t.offset, lambda x, nm=p.name: check_tex_offset(int(x), nm))]))
            if c.get("fmt") != tf:
                out.append((M["TEX_FORMAT"] + 4 * unit, [tf]))
            if rect:
                check_tex_pitch(t.pitch, p.name)
            if rect and c.get("pitch") != fields["pitch"]:
                out.append((M["TEX_NPOT_PITCH"] + 4 * unit, [fields["pitch"]]))
            if rect and c.get("size") != fields["size"]:
                out.append((M["TEX_NPOT_SIZE"] + 4 * unit, [fields["size"]]))
            if t.palette is not None and c.get("palette") != t.palette:
                out.append((M["TEX_PALETTE_OFFSET"] + 4 * unit, [t.palette]))
            if cur is None:
                out.append((M["TEX_FILTER"] + 4 * unit, [0x11000000]))          # NEAREST
                out.append((M["TEX_MATRIX_ENABLE"] + 4 * unit, [0]))
                out.append((M["TEX_ENABLE"] + 4 * unit, [0x40000000]))
            if isinstance(t.offset, Slot):
                fields["offset"] = None
            nf = dict(c)
            nf.update({k: v for k, v in fields.items() if v is not None or k == "offset"})
            self.tex[unit] = nf
        # combiners: two groups of six consecutive methods
        w = p.words
        if w[:6] != self.rc_in:
            out.append((M["RC_IN_ALPHA"], list(w[:6])))
            self.rc_in = w[:6]
            st["state"] += 1
        if w[6:] != self.rc_out:
            out.append((M["RC_OUT_ALPHA"], list(w[6:])))
            self.rc_out = w[6:]
            st["state"] += 1
        # blend
        if p.blend != self.blend:
            if p.blend == "off":
                out.append((M["BLEND_FUNC_ENABLE"], [0]))
            else:
                if self.blend is UNKNOWN or self.blend == "off":
                    out.append((M["BLEND_FUNC_SRC"], [1, 1]))
                out.append((M["BLEND_EQUATION"], [BLEND_EQ[p.blend]]))
                if self.blend is UNKNOWN or self.blend == "off":
                    out.append((M["BLEND_FUNC_ENABLE"], [1]))
            self.blend = p.blend
        # colour mask
        if isinstance(p.mask, Slot) or p.mask != self.mask:
            out.append((M["COLOR_MASK"], [word(p.mask, color_mask_word)]))
            self.mask = None if isinstance(p.mask, Slot) else p.mask
        # alpha test
        if p.alpha_test != self.atest:
            if p.alpha_test is None:
                out.append((M["ALPHA_FUNC_ENABLE"], [0]))
            else:
                out.append((M["ALPHA_FUNC_FUNC"], list(p.alpha_test)))
                if self.atest is None or self.atest is UNKNOWN:
                    out.append((M["ALPHA_FUNC_ENABLE"], [1]))
            self.atest = p.alpha_test
        # quads
        out.append((M["VERTEX_BEGIN_END"], [nv11.PRIM_QUADS]))
        for q in p.quads:
            st["quads"] += 1
            for cx, cy in (("x0", "y0"), ("x1", "y0"), ("x1", "y1"), ("x0", "y1")):
                X, Y = getattr(q, cx), getattr(q, cy)
                for unit, (t, mp) in enumerate(zip(p.tex, (q.m0, q.m1))):
                    if t is None:
                        continue
                    mp = mp or Map()
                    out.append((M["VERTEX_TX0_2F"] if unit == 0 else M["VERTEX_TX1_2F"],
                                self._tc(t, mp, q, X, Y, env)))
                out.append((M["VERTEX_POS_3F"], [word(X, f32), word(Y, f32), 0]))
        out.append((M["VERTEX_BEGIN_END"], [0]))
        if self.barrier_mode != "none":
            self.dirty += self._writes(p, env)
        return out

    @staticmethod
    def _tc(t, mp, q, X, Y, env):
        """texture coordinates at a vertex. Maps are relative to the quad corner and quads only move by whole
        Slots (their size is fixed), so the texcoords never depend on the token."""
        dx = val(X, env) - val(q.x0, env)
        dy = val(Y, env) - val(q.y0, env)
        s, tt = mp.at(dx, dy)
        if t.fmt == "INDEX8":
            s, tt = s / t.w, tt / t.h
        return [f32(s), f32(tt)]


def count_words(meths):
    return sum(1 + len(d) for _, d in meths)


class Nv11Card:
    """Same interface as SimCard (upload, run_all, read32, read_bytes) over a live nv11.Nv11."""

    def __init__(self, gpu, barrier="none", mode="stream", log=None):
        self.gpu = gpu
        self.em = Emitter(barrier)
        self.em.ref_value = lambda: gpu.ref
        self.mode = mode
        self.log = log or (lambda s: None)
        self.resident = {}
        self.dwords = 0

    def upload(self, uploads, chunk=4096):
        from passes import Upload
        if isinstance(uploads, Upload):
            uploads = [uploads]
        for u in uploads:
            data = bytes(u.data) + bytes(-len(u.data) % 4)
            assert u.offset % 4 == 0
            words = struct.unpack(f"<{len(data) // 4}I", data)
            for i in range(0, len(words), chunk):
                self.gpu.fb_write(u.offset + 4 * i, words[i:i + chunk])

    def read32(self, off):
        return self.gpu.fb_read(off)[0]

    def read_bytes(self, off, n):
        import numpy as np
        a = off & ~3
        words = self.gpu.fb_read(a, (off + n - a + 3) // 4)
        b = b"".join(w.to_bytes(4, "little") for w in words)
        return np.frombuffer(b[off - a:off - a + n], np.uint8).copy()

    def begin_program(self):
        """after init_3d: make the emitter's state cache match the card (unknown -> emit everything once)"""
        self.em.reset_state()

    def run_all(self, passes, env):
        """stream mode: emit, fence, kick, wait"""
        g = self.gpu
        n = 0
        for p in passes:
            for m, data in self.em.methods(p, env):
                d = [x.resolve(env) if isinstance(x, SlotWord) else x for x in data]
                g.mthd(S, m, *d)
                n += 1 + len(d)
        self.dwords = n
        g.sync()


class ResidentNv11Card(Nv11Card):
    """Each Tp variant's command stream is written once into VRAM (inside the push ctxdma, above the ring); a
    token patches its slot dwords, JUMPs there from the ring, and the segment JUMPs back.
    Needs gpu.extend_push_dma(SEG_END - PUSH_VRAM) after bring_up. Untested on hardware."""
    SEG_BASE = nv11.PUSH_VRAM + 0x100000          # 0x900000 (nv11.py's test-render area, unused here)
    SEG_END = 0x00C00000                          # the working set starts here

    def __init__(self, gpu, barrier="none", log=None, seg_base=None, seg_end=None):
        super().__init__(gpu, barrier, "resident", log)
        if seg_base is not None:
            self.SEG_BASE = seg_base
        if seg_end is not None:
            self.SEG_END = seg_end
        self.next_seg = self.SEG_BASE

    def build(self, key, passes, env, lead_barrier=False):
        """lay out a segment: -> dict(start, words, patches=[(dword index, SlotWord)], ret index).
        lead_barrier: start with REF_CNT (the barrier) -- for pieces entered after arbitrary other pieces"""
        self.em.reset_state()
        words, patches = [], []
        if lead_barrier:
            words += [(1 << 18) | (S << 13) | nv11.M_REF_CNT, self.em.ref_value()]
        for p in passes:
            for m, data in self.em.methods(p, env):
                words.append((len(data) << 18) | (S << 13) | m)
                for x in data:
                    if isinstance(x, SlotWord):
                        patches.append((len(words), x))
                        words.append(x.resolve(env))
                    else:
                        words.append(x)
        ret = len(words)
        words.append(0x20000000)                  # JUMP back: patched per token
        start = self.next_seg
        self.next_seg += 4 * len(words) + 64 & ~63
        assert self.next_seg <= self.SEG_END, "resident segments overflow"
        self.gpu.fb_write(start, words)
        seg = dict(start=start, words=words, patches=patches, ret=ret)
        self.resident[key] = seg
        self.em.reset_state()
        return seg

    def run_all(self, passes, env, key=None):
        g = self.gpu
        seg = self.resident.get(key) or self.build(key, passes, env)
        for i, sw in seg["patches"]:               # the token-dependent dwords
            v = sw.resolve(env)
            if seg["words"][i] != v:
                g.fb_write(seg["start"] + 4 * i, [v])
                seg["words"][i] = v
        if g.cur + 8 > nv11.PUSH_SIZE // 4:
            g._wrap()
        g.pending.append(0x20000000 | (seg["start"] - nv11.PUSH_VRAM))
        g.cur += 1
        back = 0x20000000 | (4 * g.cur)
        g.fb_write(seg["start"] + 4 * seg["ret"], [back])
        g.sync()                                   # REF_CNT after the return point; kick; wait
        self.dwords = len(seg["patches"]) + 2


class PiecedNv11Card(ResidentNv11Card):
    """Resident pieces: a token is a chain of segments (e.g. compiler_mz's common pieces shared by every Tp and the
    per-Tp attention pieces), each starting with a barrier and the full state, each ending with a JUMP to the next
    one (patched only when the chain changes)."""

    def run_pieces(self, pieces, env):
        g = self.gpu
        segs = [self.resident.get(k) or self.build(k, p, env, lead_barrier=True) for k, p in pieces]
        n = 0
        for seg in segs:
            for i, sw in seg["patches"]:
                v = sw.resolve(env)
                if seg["words"][i] != v:
                    g.fb_write(seg["start"] + 4 * i, [v])
                    seg["words"][i] = v
                    n += 1
        for a, b in zip(segs, segs[1:]):
            want = 0x20000000 | (b["start"] - nv11.PUSH_VRAM)
            if a["words"][a["ret"]] != want:
                g.fb_write(a["start"] + 4 * a["ret"], [want])
                a["words"][a["ret"]] = want
                n += 1
        if g.cur + 8 > nv11.PUSH_SIZE // 4:
            g._wrap()
        g.pending.append(0x20000000 | (segs[0]["start"] - nv11.PUSH_VRAM))
        g.cur += 1
        last = segs[-1]
        back = 0x20000000 | (4 * g.cur)
        g.fb_write(last["start"] + 4 * last["ret"], [back])
        last["words"][last["ret"]] = back
        g.sync()
        self.dwords = n + 2

    def used(self):
        return self.next_seg - self.SEG_BASE


class DryCard:
    """Counts what Nv11Card would send for a pass list: dwords, state changes, barriers, quads."""

    def __init__(self, barrier="none"):
        self.em = Emitter(barrier)

    def count(self, passes, env):
        n = 0
        slots = 0
        for p in passes:
            meths = self.em.methods(p, env)
            n += count_words(meths)
            slots += sum(isinstance(x, SlotWord) for _, d in meths for x in d)
        return dict(dwords=n, slot_dwords=slots, **self.em.stats)
