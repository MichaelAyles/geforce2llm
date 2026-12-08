"""Nv11Sim: a simulated GeForce2 MX (NV11) behind the same bus calls the host code uses (rd32 / wr32 / burst32 on
BAR0 / BAR1 bus addresses, io_read / io_write, cfg_read): PMC, PFB, PFIFO (DMA pusher, CACHE1, puller, RAMHT),
PGRAPH (celsius 0x96 and the 2D objects), RAMIN through PRAMIN, the CRTC / DAC, VRAM as a byte array.

Execution model. Writing DMA_PUT runs the channel at once, to completion (or until an error stops it), inside the
write; the host then always finds it idle (GET == PUT, REF reached, PGRAPH_STATUS 0). Inside one kick the order of
events is modelled where the card's results depend on it:
  * the pusher runs ahead of the puller, filling CACHE1 (127 of 128 slots usable), and executes JUMPs when it
    parses them (MEASURED: jump trick);
  * a draw's entries (BEGIN_END .. BEGIN_END 0) stay counted in CACHE1 until the draw has landed in VRAM (FITTED to
    the measured 96-NOP threshold: 30 draw entries + REF_CNT + 96 NOPs = 127);
  * draws land (are "drained") when the puller executes REF_CNT (which waits for idle), when CACHE1 is full of
    landed-pending entries, and at the end of the kick; a JUMP target read before that sees the old word;
  * texture reads see a draw's pixels only after a drain or a render-target change (MEASURED: rebind + REF_CNT
    needed between dependent LLM passes; the 200-pass chain that changes RT each pass needs nothing);
  * each texture unit's cache keeps lines until TEX_OFFSET / TEX_FORMAT / TEX_ENABLE of that unit is written
    (palette cache: TEX_PALETTE_OFFSET). MEASURED: stale texels without the rebind. Which of the three methods
    invalidates is ASSUMED (all three).
Errors the card latches are latched here too, with the same registers (nv11.Nv11.check_errors decodes them).
"""
import collections

import numpy as np

import common as C
from common import (BAR0, BAR1, SimUnsupported, HazardPolicy, CACHE1_MAX_FILL)
from celsius import Celsius
from twod import Surf2D, Gdi, Blit
from crtc import Vga

PMC_BOOT_0, PMC_INTR_0, PMC_ENABLE = 0x000000, 0x000100, 0x000200
PFB_CFG0, PFB_CSTATUS = 0x100200, 0x10020C
PFIFO_INTR, PFIFO_RAMHT, PFIFO_CACHES, PFIFO_MODE = 0x002100, 0x002210, 0x002500, 0x002504
CACHE1_PUSH0, CACHE1_PUSH1, CACHE1_STATUS = 0x003200, 0x003204, 0x003214
CACHE1_DMA_PUSH, CACHE1_DMA_STATE, CACHE1_DMA_INSTANCE = 0x003220, 0x003228, 0x00322C
CACHE1_DMA_PUT, CACHE1_DMA_GET, CACHE1_REF = 0x003240, 0x003244, 0x003248
CACHE1_PULL0, CACHE1_GET = 0x003250, 0x003270
PGRAPH_INTR, PGRAPH_NSTATUS, PGRAPH_NSOURCE = 0x400100, 0x400104, 0x400108
PGRAPH_CTX_CACHE = 0x400160
PGRAPH_STATUS, PGRAPH_TRAPPED_ADDR, PGRAPH_TRAPPED_DATA, PGRAPH_FIFO = 0x400700, 0x400704, 0x400708, 0x400720
PCRTC_START = 0x600800
PRAMIN = 0x700000
USER = 0x800000

LINE = 5                     # texture cache line: 32 bytes (ASSUMED granularity; only affects which bytes count
                             # as cached, never the data returned)


class Entry:
    __slots__ = ("subc", "mthd", "data")

    def __init__(self, subc, mthd, data):
        self.subc, self.mthd, self.data = subc, mthd, data


class Nv11Sim:
    def __init__(self, vram_mb=32, hazards=None, mode=0x101, log=None):
        self.vram_size = vram_mb << 20
        self.vram = np.zeros(self.vram_size, np.uint8)
        self.vram32 = self.vram.view(np.uint32)
        self.policy = hazards if isinstance(hazards, HazardPolicy) else HazardPolicy(hazards)
        self.log = log
        self.unverified = set()
        self.unmodelled = collections.Counter()
        self.draw_log = None            # {} to record, per draw generation, the state that drew (diff.py)
        self.vga = Vga()
        if mode:
            self.vga.set_mode(mode)
        # write generations (hazard model)
        self.byte_gen = np.zeros(self.vram_size, np.int32)
        self.word_gen = np.zeros(self.vram_size >> 2, np.int32)
        self.wgen = 1
        self.drained_tex = self.drained_push = 1
        self.last_draw_gen = 0
        nl = self.vram_size >> LINE
        self.cache_epoch = {k: np.zeros(nl, np.int32) for k in ("t0", "t1", "p0", "p1")}
        self.cache_gen = {k: np.zeros(nl, np.int32) for k in ("t0", "t1", "p0", "p1")}
        self.epoch = {k: 1 for k in ("t0", "t1", "p0", "p1")}
        self.stats = collections.Counter()
        self.reset_regs()
        self.reset_pfifo()
        self.reset_pgraph()

    # ================================================================================================ state resets
    def reset_regs(self):
        self.regs = {PMC_BOOT_0: 0x011000A1, PMC_ENABLE: 0x00001111, PFB_CFG0: 0x00000001,
                     PFB_CSTATUS: self.vram_size, PCRTC_START: 0}

    def reset_pfifo(self):
        self.get = self.put = 0
        self.push_ctx = None            # (base, limit) fetched when DMA_INSTANCE was written (MEASURED: cached)
        self.pstate = None              # [subc, mthd, count, ni] of a method being parsed
        self.push_err = 0               # DMA_STATE error code
        self.cache = collections.deque()
        self.held = 0
        self.cache_err = None           # the entry the puller stopped on (CACHE_ERROR)
        self.cache_err_acked = False
        self.pull0_status = 0
        self.ref = 0
        self.subc_engine = [0] * 8
        self.subc_obj = [None] * 8
        self.push_shadow = {}
        self.wc_base = -1
        self.wc = None
        self.pfifo_intr = 0

    def reset_pgraph(self):
        self.objects = {}               # RAMIN instance -> engine object
        self.pgraph_intr = self.nsource = self.nstatus = 0
        self.trapped = (0, 0)
        self.pgraph_blocked = False
        self.ctx_cache = [0] * 8
        self.subc_obj = [None] * 8

    # ================================================================================================ bus
    def note(self, text):
        if self.log:
            self.log(text)

    def rd32(self, addr):
        if BAR1 <= addr < BAR1 + self.vram_size:
            return int(self.vram32[(addr - BAR1) >> 2])
        if BAR0 <= addr < BAR0 + 0x1000000:
            return self.reg_read(addr - BAR0) & 0xFFFFFFFF
        return 0xFFFFFFFF

    def wr32(self, addr, val):
        val &= 0xFFFFFFFF
        if BAR1 <= addr < BAR1 + self.vram_size:
            self.host_vram_write(addr - BAR1, np.array([val], np.uint32))
        elif BAR0 <= addr < BAR0 + 0x1000000:
            self.reg_write(addr - BAR0, val)

    def burst32(self, addr, words):
        words = np.asarray(words, dtype=np.uint64).astype(np.uint32) if not isinstance(words, np.ndarray) \
            else words.astype(np.uint32)
        if BAR1 <= addr < BAR1 + self.vram_size:
            self.host_vram_write(addr - BAR1, words)
        else:
            for i, w in enumerate(words):
                self.wr32(addr + 4 * i, int(w))

    def host_vram_write(self, off, words):
        n = len(words)
        if off & 3:
            raise SimUnsupported("unaligned BAR1 write")
        if off + 4 * n > self.vram_size:
            n = max(0, (self.vram_size - off) // 4)
            words = words[:n]
        self.vram32[off >> 2:(off >> 2) + n] = words
        self.wgen += 1
        self.byte_gen[off:off + 4 * n] = self.wgen
        self.word_gen[off >> 2:(off >> 2) + n] = self.wgen
        self.drained_tex = self.drained_push = self.wgen         # the host writes only between kicks
        if self.wc is not None and (off >> 2) < self.wc_base + len(self.wc) and (off >> 2) + n > self.wc_base:
            self.wc = None
        self.stats["host_vram_dwords"] += n

    def io_write(self, port, val, size=1):
        for k in range(size):
            self.vga.io_write(port + k, (val >> (8 * k)) & 0xFF)

    def io_read(self, port, size=1):
        v = 0
        for k in range(size):
            v |= self.vga.io_read(port + k) << (8 * k)
        return v

    # ================================================================================================ registers
    def reg_read(self, r):
        if PRAMIN <= r < PRAMIN + C.PRAMIN_SIZE:
            return int(self.vram32[(self.ramin_base() + r - PRAMIN) >> 2])
        if r == PMC_INTR_0:
            return (1 << 8 if self.pfifo_intr else 0) | (1 << 12 if self.pgraph_intr else 0)
        if r in (USER + 0x40, CACHE1_DMA_PUT):
            return self.put
        if r in (USER + 0x44, CACHE1_DMA_GET):
            return self.get
        if r in (USER + 0x48, CACHE1_REF):
            if not self.cache and self.get == self.put:
                self.drain("host saw idle")
            return self.ref
        if r == PFIFO_INTR:
            return self.pfifo_intr
        if r == CACHE1_DMA_STATE:
            st = self.push_err << 29
            if self.pstate:
                st |= (self.pstate[1] & 0x1FFC) | (self.pstate[0] << 13) | (self.pstate[2] << 18)
            return st
        if r == CACHE1_STATUS:
            return 0x10 if not self.cache else 0
        if r == CACHE1_PULL0:
            return (self.regs.get(CACHE1_PULL0, 0) & 1) | self.pull0_status
        if r == CACHE1_GET:
            return 0
        if r == 0x003800:
            e = self.cache_err
            return (e.subc << 13 | e.mthd) if e else 0
        if r == 0x003804:
            return self.cache_err.data if self.cache_err else 0
        if r == PGRAPH_INTR:
            return self.pgraph_intr
        if r == PGRAPH_NSOURCE:
            return self.nsource
        if r == PGRAPH_NSTATUS:
            return self.nstatus
        if r == PGRAPH_TRAPPED_ADDR:
            return self.trapped[0]
        if r == PGRAPH_TRAPPED_DATA:
            return self.trapped[1]
        if r == PGRAPH_STATUS:
            busy = bool(self.cache) or self.get != self.put
            if not busy:
                self.drain("host saw idle")
            return 1 if busy else 0
        if PGRAPH_CTX_CACHE <= r < PGRAPH_CTX_CACHE + 0x20:
            return self.ctx_cache[(r - PGRAPH_CTX_CACHE) >> 2]
        return self.regs.get(r, 0)

    def reg_write(self, r, v):
        if PRAMIN <= r < PRAMIN + C.PRAMIN_SIZE:
            a = self.ramin_base() + r - PRAMIN
            self.vram32[a >> 2] = v
            self.wgen += 1
            self.word_gen[a >> 2] = self.wgen
            self.byte_gen[a:a + 4] = self.wgen
            self.drained_tex = self.drained_push = self.wgen
            return
        old = self.regs.get(r, 0)
        self.regs[r] = v
        if r == PMC_ENABLE:
            if old & (1 << 8) and not v & (1 << 8):
                self.reset_pfifo()
            if old & (1 << 12) and not v & (1 << 12):
                self.reset_pgraph()
        elif r in (USER + 0x40, CACHE1_DMA_PUT):
            self.put = v & 0x1FFFFFFC
            if r == USER + 0x40:
                self.run()
        elif r in (USER + 0x44, CACHE1_DMA_GET):
            self.get = v & 0x1FFFFFFC
            self.pstate = None
        elif r == CACHE1_DMA_INSTANCE:
            self.push_ctx = self.read_ctxdma(v & 0xFFFF)            # PFIFO keeps what it fetched here
            self.wc = None
        elif r == CACHE1_DMA_STATE:
            if v == 0:
                self.push_err = 0
                self.pstate = None
        elif r == CACHE1_REF:
            self.ref = v
        elif r == PFIFO_INTR:
            self.pfifo_intr &= ~v
            if v & C.PFIFO_CACHE_ERROR and self.cache_err:
                self.cache_err_acked = True
        elif r == CACHE1_PULL0:
            if v & 1 and self.cache_err and self.cache_err_acked:
                self.cache_err = None                           # nouveau: GET += 4 skips the entry
                self.cache_err_acked = False
                self.pull0_status = 0
                self.run()
        elif r == CACHE1_DMA_PUSH:
            if v & 1 and not old & 1:
                self.run()
        elif r == PGRAPH_INTR:
            self.pgraph_intr &= ~v
            if not self.pgraph_intr:
                self.nsource = self.nstatus = 0
        elif r == PGRAPH_FIFO:
            if v & 1 and self.pgraph_blocked and not self.pgraph_intr:
                self.pgraph_blocked = False
                self.run()
        elif PGRAPH_CTX_CACHE <= r < PGRAPH_CTX_CACHE + 0x20:
            self.ctx_cache[(r - PGRAPH_CTX_CACHE) >> 2] = v

    # ================================================================================================ RAMIN
    def ramin_base(self):
        # ASSUMED: PRAMIN (BAR0 + 0x700000, 1 MB) is the last 1 MB of VRAM, in order (nouveau nv04 instmem).
        return self.vram_size - C.PRAMIN_SIZE

    def ramin32(self, off):
        return int(self.vram32[(self.ramin_base() + off) >> 2])

    def read_ctxdma(self, inst):
        """-> (base, limit, class) of the DMA object at RAMIN instance `inst` (units of 16 bytes)"""
        o = inst << 4
        w0, w1, w2 = self.ramin32(o), self.ramin32(o + 4), self.ramin32(o + 8)
        cls = w0 & 0xFFF
        if not w0 & 0x2000:
            self.unverified.add("ctxdma without PT_PRESENT")
        base = (w2 & 0xFFFFF000) | ((w0 >> 20) & 0xFFF)
        return base, w1, cls

    def ctxdma_range(self, inst, what, need=True):
        if inst is None:
            if need:
                raise SimUnsupported(f"{what} never bound")
            return 0, self.vram_size - 1
        b, lim, _ = self.read_ctxdma(inst)
        return b, lim

    def ramht_lookup(self, handle):
        """-> (engine, instance) or None. nouveau core/ramht.c hash; linear probe inside the search window."""
        cfg = self.regs.get(PFIFO_RAMHT, 0x03000100)
        bits = 9 + ((cfg >> 16) & 3)
        base = ((cfg >> 4) & 0x1F) << 12
        search = {0: 16, 1: 32, 2: 64, 3: 128}[(cfg >> 24) & 3] // 8
        chid = self.regs.get(CACHE1_PUSH1, 0) & 0x1F
        h, x = 0, handle
        while x:
            h ^= x & ((1 << bits) - 1)
            x >>= bits
        h ^= chid << (bits - 4)
        size = 1 << bits
        for k in range(max(search, 1)):
            slot = (h + k) % size
            a = base + 8 * slot
            if self.ramin32(a) == handle:
                ctx = self.ramin32(a + 4)
                if ctx & 0x80000000 and (ctx >> 24) & 0x1F == chid:
                    return (ctx >> 16) & 3, ctx & 0xFFFF
        return None

    def instance_object(self, inst):
        return self.objects.get(inst)

    # ================================================================================================ errors
    def pgraph_error(self, intr, nsource, nstatus, subc, mthd, data, why=""):
        self.pgraph_intr |= intr
        self.nsource |= nsource
        self.nstatus |= nstatus
        self.trapped = ((0 << 20) | (subc << 16) | mthd, data)
        self.pgraph_blocked = True
        self.stats["pgraph_errors"] += 1
        self.last_error = f"PGRAPH {why} (subc {subc} mthd {mthd:#x} data {data:#x})"
        self.note(self.last_error)

    def pgraph_illegal(self, subc, mthd, data):
        self.pgraph_error(C.INTR_ERROR, C.NS_ILLEGAL_MTHD, 0, subc, mthd, data, "ILLEGAL_MTHD")

    def unmodelled_method(self, cls, mthd, data):
        self.unmodelled[(cls, mthd)] += 1

    # ================================================================================================ hazard model
    def begin_draw(self):
        self.wgen += 1
        self.last_draw_gen = self.wgen
        self.stats["draw_prims"] += 1
        return self.wgen

    def drain(self, why=""):
        self.drained_tex = self.drained_push = self.wgen
        self.held = 0
        if self.push_shadow:
            self.push_shadow.clear()

    def drain_tex(self, why=""):
        self.drained_tex = self.wgen

    def note_write(self, addr, cpp, gen):
        """called by the engines BEFORE they write the pixels at byte addresses addr (cpp bytes each)"""
        if self.push_ctx is not None and len(addr):
            lo, hi = self.push_ctx[0], self.push_ctx[0] + self.push_ctx[1] + 1
            if addr.max() >= lo and addr.min() < hi:
                w = np.unique(addr[(addr >= lo) & (addr < hi)] >> 2)
                for x in w.tolist():
                    self.push_shadow.setdefault(x, int(self.vram32[x]))
                self.wc = None
        for c in range(cpp):
            self.byte_gen[addr + c] = gen
        self.word_gen[addr >> 2] = gen

    def tex_invalidate(self, unit, palette=False):
        self.epoch[("p" if palette else "t") + str(unit)] += 1

    def check_fetch(self, unit, reads, gen, tex):
        for k, (addr, nb) in enumerate(reads):
            if nb == 4:
                g = self.word_gen[addr >> 2]
            elif nb == 1:
                g = self.byte_gen[addr]
            else:
                g = np.maximum(self.byte_gen[addr], self.byte_gen[addr + 1])
            if (g > self.drained_tex).any():
                bad = np.nonzero(g > self.drained_tex)[0]
                self.policy.hit("texture-read-before-drain",
                                f"unit {unit} ({tex.name} at {tex.base:#x}) reads {len(bad)} texels rendered since "
                                f"the last REF_CNT / render-target change, e.g. byte {int(addr[bad[0]]):#x}; the "
                                f"card returns old data here (needs REF_CNT between the passes)",
                                dict(unit=unit, addr=int(addr[bad[0]])))
            key = ("p" if k == 1 else "t") + str(unit)
            lines = addr >> LINE
            ce, cg = self.cache_epoch[key], self.cache_gen[key]
            ep = self.epoch[key]
            cached = ce[lines] == ep
            if cached.any():
                stale = cached & (g > cg[lines])
                if stale.any():
                    i = int(np.nonzero(stale)[0][0])
                    self.policy.hit("stale-texture-cache",
                                    f"unit {unit} ({'palette' if k == 1 else tex.name} at {tex.base:#x}) reads "
                                    f"{int(stale.sum())} texels whose bytes changed after this unit cached them, "
                                    f"e.g. byte {int(addr[i]):#x}, with no TEX_OFFSET/FORMAT/ENABLE"
                                    f"{'/PALETTE_OFFSET' if k == 1 else ''} rewrite in between (rebind needed)",
                                    dict(unit=unit, addr=int(addr[i])))
                    cg[lines[stale]] = gen
                new = lines[~cached]
            else:
                new = lines
            ce[new] = ep
            cg[new] = gen

    # ================================================================================================ PFIFO
    def channel_enabled(self):
        r = self.regs
        return (r.get(PFIFO_CACHES, 0) & 1 and r.get(CACHE1_PUSH0, 0) & 1 and r.get(CACHE1_DMA_PUSH, 0) & 1 and
                r.get(CACHE1_PUSH1, 0) & 0x100 and r.get(PFIFO_MODE, 0) & 1 and r.get(PMC_ENABLE, 0) & 0x1100 == 0x1100
                and self.push_ctx is not None)

    def push_word(self, get):
        base, limit = self.push_ctx[0], self.push_ctx[1]
        if get > limit:
            return None
        a = (base + get) >> 2
        if self.push_shadow and a in self.push_shadow:
            fresh = int(self.vram32[a])
            old = self.push_shadow[a]
            if old != fresh and self.policy.hit(
                    "pusher-read-before-draw-landed",
                    f"the DMA pusher fetched the word at push offset {get:#x} (VRAM {4 * a:#x}) before the draw that "
                    f"writes it had landed: it parses {old:#010x}, the draw writes {fresh:#010x}. Needs REF_CNT "
                    f"followed by enough NOP entries to fill CACHE1 (127) before the JUMP",
                    dict(offset=get, old=old, new=fresh)):
                return old
            return fresh
        wb = self.wc_base
        if self.wc is None or not (wb <= a < wb + len(self.wc)):
            self.wc_base = a
            self.wc = self.vram32[a:a + 1024].tolist()
            wb = a
        return self.wc[a - wb]

    def fill(self):
        """the DMA pusher: parse words into CACHE1 while there is room (CACHE1_MAX_FILL entries, counting
        draw entries that have not landed yet)"""
        if not self.channel_enabled() or self.push_err:
            return
        cache = self.cache
        while self.get != self.put and len(cache) + self.held < CACHE1_MAX_FILL:
            w = self.push_word(self.get)
            if w is None:
                return self.push_error(C.DMA_ERR_MEM_FAULT)
            ps = self.pstate
            if ps:
                cache.append(Entry(ps[0], ps[1], w))
                self.get += 4
                ps[2] -= 1
                if not ps[3]:
                    ps[1] += 4
                if ps[2] == 0:
                    self.pstate = None
                continue
            if w & 0xE0000003 == 0x20000000:                 # JUMP (NV04 "old" jump)
                self.get = w & 0x1FFFFFFC
                self.stats["jumps"] += 1
                continue
            if w & 3 == 2 or w == 0x00020000:
                # CALL / RETURN exist from NV1A on (envytools dma-pusher.rst); NV11 is older: ASSUMED invalid
                return self.push_error(C.DMA_ERR_INVALID_CMD)
            if w & 3 or (w >> 29) not in (0, 2):
                return self.push_error(C.DMA_ERR_INVALID_CMD)
            self.get += 4
            count = (w >> 18) & 0x7FF
            if count:
                self.pstate = [(w >> 13) & 7, w & 0x1FFC, count, bool(w & 0x40000000)]

    def push_error(self, code):
        self.push_err = code
        self.pfifo_intr |= C.PFIFO_DMA_PUSHER
        self.stats["dma_pusher_errors"] += 1
        self.last_error = f"DMA_PUSHER error {code} at GET {self.get:#x}"
        self.note(self.last_error)

    def run(self):
        """run the channel until it is idle or stopped by an error"""
        cache = self.cache
        while True:
            self.fill()
            if self.pgraph_blocked or self.cache_err:
                return
            if not cache:
                if self.get == self.put or self.push_err or not self.channel_enabled():
                    self.drain("idle")
                    return
                if len(cache) + self.held >= CACHE1_MAX_FILL:
                    self.drain("CACHE1 full of draws in flight")
                    continue
                return
            e = cache[0]
            if e.mthd == 0x50 and self.last_draw_gen > self.drained_push:
                # REF_CNT: the puller waits for the engine; the pusher has had its chance to run ahead (fill above)
                self.drain("REF_CNT")
            cache.popleft()
            self.execute(e)

    def execute(self, e):
        self.stats["methods"] += 1
        subc, mthd, data = e.subc, e.mthd, e.data
        if mthd == 0:
            r = self.ramht_lookup(data)
            if r is None:
                return self.cache_error(e, 0x10)
            eng, inst = r
            self.subc_engine[subc] = eng
            if eng == 1:
                self.bind(subc, inst, data)
            return
        if mthd < 0x100:
            if mthd == 0x50:
                self.ref = data
            else:
                self.unmodelled_method(-1, mthd, data)
            return
        if self.subc_engine[subc] != 1:
            return self.cache_error(e, 0x100)
        if 0x180 <= mthd < 0x200:
            r = self.ramht_lookup(data)
            if r is None:
                return self.cache_error(e, 0x10)
            data = r[1]
        obj = self.subc_obj[subc]
        if obj is None:
            return self.pgraph_error(C.INTR_ERROR, C.NS_ILLEGAL_MTHD, 0, subc, mthd, data, "no object bound")
        obj.method(subc, mthd, data)
        if isinstance(obj, Celsius) and (obj.prim or mthd == 0xDFC):
            if self.last_draw_gen > self.drained_push or obj.prim:
                self.held += 1

    def cache_error(self, e, why):
        self.cache_err = e
        self.cache_err_acked = False
        self.pull0_status = why
        self.pfifo_intr |= C.PFIFO_CACHE_ERROR
        self.stats["cache_errors"] += 1
        self.last_error = f"CACHE_ERROR {'HASH_FAILED' if why == 0x10 else 'DEVICE_SOFTWARE'} subc {e.subc} " \
                          f"mthd {e.mthd:#x} data {e.data:#x}"
        self.note(self.last_error)

    def bind(self, subc, inst, handle):
        cls = self.ramin32(inst << 4) & 0xFFF
        obj = self.objects.get(inst)
        if obj is None:
            if cls not in C.CLASSES_ON_NV11:
                return self.pgraph_error(C.INTR_MISSING_HW, 0, 0, subc, 0, handle,
                                         f"MISSING_HW: class {cls:#x} does not exist on NV11")
            if cls == 0x96:
                obj = Celsius(self)
            elif cls == 0x62:
                obj = Surf2D(self)
            elif cls == 0x4A:
                obj = Gdi(self)
            elif cls in (0x5F, 0x9F):
                obj = Blit(self, cls)
            else:
                raise SimUnsupported(f"class {cls:#x} exists on NV11 but is not modelled")
            self.objects[inst] = obj
        self.subc_obj[subc] = obj
        self.ctx_cache[subc] = cls

    # ================================================================================================ conveniences
    def celsius(self):
        for o in self.objects.values():
            if isinstance(o, Celsius):
                return o
        return None

    def frame(self):
        """the picture the CRTC is scanning out now, (h, w, 3) RGB"""
        return self.vga.frame(self.vram, self.regs.get(PCRTC_START, 0))

    def read_bytes(self, off, n):
        return self.vram[off:off + n].copy()

    def summary(self):
        s = dict(self.stats)
        s["hazards"] = len(self.policy.events)
        s["unverified"] = sorted(self.unverified)
        s["unmodelled_methods"] = {f"{c:#x}:{m:#x}": n for (c, m), n in self.unmodelled.items()}
        return s
