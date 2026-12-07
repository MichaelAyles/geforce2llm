#!/usr/bin/env python3
"""Drive the GeForce2 MX (NV11, 10DE:0110) 3D engine with no driver: PFIFO + PGRAPH bring-up, one DMA channel
with its pushbuffer in VRAM, the celsius 3D object (class 0x96) and the NV04-style 2D objects, all by 32-bit
MMIO from the host link. See NV11_3D_BRINGUP.md (same directory) for the register-level walk-through and the
sources every value comes from.

  nv11.py                    dry run of the self test: prints every register access and decodes every
                             pushbuffer command (no hardware touched; this is the default)
  nv11.py --dry-run -o FILE  the same, written to FILE
  nv11.py --teensy           run the self test on the card through the Teensy link (host/teensy.py)
  nv11.py --jtag             the same over JTAG (host/agp.py; slow)
  nv11.py --teensy --stage N stop after stage N (1 status reads, 2 engines+channel, 3 2D fill, 4 3D clear,
                             5 textured quad, 6 additive blend, 7 DOT3)

Precondition on hardware: the card is POSTed (post.py / teensy_post.py) and BAR0 = 0xE0000000, BAR1 = 0xD0000000
(agp.py setup). The self test resets PFIFO and PGRAPH (PMC_ENABLE bits 8 and 12) only; scanout keeps running.

The card object only needs rd32(addr) / wr32(addr, val) on absolute bus addresses (agp.Agp, teensy.TeensyAgp);
burst32(addr, words) is used for VRAM writes when present.
"""
import argparse
import struct
import sys
import time
from pathlib import Path

BAR0 = 0xE0000000          # registers (agp.py BAR0_BASE)
BAR1 = 0xD0000000          # VRAM, linear (agp.py BAR1_BASE)

# --------------------------------------------------------------------------------------------------------------
# Register map (BAR0 offsets). Names follow nouveau (nvkm/engine/gr/regs.h, nvkm/engine/fifo/regsnv04.h).
# --------------------------------------------------------------------------------------------------------------
PMC_BOOT_0 = 0x000000
PMC_INTR_0 = 0x000100
PMC_INTR_EN_0 = 0x000140
PMC_ENABLE = 0x000200
PMC_ENABLE_PFIFO = 1 << 8           # nvkm/subdev/mc/nv04.c nv04_mc_reset[]
PMC_ENABLE_PGRAPH = 1 << 12

PFB_CFG0 = 0x100200
PFB_CFG1 = 0x100204
PFB_CSTATUS = 0x10020C              # VRAM size, nvkm/subdev/fb/ramnv10.c
PFB_TILE = lambda i: 0x100240 + 16 * i      # nvkm/subdev/fb/nv10.c nv10_fb_tile_prog
PFB_TLIMIT = lambda i: 0x100244 + 16 * i
PFB_TSIZE = lambda i: 0x100248 + 16 * i

PFIFO_DELAY_0 = 0x002040
PFIFO_DMA_TIMESLICE = 0x002044
PFIFO_INTR_0 = 0x002100
PFIFO_INTR_EN_0 = 0x002140
PFIFO_RAMHT = 0x002210
PFIFO_RAMFC = 0x002214
PFIFO_RAMRO = 0x002218
PFIFO_RUNOUT_STATUS = 0x002400
PFIFO_CACHES = 0x002500
PFIFO_MODE = 0x002504
PFIFO_DMA = 0x002508
PFIFO_SIZE = 0x00250C
PFIFO_CACHE0_PUSH0 = 0x003000
PFIFO_CACHE0_PULL0 = 0x003050
PFIFO_CACHE0_PULL1 = 0x003054
PFIFO_CACHE1_PUSH0 = 0x003200
PFIFO_CACHE1_PUSH1 = 0x003204
PFIFO_CACHE1_PUT = 0x003210
PFIFO_CACHE1_STATUS = 0x003214
PFIFO_CACHE1_DMA_PUSH = 0x003220
PFIFO_CACHE1_DMA_FETCH = 0x003224
PFIFO_CACHE1_DMA_STATE = 0x003228
PFIFO_CACHE1_DMA_INSTANCE = 0x00322C
PFIFO_CACHE1_DMA_CTL = 0x003230
PFIFO_CACHE1_DMA_PUT = 0x003240
PFIFO_CACHE1_DMA_GET = 0x003244
PFIFO_CACHE1_REF_CNT = 0x003248
PFIFO_CACHE1_PULL0 = 0x003250
PFIFO_CACHE1_PULL1 = 0x003254
PFIFO_CACHE1_HASH = 0x003258
PFIFO_CACHE1_GET = 0x003270
PFIFO_CACHE1_ENGINE = 0x003280
PFIFO_CACHE1_METHOD = lambda i: 0x003800 + 8 * i
PFIFO_CACHE1_DATA = lambda i: 0x003804 + 8 * i

PGRAPH_DEBUG_0 = 0x400080
PGRAPH_DEBUG_1 = 0x400084
PGRAPH_DEBUG_2 = 0x400088
PGRAPH_DEBUG_3 = 0x40008C
PGRAPH_DEBUG_4 = 0x400090
PGRAPH_INTR = 0x400100
PGRAPH_NSTATUS = 0x400104
PGRAPH_NSOURCE = 0x400108
PGRAPH_INTR_EN = 0x400140
PGRAPH_CTX_CONTROL = 0x400144
PGRAPH_CTX_USER = 0x400148
PGRAPH_CTX_SWITCH = lambda i: 0x40014C + 4 * i
PGRAPH_CTX_CACHE = lambda i, j: 0x400160 + 4 * i + 0x20 * j
PGRAPH_STATUS = 0x400700
PGRAPH_TRAPPED_ADDR = 0x400704
PGRAPH_TRAPPED_DATA = 0x400708
PGRAPH_TRAPPED_DATA_HIGH = 0x40070C
PGRAPH_SURFACE = 0x400710
PGRAPH_STATE = 0x400714
PGRAPH_FIFO = 0x400720
PGRAPH_FFINTFC_ST2 = 0x400764
PGRAPH_TILE = lambda i: 0x400B00 + 16 * i
PGRAPH_TLIMIT = lambda i: 0x400B04 + 16 * i
PGRAPH_TSIZE = lambda i: 0x400B08 + 16 * i
PGRAPH_XFMODE0 = 0x400F40
PGRAPH_XFMODE1 = 0x400F44
PGRAPH_GLOBALSTATE1 = 0x400F4C
PGRAPH_PIPE_ADDRESS = 0x400F50
PGRAPH_PIPE_DATA = 0x400F54

PRAMIN = 0x700000                   # instance memory window (nvkm/subdev/instmem/nv04.c: 0x700000 + addr)
USER = 0x800000                     # channel control areas, 0x10000 per channel (fifo/nv04.c nv04_chan_userd)
USER_DMA_PUT = 0x40                 # envytools docs/hw/fifo/dma-pusher.rst "Channel control area"
USER_DMA_GET = 0x44
USER_REF = 0x48                     # NV06E_REFERENCE (include/nvhw/class/cl006e.h)

# --------------------------------------------------------------------------------------------------------------
# Our fixed layout. RAMIN offsets (inside PRAMIN) follow xf86-video-nv nv_hw.c NVLoadStateExt (RAMHT 0x10000,
# RAMFC 0x11000, objects from 0x12000); RAMRO moved to 0x11400 because NV10 RAMFC is 32 ch x 32 B = 0x400.
# --------------------------------------------------------------------------------------------------------------
RAMHT_OFF, RAMHT_BITS = 0x10000, 9          # 512 entries x 8 bytes = 4 KB (RAMHT size field 0)
RAMFC_OFF, RAMFC_SIZE = 0x11000, 0x400
RAMRO_OFF, RAMRO_SIZE = 0x11400, 0x200
OBJ_OFF = 0x12000

CHID = 0
SUBC_3D, SUBC_SF2D, SUBC_GDI, SUBC_BLIT = 0, 1, 2, 3

# object handles (arbitrary 32-bit names; these hash to RAMHT slots 0..6 with 9 hash bits)
H_3D, H_SF2D, H_GDI, H_BLIT, H_VRAM, H_NOTIFY, H_PUSH = (0x80000010 + i for i in range(7))

CLASS_CELSIUS = 0x96        # NV15_3D / "NV11 celsius": nouveau nv15_gr (NV11 uses nv15_gr_new), Mesa nv10_context.c
CLASS_SURF2D = 0x62         # NV10_SURFACE_2D
CLASS_GDI = 0x4A            # NV04_GDI_RECTANGLE_TEXT
CLASS_BLIT = 0x5F           # NV04_IMAGE_BLIT (0x9F, NV15 blit, also exists)
CLASS_DMA_FROM_MEM = 0x02   # pushbuffer ctxdma (xf86-video-nv uses 0x02 for it)
CLASS_DMA_IN_MEM = 0x3D     # read/write ctxdma (NV_DMA_IN_MEMORY, nouveau engine/dma/usernv04.c)

# VRAM layout (byte offsets). Low 8 MB left to VGA/VBE scanout; the top 1 MB left to RAMIN (PRAMIN maps over the
# end of VRAM: nouveau instmem/nv04.c reserves 512 KB, we keep clear of 1 MB to be safe).
PUSH_VRAM, PUSH_SIZE = 0x00800000, 0x00040000
SKIPS = 32                  # NOP dwords at the start of the ring (nouveau_dma.h NOUVEAU_DMA_SKIPS)
NOTIFY_VRAM = 0x00840000
RT_VRAM = 0x00900000
TEX_VRAM = [0x00A00000, 0x00A40000]
PALETTE_VRAM = 0x00A80000
SCRATCH_VRAM = 0x00B00000

# --------------------------------------------------------------------------------------------------------------
# Methods. Celsius from Mesa nv10_3d.xml.h (mesa-21.3.9 src/mesa/drivers/dri/nouveau), 2D from nv01_2d.xml.h.
# --------------------------------------------------------------------------------------------------------------
M_OBJECT = 0x0000
M_REF_CNT = 0x0050          # puller method, NV10+: waits for idle then sets REF (envytools fifo/puller.rst)
M_NOP = 0x0100

C3D = dict(
    FLIP_SET_READ=0x120, FLIP_SET_WRITE=0x124, FLIP_MAX=0x128,
    DMA_NOTIFY=0x180, DMA_TEXTURE0=0x184, DMA_TEXTURE1=0x188, DMA_VTXBUF=0x18C, DMA_COLOR=0x194, DMA_ZETA=0x198,
    RT_HORIZ=0x200, RT_VERT=0x204, RT_FORMAT=0x208, RT_PITCH=0x20C, COLOR_OFFSET=0x210, ZETA_OFFSET=0x214,
    TEX_OFFSET=0x218, TEX_FORMAT=0x220, TEX_ENABLE=0x228, TEX_NPOT_PITCH=0x230, TEX_NPOT_SIZE=0x240,
    TEX_FILTER=0x248, TEX_PALETTE_OFFSET=0x250,
    RC_IN_ALPHA=0x260, RC_IN_RGB=0x268, RC_COLOR=0x270, RC_OUT_ALPHA=0x278, RC_OUT_RGB=0x280,
    RC_FINAL0=0x288, RC_FINAL1=0x28C, UNK0290=0x290, LIGHT_MODEL=0x294, FOG_MODE=0x29C, FOG_COORD=0x2A0,
    FOG_ENABLE=0x2A4, VIEWPORT_CLIP_MODE=0x2B4, VIEWPORT_CLIP_HORIZ=0x2C0, VIEWPORT_CLIP_VERT=0x2E0,
    ALPHA_FUNC_ENABLE=0x300, BLEND_FUNC_ENABLE=0x304, CULL_FACE_ENABLE=0x308, DEPTH_TEST_ENABLE=0x30C,
    DITHER_ENABLE=0x310, LIGHTING_ENABLE=0x314, POINT_PARAMETERS_ENABLE=0x318, POINT_SMOOTH_ENABLE=0x31C,
    LINE_SMOOTH_ENABLE=0x320, POLYGON_SMOOTH_ENABLE=0x324, VERTEX_WEIGHT_ENABLE=0x328, STENCIL_ENABLE=0x32C,
    POLYGON_OFFSET_POINT_ENABLE=0x330, ALPHA_FUNC_FUNC=0x33C, ALPHA_FUNC_REF=0x340, BLEND_FUNC_SRC=0x344,
    BLEND_FUNC_DST=0x348, BLEND_COLOR=0x34C, BLEND_EQUATION=0x350, DEPTH_FUNC=0x354, COLOR_MASK=0x358,
    DEPTH_WRITE_ENABLE=0x35C, STENCIL_MASK=0x360, SHADE_MODEL=0x37C, LINE_WIDTH=0x380,
    POLYGON_OFFSET_FACTOR=0x384, POLYGON_MODE_FRONT=0x38C, DEPTH_RANGE_NEAR=0x394, DEPTH_RANGE_FAR=0x398,
    CULL_FACE=0x39C, FRONT_FACE=0x3A0, NORMALIZE_ENABLE=0x3A4, SEPARATE_SPECULAR_ENABLE=0x3B8,
    ENABLED_LIGHTS=0x3BC, TEX_GEN_MODE=0x3C0, TEX_MATRIX_ENABLE=0x3E0, VIEW_MATRIX_ENABLE=0x3E8,
    POINT_SIZE=0x3EC, UNK03F4=0x3F4, PROJECTION_MATRIX=0x500, FOG_COEFF=0x680, VIEWPORT_TRANSLATE=0x6E8,
    VERTEX_POS_3F=0xC00, VERTEX_POS_4F=0xC18, VERTEX_NOR_3F=0xC30, VERTEX_COL_4F=0xC50, VERTEX_COL2_3F=0xC80,
    VERTEX_TX0_2F=0xC90, VERTEX_TX0_4F=0xCA0, VERTEX_TX1_2F=0xCB8, VERTEX_TX1_4F=0xCC8, VERTEX_FOG_1F=0xCE0,
    EDGEFLAG_ENABLE=0xCEC, VERTEX_BEGIN_END=0xDFC,
)
SF2D = dict(DMA_NOTIFY=0x180, DMA_IMAGE_SOURCE=0x184, DMA_IMAGE_DESTIN=0x188, FORMAT=0x300, PITCH=0x304,
            OFFSET_SOURCE=0x308, OFFSET_DESTIN=0x30C)
GDI = dict(DMA_NOTIFY=0x180, PATTERN=0x188, ROP=0x18C, SURFACE=0x198, OPERATION=0x2FC, COLOR_FORMAT=0x300,
           COLOR1_A=0x3FC, RECT_POINT=0x400, RECT_SIZE=0x404)
BLIT = dict(DMA_NOTIFY=0x180, SURFACES=0x19C, OPERATION=0x2FC, POINT_IN=0x300, POINT_OUT=0x304, SIZE=0x308)

PRIM_QUADS = 8
RT_COLOR = dict(R5G6B5=0x3, X8R8G8B8=0x5, A8R8G8B8=0x8, B8=0x9)     # NV10_3D_RT_FORMAT_COLOR_*
RT_TYPE_LINEAR = 0x100
# NV10_3D_TEX_FORMAT_FORMAT_* (bits 7-11), with bytes per texel and whether the layout is linear (RECT)
TEX_FMT = dict(L8=(0x000, 1, False), I8=(0x080, 1, False), A1R5G5B5=(0x100, 2, False),
               A4R4G4B4=(0x200, 2, False), R5G6B5=(0x280, 2, False), A8R8G8B8=(0x300, 4, False),
               X8R8G8B8=(0x380, 4, False), INDEX8=(0x580, 1, False),
               A1R5G5B5_RECT=(0x800, 2, True), R5G6B5_RECT=(0x880, 2, True), A8R8G8B8_RECT=(0x900, 4, True),
               I8_RECT=(0x980, 1, True))

# register combiner input sources (NV10_3D_RC_IN_*_INPUT_*) and mappings
RC_ZERO, RC_CONST0, RC_CONST1, RC_FOG, RC_PRIMARY, RC_SECONDARY = 0x0, 0x1, 0x2, 0x3, 0x4, 0x5
RC_TEX0, RC_TEX1, RC_SPARE0, RC_SPARE1, RC_SPARE0_PLUS_SEC, RC_E_TIMES_F = 0x8, 0x9, 0xC, 0xD, 0xE, 0xF
MAP_UNSIGNED_IDENTITY, MAP_UNSIGNED_INVERT, MAP_EXPAND_NORMAL, MAP_EXPAND_NEGATE = 0x00, 0x20, 0x40, 0x60
MAP_HALF_BIAS_NORMAL, MAP_HALF_BIAS_NEGATE, MAP_SIGNED_IDENTITY, MAP_SIGNED_NEGATE = 0x80, 0xA0, 0xC0, 0xE0
USE_RGB, USE_ALPHA = 0x00, 0x10   # in RC_IN_ALPHA, 0x00 means "blue"


def rc_in(src, use=USE_RGB, mapping=MAP_UNSIGNED_IDENTITY):
    """One 8-bit combiner input field: input[3:0], component usage bit 4, mapping[7:5]."""
    return (src & 0xF) | use | mapping


def rc_inputs(a=0, b=0, c=0, d=0):
    """RC_IN_ALPHA / RC_IN_RGB / RC_FINAL0 word: A in bits 31-24, B 23-16, C 15-8, D 7-0."""
    return (a << 24) | (b << 16) | (c << 8) | d


ONE = rc_in(RC_ZERO, USE_RGB, MAP_UNSIGNED_INVERT)            # constant 1 (Mesa INPUT_ONE)
ONE_A = rc_in(RC_ZERO, USE_ALPHA, MAP_UNSIGNED_INVERT)
HALF = rc_in(RC_ZERO, USE_RGB, MAP_HALF_BIAS_NEGATE)          # -(0 - 0.5) = +0.5
HALF_A = rc_in(RC_ZERO, USE_ALPHA, MAP_HALF_BIAS_NEGATE)
RC_OUT_AB_SPARE0 = 0x00C0           # AB_OUTPUT = SPARE0
RC_OUT_SUM_SPARE0 = 0x0C00          # SUM_OUTPUT = SPARE0 (A*B + C*D)
RC_OUT_AB_DOT = 0x2000              # AB is a dot product (RGB only)
RC_OUT_COUNT_1 = 0x3 << 27          # in RC_OUT_RGB(1): 1 general combiner (Mesa nv10_emit_tex_env; xf86 0x18000000)
RC_OUT_COUNT_2 = 0x5 << 27          #                   2 general combiners
FINAL0_SPARE0 = rc_inputs(ONE_A, rc_in(RC_SPARE0), 0, 0)       # 0x300C0000: A*B + (1-A)*C + D = spare0
FINAL1_SPARE0_ALPHA = (rc_in(RC_SPARE0, USE_ALPHA) << 8) | 0x80   # 0x00001C80: G = spare0.a, COLOR_SUM_CLAMP


def f32(x):
    return struct.unpack("<I", struct.pack("<f", float(x)))[0]


def u2f(v):
    return struct.unpack("<f", struct.pack("<I", v & 0xFFFFFFFF))[0]


def ramht_hash(handle, chid=CHID, bits=RAMHT_BITS):
    """nvkm/core/ramht.c nvkm_ramht_hash."""
    h = 0
    while handle:
        h ^= handle & ((1 << bits) - 1)
        handle >>= bits
    return h ^ (chid << (bits - 4))


def swizzle_offset(x, y, w, h):
    """Texel index in an NV04-family swizzled (Morton) POT surface; Mesa gallium nv30_transfer.c swizzle2d_ptr."""
    def spread(v):
        v = (v | (v << 8)) & 0x00FF00FF
        v = (v | (v << 4)) & 0x0F0F0F0F
        v = (v | (v << 2)) & 0x33333333
        return (v | (v << 1)) & 0x55555555
    k = min(w, h).bit_length() - 1
    km = (1 << k) - 1
    m = spread(x & km) | (spread(y & km) << 1)
    return m + ((((y >> k) * (w >> k)) + (x >> k)) << (2 * k))


# --------------------------------------------------------------------------------------------------------------
# Register name lookup for logs
# --------------------------------------------------------------------------------------------------------------
_NAMES = {v: k for k, v in globals().items()
          if isinstance(v, int) and k.startswith(("PMC_", "PFB_", "PFIFO_", "PGRAPH_")) and not k.endswith("_PFIFO")
          and not k.endswith("_PGRAPH")}


def reg_name(off):
    if off in _NAMES:
        return _NAMES[off]
    if PRAMIN <= off < PRAMIN + 0x100000:
        r = off - PRAMIN
        for base, size, n in ((RAMHT_OFF, 0x1000, "RAMHT"), (RAMFC_OFF, RAMFC_SIZE, "RAMFC"),
                              (RAMRO_OFF, RAMRO_SIZE, "RAMRO")):
            if base <= r < base + size:
                return f"PRAMIN+{r:05X} ({n}+{r - base:03X})"
        return f"PRAMIN+{r:05X}"
    if USER <= off < USER + 0x200000:
        ch, r = (off - USER) >> 16, (off - USER) & 0xFFFF
        return {USER_DMA_PUT: f"USER{ch}.DMA_PUT", USER_DMA_GET: f"USER{ch}.DMA_GET",
                USER_REF: f"USER{ch}.REF"}.get(r, f"USER{ch}+{r:04X}")
    if 0x400000 <= off < 0x402000:
        return f"PGRAPH+{off - 0x400000:04X}"
    if 0x2000 <= off < 0x4000:
        return f"PFIFO+{off - 0x2000:04X}"
    return f"{off:06X}"


def mthd_name(cls, mthd):
    if mthd == M_OBJECT:
        return "OBJECT"
    if mthd == M_REF_CNT:
        return "REF_CNT"
    if mthd == M_NOP:
        return "NOP"
    table = {CLASS_CELSIUS: C3D, CLASS_SURF2D: SF2D, CLASS_GDI: GDI, CLASS_BLIT: BLIT}.get(cls, {})
    best = None
    for k, v in table.items():
        if v <= mthd and (best is None or v > best[1]):
            best = (k, v)
    if best and mthd - best[1] < 0x40:
        return best[0] if mthd == best[1] else f"{best[0]}+{mthd - best[1]:X}"
    return f"{mthd:04X}"


# --------------------------------------------------------------------------------------------------------------
# Dry run: a card that logs every access and emulates just enough (VRAM, PFIFO GET/REF) for the code to run
# --------------------------------------------------------------------------------------------------------------
class DryRunCard:
    """Prints every access. Reads return plausible post-POST values; VRAM and RAMIN are kept in a dict.
    A DMA_PUT write decodes the pushbuffer commands between GET and PUT and completes them at once."""

    def __init__(self, out=sys.stdout, vram_mb=32):
        self.out = out
        self.regs = {PMC_BOOT_0: 0x011000A1, PMC_ENABLE: 0x00000111, PFB_CFG0: 0x00000001,
                     PFB_CSTATUS: vram_mb << 20}
        self.vram = {}
        self.ref = 0
        self.get = 0
        self.subc_class = {}
        self.inst_class = {}
        self.pending = None        # collapse runs of similar writes in the log
        self.count_r = self.count_w = self.count_burst = 0

    # logging with run-length collapsing (RAMHT clears, PIPE_DATA streams)
    def _flush_pending(self):
        p = self.pending
        if p:
            a0, v0, n, same_addr, same_val = p
            name = reg_name(a0 - BAR0) if a0 >= BAR0 else f"VRAM+{a0 - BAR1:07X}"
            if n == 1:
                print(f"  wr {name:34s} = {v0:08X}", file=self.out)
            elif same_addr:
                print(f"  wr {name:34s} x{n} (first {v0:08X})" + (" all same" if same_val else ""), file=self.out)
            else:
                print(f"  wr {name:34s} .. +{4 * (n - 1):X}: {n} words" +
                      (f" = {v0:08X}" if same_val else f" (first {v0:08X})"), file=self.out)
        self.pending = None

    def note(self, text):
        self._flush_pending()
        print(text, file=self.out)

    def wr32(self, addr, val):
        self.count_w += 1
        p = self.pending
        if p and ((p[3] and addr == p[0]) or (not p[3] and addr == p[0] + 4 * p[2])
                  or (p[2] == 1 and addr in (p[0], p[0] + 4))):
            same_addr = addr == p[0]
            if p[2] == 1 or same_addr == p[3]:
                self.pending = (p[0], p[1], p[2] + 1, same_addr, p[4] and val == p[1])
                self._store(addr, val)
                return
        self._flush_pending()
        self.pending = (addr, val, 1, False, True)
        self._store(addr, val)

    def _store(self, addr, val):
        if addr >= BAR1 and addr < BAR1 + 0x10000000:
            self.vram[addr - BAR1] = val
            return
        off = addr - BAR0
        if PRAMIN <= off < PRAMIN + 0x100000:
            self.vram[(1 << 40) + off] = val
            return
        self.regs[off] = val
        if off == USER + USER_DMA_PUT:
            self._flush_pending()
            self._run_pushbuffer(val)

    def burst32(self, addr, words):
        self._flush_pending()
        self.count_burst += len(words)
        for i, w in enumerate(words):
            self.vram[addr - BAR1 + 4 * i] = w
        print(f"  burst VRAM+{addr - BAR1:07X}: {len(words)} words", file=self.out)

    def rd32(self, addr):
        self._flush_pending()
        self.count_r += 1
        if addr >= BAR1 and addr < BAR1 + 0x10000000:
            v = self.vram.get(addr - BAR1, 0)
            name = f"VRAM+{addr - BAR1:07X}"
        else:
            off = addr - BAR0
            name = reg_name(off)
            if off == USER + USER_DMA_GET:
                v = self.get
            elif off == USER + USER_REF:
                v = self.ref
            elif off in (PGRAPH_STATUS, PGRAPH_INTR, PFIFO_INTR_0, PMC_INTR_0, PGRAPH_NSOURCE, PGRAPH_NSTATUS,
                         PFIFO_CACHE1_DMA_STATE, PFIFO_RUNOUT_STATUS):
                v = 0
            elif off == PFIFO_CACHE1_STATUS:
                v = 0x10            # EMPTY
            elif PRAMIN <= off < PRAMIN + 0x100000:
                v = self.vram.get((1 << 40) + off, 0)
            else:
                v = self.regs.get(off, 0)
        print(f"  rd {name:34s} -> {v:08X}", file=self.out)
        return v

    def _run_pushbuffer(self, put):
        """Decode pushbuffer words from GET to PUT (byte offsets inside the push ctxdma), as PFIFO would."""
        get = self.get
        print(f"  ---- PFIFO executes pushbuffer {get:#x} .. {put:#x} ----", file=self.out)
        guard = 0
        while get != put and guard < 1 << 20:
            guard += 1
            w = self.vram.get(PUSH_VRAM + get, 0)
            get += 4
            if (w & 0xE0000003) == 0x20000000:
                print(f"    [{get - 4:05X}] JUMP -> {w & 0x1FFFFFFC:#x}", file=self.out)
                get = w & 0x1FFFFFFC
                continue
            if w & 3 or (w >> 29) not in (0, 2):
                print(f"    [{get - 4:05X}] INVALID_CMD {w:08X}", file=self.out)
                break
            ni = bool(w & 0x40000000)
            count, subc, mthd = (w >> 18) & 0x7FF, (w >> 13) & 7, w & 0x1FFC
            if count == 0:
                continue                                        # NOP word (the SKIPS area)
            data = [self.vram.get(PUSH_VRAM + get + 4 * i, 0) for i in range(count)]
            get += 4 * count
            for i, d in enumerate(data):
                m = mthd if ni else mthd + 4 * i
                if m == M_OBJECT:
                    cls = {H_3D: CLASS_CELSIUS, H_SF2D: CLASS_SURF2D, H_GDI: CLASS_GDI, H_BLIT: CLASS_BLIT}.get(d)
                    self.subc_class[subc] = cls
                if m == M_REF_CNT:
                    self.ref = d
                cls = self.subc_class.get(subc)
                fl = ""
                if cls == CLASS_CELSIUS and 0x500 <= m < 0x540 or 0x680 <= m < 0x6F8 or 0xC00 <= m < 0xCE8 \
                        or m in (C3D["DEPTH_RANGE_NEAR"], C3D["DEPTH_RANGE_FAR"]):
                    if cls == CLASS_CELSIUS:
                        fl = f"  ({u2f(d):g})"
                print(f"    [{get - 4 * (count - i) - 4 + 4:05X}] subc{subc} {mthd_name(cls, m):24s} {d:08X}{fl}",
                      file=self.out)
        self.get = get
        print(f"  ---- GET = {get:#x} (idle), REF = {self.ref} ----", file=self.out)

    def close(self):
        self._flush_pending()
        print(f"\n[dry run] {self.count_w} register/RAMIN writes, {self.count_r} reads, "
              f"{self.count_burst} VRAM burst words", file=self.out)


# --------------------------------------------------------------------------------------------------------------
# The driver
# --------------------------------------------------------------------------------------------------------------
class GpuError(Exception):
    pass


class Nv11:
    def __init__(self, card, bar0=BAR0, bar1=BAR1, log=print):
        self.card = card
        self.bar0, self.bar1 = bar0, bar1
        self.log = log
        self.vram_size = None
        self.cur = SKIPS            # next dword to write in the ring
        self.put = SKIPS            # last PUT we gave the GPU (dwords)
        self.pending = []           # words written since the last kick
        self.ref = 0
        self.obj = {}               # handle -> RAMIN offset
        self.next_obj = OBJ_OFF

    # ---- raw access ------------------------------------------------------------------------------------------
    def note(self, text):
        if hasattr(self.card, "note"):
            self.card.note(text)
        elif self.log:
            self.log(text)

    def rd(self, off):
        return self.card.rd32(self.bar0 + off)

    def wr(self, off, val):
        self.card.wr32(self.bar0 + off, val & 0xFFFFFFFF)

    def mask(self, off, m, v):
        old = self.rd(off)
        self.wr(off, (old & ~m) | v)
        return old

    def ramin_wr(self, off, val):
        self.wr(PRAMIN + off, val)

    def fb_write(self, off, words):
        if hasattr(self.card, "burst32"):
            self.card.burst32(self.bar1 + off, list(words))
        else:
            for i, w in enumerate(words):
                self.card.wr32(self.bar1 + off + 4 * i, w)

    def fb_read(self, off, n=1):
        return [self.card.rd32(self.bar1 + off + 4 * i) for i in range(n)]

    def poll(self, off, m, want, timeout=1.0, what=""):
        t0 = time.time()
        while True:
            v = self.rd(off)
            if v & m == want:
                return v
            if time.time() - t0 > timeout:
                raise GpuError(f"timeout waiting for {what or reg_name(off)}: {v:08X} & {m:08X} != {want:08X}")

    # ---- a. detection ------------------------------------------------------------------------------------------
    def detect(self):
        self.note("== detect: PMC_BOOT_0, PMC_ENABLE, PFB")
        boot = self.rd(PMC_BOOT_0)
        if (boot >> 20) & 0xFFF != 0x011:
            raise GpuError(f"PMC_BOOT_0 = {boot:08X}: not an NV11 (expect 0x011000A1)")
        enable = self.rd(PMC_ENABLE)
        cfg0 = self.rd(PFB_CFG0)
        size = self.rd(PFB_CSTATUS) & 0xFF000000            # nvkm/subdev/fb/ramnv10.c
        if not size:
            raise GpuError("PFB_CSTATUS reports 0 bytes of VRAM: card not POSTed?")
        self.vram_size = size
        self.note(f"   NV11 rev {boot & 0xFF:02X}, PMC_ENABLE {enable:08X}, {size >> 20} MB "
                  f"{'DDR' if cfg0 & 1 else 'SDR'} VRAM")
        if RT_VRAM + 0x100000 > size - 0x100000:
            raise GpuError("VRAM too small for the fixed layout")
        return dict(boot=boot, enable=enable, vram=size)

    # ---- b. PMC reset, f. PGRAPH init, e. PFIFO init ----------------------------------------------------------
    def init_engines(self):
        if self.vram_size is None:
            self.detect()
        self.note("== PMC: interrupts to the bus off, reset PFIFO + PGRAPH")
        self.wr(PMC_INTR_EN_0, 0)                       # we poll; INTA# stays quiet
        en = self.rd(PMC_ENABLE)
        self.wr(PMC_ENABLE, en & ~(PMC_ENABLE_PFIFO | PMC_ENABLE_PGRAPH))   # nvkm_mc_reset: disable ...
        self.wr(PMC_ENABLE, 0xFFFFFFFF)                 # ... then everything on (nv04_mc_init; xf86 too)
        self.rd(PMC_ENABLE)

        self.note("== PFB: tiling regions off (8 regions, nvkm/subdev/fb/nv10.c)")
        for i in range(8):
            self.wr(PFB_TLIMIT(i), self.vram_size - 1)   # xf86 NVLoadStateExt: limit = FbMapSize - 1
            self.wr(PFB_TSIZE(i), 0)
            self.wr(PFB_TILE(i), 0)                      # bit 31 (valid) clear

        self.note("== PGRAPH init (nouveau nv10_gr_init)")
        self.wr(PGRAPH_INTR, 0xFFFFFFFF)
        self.wr(PGRAPH_INTR_EN, 0xFFFFFFFF)
        self.wr(PGRAPH_DEBUG_0, 0xFFFFFFFF)
        self.wr(PGRAPH_DEBUG_0, 0x00000000)
        self.wr(PGRAPH_DEBUG_1, 0x00118700)
        self.wr(PGRAPH_DEBUG_2, 0x25F92AD9)              # xf86-video-nv: 0x24E00810
        self.wr(PGRAPH_DEBUG_3, 0x55DE0830 | (1 << 29) | (1 << 31))   # xf86-video-nv: 0x55DE0030
        self.wr(PGRAPH_DEBUG_4, 0x00000000)              # NV11 < 0x17
        for i in range(5):
            self.wr(PGRAPH_CTX_SWITCH(i), 0)
        self.wr(PGRAPH_STATE, 0xFFFFFFFF)
        self.mask(PGRAPH_CTX_USER, 0xFF000000, 0x1F000000)
        self.wr(PGRAPH_CTX_CONTROL, 0x10000100)
        self.wr(PGRAPH_FFINTFC_ST2, 0x08000000)
        for i in range(8):                               # PGRAPH copy of the (disabled) tiles, nv10_gr_tile
            self.wr(PGRAPH_TLIMIT(i), self.vram_size - 1)
            self.wr(PGRAPH_TSIZE(i), 0)
            self.wr(PGRAPH_TILE(i), 0)

        self.note("== PFIFO init (nouveau nv04_fifo_init + xf86-video-nv NVLoadStateExt)")
        self.wr(PFIFO_CACHES, 0)
        self.wr(PFIFO_CACHE1_PUSH0, 0)
        self.wr(PFIFO_CACHE1_PULL0, 0)
        self.wr(PFIFO_DELAY_0, 0x000000FF)
        self.wr(PFIFO_DMA_TIMESLICE, 0x0101FFFF)
        self.wr(PFIFO_RAMHT, (0x03 << 24) | ((RAMHT_BITS - 9) << 16) | (RAMHT_OFF >> 8))   # 0x03000100
        self.wr(PFIFO_RAMFC, RAMFC_OFF >> 8)             # 0x110
        self.wr(PFIFO_RAMRO, RAMRO_OFF >> 8)             # 0x114 (512 bytes)
        self.wr(PFIFO_SIZE, 0x0000FFFF)                  # xf86
        self.wr(PFIFO_CACHE1_HASH, 0x0000FFFF)           # xf86
        self.wr(PFIFO_CACHE0_PUSH0, 0)
        self.wr(PFIFO_CACHE0_PULL0, 0)
        self.wr(PFIFO_CACHE0_PULL1, 1)
        self.wr(PFIFO_CACHE1_PUSH1, 0x1F)                # no channel yet (nouveau: chid mask)
        self.wr(PFIFO_INTR_0, 0xFFFFFFFF)
        self.wr(PFIFO_INTR_EN_0, 0xFFFFFFFF)             # latches into PMC_INTR_0 bit 8 (PMC_INTR_EN_0 is 0)

    # ---- c/d. RAMIN: RAMHT, RAMFC, RAMRO, objects ---------------------------------------------------------------
    def _alloc(self, words):
        off = self.next_obj
        for i, w in enumerate(words):
            self.ramin_wr(off + 4 * i, w)
        self.next_obj += 16 * ((len(words) * 4 + 15) // 16)
        return off

    def dma_object(self, cls, base, limit, rw=True):
        """nouveau engine/dma/usernv04.c nv04_dmaobj_bind: VRAM target, linear, present."""
        adjust = base & 0xFFF
        flags0 = cls | 0x00003000 | (adjust << 20)
        flags2 = (0x2 if rw else 0) | (base & 0xFFFFF000)
        return self._alloc([flags0, limit, flags2, flags2])

    def gr_object(self, cls):
        """nouveau engine/gr/nv04.c nv04_gr_object_bind: class only, rest 0."""
        return self._alloc([cls, 0, 0, 0])

    def ramht_insert(self, handle, inst, engine):
        """context = valid | chid << 24 | engine << 16 | inst >> 4 (fifo/nv04.c nv04_eobj_ramht_add)."""
        size = 1 << RAMHT_BITS
        h = ramht_hash(handle)
        for k in range(size):
            slot = (h + k) % size
            if slot not in self.ramht_used:
                self.ramht_used[slot] = handle
                self.ramin_wr(RAMHT_OFF + 8 * slot, handle)
                self.ramin_wr(RAMHT_OFF + 8 * slot + 4, 0x80000000 | (CHID << 24) | (engine << 16) | (inst >> 4))
                return slot
        raise GpuError("RAMHT full")

    def create_objects(self):
        self.note("== RAMIN: clear RAMHT, RAMFC, RAMRO")
        for off in range(RAMHT_OFF, RAMRO_OFF + RAMRO_SIZE, 4):
            self.ramin_wr(off, 0)
        self.ramht_used = {}
        self.note("== RAMIN: DMA objects (class | 0x3000, limit, frame | 2, frame | 2)")
        self.obj[H_VRAM] = self.dma_object(CLASS_DMA_IN_MEM, 0, self.vram_size - 1)
        self.obj[H_NOTIFY] = self.dma_object(CLASS_DMA_IN_MEM, NOTIFY_VRAM, 0xFF)
        self.obj[H_PUSH] = self.dma_object(CLASS_DMA_FROM_MEM, PUSH_VRAM, getattr(self, "push_dma_size", PUSH_SIZE) - 1)
        self.note("== RAMIN: graphics objects (class, 0, 0, 0)")
        self.obj[H_3D] = self.gr_object(CLASS_CELSIUS)
        self.obj[H_SF2D] = self.gr_object(CLASS_SURF2D)
        self.obj[H_GDI] = self.gr_object(CLASS_GDI)
        self.obj[H_BLIT] = self.gr_object(CLASS_BLIT)
        self.note("== RAMHT entries")
        for h in (H_VRAM, H_NOTIFY, H_PUSH):
            self.ramht_insert(h, self.obj[h], 0)       # DMA objects: engine 0 (as nouveau's runl_add)
        for h in (H_3D, H_SF2D, H_GDI, H_BLIT):
            self.ramht_insert(h, self.obj[h], 1)       # PGRAPH

    # ---- f. PGRAPH context for our one channel (nv10_gr_chan_new + nv10_gr_load_context) ------------------------
    @staticmethod
    def ctx_regs():
        """nouveau engine/gr/nv10.c nv10_gr_ctx_regs[], in order."""
        r = [PGRAPH_CTX_SWITCH(i) for i in range(5)]
        r += [PGRAPH_CTX_CACHE(i, j) for i in range(8) for j in range(5)]
        r += [PGRAPH_CTX_USER, 0x401000, 0x401004, 0x401008, 0x40100C, 0x400770]
        for i in range(6):
            r += [0x400640 + 4 * i, 0x400658 + 4 * i, 0x400684 + 4 * i]       # BOFFSETi, BBASEi, BLIMITi
        r += [0x400670 + 4 * i for i in range(5)]                             # BPITCH0-4
        r += [0x400710, 0x400714, 0x40069C, 0x4006A0, 0x400724, 0x400718, 0x400800, 0x400804]
        r += [0x400900 + 4 * i for i in range(64)]                            # PATT_COLORRAM
        r += [0x400808, 0x40080C, 0x400810, 0x400600, 0x400604, 0x400814, 0x400608, 0x40060C]
        r += [0x400E70 + 4 * i for i in range(8)] + [0x400EA0, 0x400EA4, 0x400EA8]
        r += [0x400E90, 0x400E94, 0x400E98, 0x400E9C]
        for i in range(8):
            r += [0x400F00 + 4 * i, 0x400F20 + 4 * i]                         # WINDOWCLIP H/V
        r += [0x400F40, 0x400F44, 0x400F48, 0x400F4C, 0x400830, 0x40050C]
        for i in range(32):
            r += [0x400400 + 4 * i, 0x400480 + 4 * i]                         # ABS_X_RAM / ABS_Y_RAM
        r += [0x40053C, 0x400544, 0x400540, 0x400548, 0x400550, 0x400558, 0x400554, 0x40055C,
              0x400560, 0x400568, 0x400564, 0x40056C, 0x400534, 0x400538,
              0x400514, 0x400518, 0x40051C, 0x400520, 0x400524, 0x400528, 0x40052C, 0x400530,
              0x400E40, 0x400E44, 0x400E48, 0x400E4C, 0x400E50, 0x400E54, 0x400E58, 0x400E5C,
              0x400E60, 0x400E64, 0x400E68, 0x400E6C]
        r += [0x400E00 + 4 * i for i in range(16)]
        r += [0x40057C, 0x400580, 0x400584, 0x400588, 0x40058C, 0x400774, 0x400778,
              0x400510, 0x400570, 0x400574, 0x400500, 0x400504, 0x400508, 0x400578]
        return r

    CTX_DEFAULTS = {0x400E88: 0x08000000, 0x400E9C: 0x4B7FFFFF, 0x400514: 0x0001FFFF,
                    0x400E10: 0x00001000, 0x400E14: 0x00001000, 0x400E30: 0x00080008,
                    0x400E34: 0x00080008, PGRAPH_CTX_USER: CHID << 24}      # nv10_gr_chan_new NV_WRITE_CTX

    @staticmethod
    def pipe_defaults():
        """nouveau nv10_gr_create_pipe: (pipe address, [values])."""
        one, two, half, mone, k = 0x3F800000, 0x40000000, 0x3F000000, 0xBF800000, 0x7149F2CA
        p6400 = [0] * 211 + [one, two, two, two, two, 0, 0, one, 0, half, half, 0, 0, 0, 0, one, 0, 0, 0, 0, 0,
                             one, one, one, one]
        p6800 = [0] * 162 + [one] + [0] * 25
        p6c00 = [0, 0, 0, 0, mone, 0, 0, 0, 0, 0, 0, 0]
        p7000 = [0] * 12 + [k, 0, 0, 0] * 7 + [k] + [0] * 35
        blocks = [(0x0200, [0] * 48), (0x6400, p6400), (0x6800, p6800), (0x6C00, p6c00), (0x7000, p7000),
                  (0x7400, [0] * 48), (0x7800, [0] * 48), (0x4400, [0] * 32), (0x0000, [0] * 16),
                  (0x0040, [0] * 4)]
        sizes = {0x0200: 0xC0, 0x6400: 0x3B0, 0x6800: 0x2F0, 0x6C00: 0x30, 0x7000: 0x130, 0x7400: 0xC0,
                 0x7800: 0xC0, 0x4400: 0x80, 0x0000: 0x40, 0x0040: 0x10}
        for a, v in blocks:
            assert len(v) * 4 == sizes[a], hex(a)
        return dict(blocks)

    def gr_idle(self, timeout=2.0):
        """nv04_gr_idle: PGRAPH_STATUS == 0."""
        return self.poll(PGRAPH_STATUS, 0xFFFFFFFF, 0, timeout, "PGRAPH idle")

    def pipe_write(self, addr, values):
        self.wr(PGRAPH_PIPE_ADDRESS, addr)
        for v in values:
            self.wr(PGRAPH_PIPE_DATA, v)

    def load_context(self):
        self.note("== PGRAPH context for channel 0 (nv10_gr_chan_new defaults + nv10_gr_load_context)")
        for reg in self.ctx_regs():
            self.wr(reg, self.CTX_DEFAULTS.get(reg, 0))
        self.note("== PGRAPH pipe state (nv10_gr_load_pipe with nv10_gr_create_pipe values)")
        pipe = self.pipe_defaults()
        self.gr_idle()
        xf0, xf1 = self.rd(PGRAPH_XFMODE0), self.rd(PGRAPH_XFMODE1)
        self.wr(PGRAPH_XFMODE0, 0x10000000)
        self.wr(PGRAPH_XFMODE1, 0x00000000)
        self.pipe_write(0x64C0, [0x3F800000] * 4 + [0] * 4)
        self.pipe_write(0x6AB0, [0x3F800000] * 3)
        self.pipe_write(0x6A80, [0] * 3)
        self.pipe_write(0x0040, [0x00000008])
        self.pipe_write(0x0200, pipe[0x0200])
        self.gr_idle()
        self.wr(PGRAPH_XFMODE0, xf0)
        self.wr(PGRAPH_XFMODE1, xf1)
        for a in (0x6400, 0x6800, 0x6C00, 0x7000, 0x7400, 0x7800, 0x4400, 0x0000, 0x0040):
            self.pipe_write(a, pipe[a])
        self.gr_idle()
        self.note("== PGRAPH: context valid, channel 0 current; accept methods")
        self.wr(PGRAPH_CTX_CONTROL, 0x10010100)
        self.mask(PGRAPH_CTX_USER, 0xFF000000, CHID << 24)
        self.mask(PGRAPH_FFINTFC_ST2, 0x30000000, 0)
        self.wr(PGRAPH_INTR, 0xFFFFFFFF)
        self.wr(PGRAPH_FIFO, 0x00000001)                 # xf86 NVLoadStateExt; nouveau after each intr

    # ---- e. the channel (DMA mode, pushbuffer in VRAM) ----------------------------------------------------------
    def make_channel(self):
        self.load_context()
        self.note("== pushbuffer: SKIPS NOPs at its start")
        self.fb_write(PUSH_VRAM, [0] * SKIPS)
        self.note("== RAMFC[0] (nv10_chan_ramfc layout), then load the same state straight into CACHE1")
        fetch = 0x000F0078                               # xf86: TRIG 128 B, SIZE 32 B, MAX_REQS 15
        push_inst = self.obj[H_PUSH] >> 4
        fc = RAMFC_OFF + 32 * CHID
        for i, v in enumerate([SKIPS * 4, SKIPS * 4, 0, push_inst, 0, fetch, 0, 1]):
            self.ramin_wr(fc + 4 * i, v)
        self.wr(PFIFO_CACHES, 0)
        self.wr(PFIFO_CACHE1_PUSH0, 0)
        self.wr(PFIFO_CACHE1_PULL0, 0)
        self.wr(PFIFO_CACHE1_PUSH1, 0x00000100 | CHID)  # chid 0, DMA mode
        self.wr(PFIFO_CACHE1_DMA_PUT, SKIPS * 4)
        self.wr(PFIFO_CACHE1_DMA_GET, SKIPS * 4)
        self.wr(PFIFO_CACHE1_REF_CNT, 0)
        self.wr(PFIFO_CACHE1_DMA_INSTANCE, push_inst)
        self.wr(PFIFO_CACHE1_DMA_STATE, 0)
        self.wr(PFIFO_CACHE1_DMA_CTL, 0)
        self.wr(PFIFO_CACHE1_DMA_FETCH, fetch)
        self.wr(PFIFO_CACHE1_PUT, 0)
        self.wr(PFIFO_CACHE1_GET, 0)
        self.wr(PFIFO_CACHE1_ENGINE, 0)
        self.wr(PFIFO_CACHE1_HASH, 0)
        self.wr(PFIFO_CACHE1_PULL1, 1)                   # xf86: engine PGRAPH
        self.wr(PFIFO_CACHE1_DMA_PUSH, 1)
        self.wr(PFIFO_CACHE1_PUSH0, 1)
        self.wr(PFIFO_CACHE1_PULL0, 1)
        self.mask(PFIFO_MODE, 1 << CHID, 1 << CHID)     # nv04_chan_start
        self.wr(PFIFO_CACHES, 1)
        self.cur = self.put = SKIPS
        if hasattr(self.card, "get"):
            self.card.get = SKIPS * 4                    # dry run emulation starts where the real GET does
        self.ref = 0

    # pushbuffer writing
    def begin(self, subc, mthd, n, ni=False):
        assert 0 < n < 2048
        need = 1 + n
        if self.cur + need + 1 > PUSH_SIZE // 4:
            self._wrap()
        self.pending.append((0x40000000 if ni else 0) | (n << 18) | (subc << 13) | mthd)
        self.cur += 1

    def data(self, *words):
        for w in words:
            self.pending.append(w & 0xFFFFFFFF)
            self.cur += 1

    def mthd(self, subc, mthd, *words):
        self.begin(subc, mthd, len(words))
        self.data(*words)

    def mthdf(self, subc, mthd, *floats):
        self.mthd(subc, mthd, *[f32(x) for x in floats])

    def _wrap(self):
        """Ring full: wait for idle, jump to 0 (past the SKIPS NOPs). nouveau_dma.c nouveau_dma_wait."""
        self.kick()
        self.wait_idle()
        self.fb_write(PUSH_VRAM + 4 * self.cur, [0x20000000 | 0])
        self.flush_vram()
        self.cur = self.put = SKIPS
        self.wr(USER + 0x10000 * CHID + USER_DMA_PUT, SKIPS * 4)

    def flush_vram(self):
        """xf86-video-nv WRITE_PUT reads the framebuffer before PUT so posted VRAM writes land first."""
        self.card.rd32(self.bar1 + PUSH_VRAM)

    def kick(self):
        if not self.pending:
            return
        start = self.cur - len(self.pending)
        self.fb_write(PUSH_VRAM + 4 * start, self.pending)
        self.pending = []
        self.flush_vram()
        self.put = self.cur
        self.wr(USER + 0x10000 * CHID + USER_DMA_PUT, self.cur * 4)

    # ---- h. completion and errors -------------------------------------------------------------------------------
    def fence(self):
        self.ref = (self.ref + 1) & 0xFFFFFFFF
        self.mthd(0, M_REF_CNT, self.ref)
        self.kick()
        return self.ref

    def wait_idle(self, timeout=2.0):
        """GET == PUT, REF == last fence (if any), PGRAPH_STATUS == 0, no error latched."""
        t0 = time.time()
        user = USER + 0x10000 * CHID
        while True:
            get = self.rd(user + USER_DMA_GET)
            if get == self.put * 4:
                break
            if time.time() - t0 > timeout:
                errs = self.check_errors()
                raise GpuError(f"pushbuffer stuck: GET {get:#x}, PUT {self.put * 4:#x}; " + "; ".join(errs))
        if self.ref:
            while self.rd(user + USER_REF) != self.ref:
                if time.time() - t0 > timeout:
                    raise GpuError(f"REF stuck (want {self.ref}); " + "; ".join(self.check_errors()))
        self.gr_idle(timeout)
        errs = self.check_errors()
        if errs:
            raise GpuError("; ".join(errs))

    def sync(self):
        self.fence()
        self.wait_idle()

    def check_errors(self, clear=True):
        """Read and decode every error latch (we have no interrupt line). Returns a list of messages."""
        msgs = []
        pmc = self.rd(PMC_INTR_0)
        fi = self.rd(PFIFO_INTR_0)
        if fi:
            names = {0: "CACHE_ERROR", 4: "RUNOUT", 8: "RUNOUT_OVERFLOW", 12: "DMA_PUSHER", 16: "DMA_PT",
                     20: "SEMAPHORE", 24: "ACQUIRE_TIMEOUT"}
            msgs.append("PFIFO_INTR " + f"{fi:08X} [" + " ".join(n for b, n in names.items() if fi >> b & 1) + "]")
            if fi & 1:
                pull0 = self.rd(PFIFO_CACHE1_PULL0)
                get = self.rd(PFIFO_CACHE1_GET)
                ptr = (get & 0x7FF) >> 2
                m, d = self.rd(PFIFO_CACHE1_METHOD(ptr)), self.rd(PFIFO_CACHE1_DATA(ptr))
                why = "HASH_FAILED (handle not in RAMHT)" if pull0 & 0x10 else \
                      "DEVICE_SOFTWARE (subchannel bound to engine 0)" if pull0 & 0x100 else "?"
                msgs.append(f"  CACHE_ERROR: subc {(m >> 13) & 7} mthd {m & 0x1FFC:04X} data {d:08X}, "
                            f"PULL0 {pull0:08X} {why}")
                if clear:      # nv04_fifo_intr_cache_error
                    self.wr(PFIFO_CACHE1_DMA_PUSH, 0)
                    self.wr(PFIFO_INTR_0, 1)
                    self.mask(PFIFO_CACHE1_PUSH0, 1, 0)
                    self.wr(PFIFO_CACHE1_GET, get + 4)
                    self.mask(PFIFO_CACHE1_PUSH0, 1, 1)
                    self.wr(PFIFO_CACHE1_HASH, 0)
                    self.mask(PFIFO_CACHE1_DMA_PUSH, 1, 1)
                    self.wr(PFIFO_CACHE1_PULL0, 1)
            if fi & (1 << 12):
                st = self.rd(PFIFO_CACHE1_DMA_STATE)
                dget, dput = self.rd(PFIFO_CACHE1_DMA_GET), self.rd(PFIFO_CACHE1_DMA_PUT)
                err = ["NONE", "CALL_SUBR_ACTIVE", "INVALID_MTHD", "RET_SUBR_INACTIVE", "INVALID_CMD",
                       "IB_EMPTY", "MEM_FAULT", "UNK"][st >> 29]
                msgs.append(f"  DMA_PUSHER: {err}, get {dget:#x} put {dput:#x} state {st:08X} "
                            f"push {self.rd(PFIFO_CACHE1_DMA_PUSH):08X}")
                if clear:      # nv04_fifo_intr_dma_pusher
                    if dget != dput:
                        self.wr(PFIFO_CACHE1_DMA_GET, dput)
                    self.wr(PFIFO_CACHE1_DMA_STATE, 0)
                    self.wr(PFIFO_CACHE1_DMA_PUSH, 1)
                    self.wr(PFIFO_INTR_0, 1 << 12)
            if fi & (1 << 4 | 1 << 8):
                msgs.append(f"  RUNOUT_STATUS {self.rd(PFIFO_RUNOUT_STATUS):08X} (methods spilled to RAMRO "
                            f"at PRAMIN+{RAMRO_OFF:05X})")
            if clear:
                rest = fi & ~(1 | 1 << 12)
                if rest:
                    self.wr(PFIFO_INTR_0, rest)
        gi = self.rd(PGRAPH_INTR)
        if gi:
            ns, nst = self.rd(PGRAPH_NSOURCE), self.rd(PGRAPH_NSTATUS)
            addr, data = self.rd(PGRAPH_TRAPPED_ADDR), self.rd(PGRAPH_TRAPPED_DATA)
            subc = (addr >> 16) & 7
            cls = self.rd(PGRAPH_CTX_CACHE(subc, 0)) & 0xFFF
            inames = {0: "NOTIFY", 4: "MISSING_HW", 8: "TLB_PRESENT_A", 9: "TLB_PRESENT_B",
                      12: "CONTEXT_SWITCH", 16: "BUFFER_NOTIFY", 20: "ERROR"}
            snames = ["NOTIFICATION", "DATA_ERROR", "PROTECTION_ERROR", "RANGE_EXCEPTION", "LIMIT_COLOR",
                      "LIMIT_ZETA", "ILLEGAL_MTHD", "DMA_R_PROTECTION", "DMA_W_PROTECTION", "FORMAT_EXCEPTION",
                      "PATCH_EXCEPTION", "STATE_INVALID", "DOUBLE_NOTIFY", "NOTIFY_IN_USE", "METHOD_CNT",
                      "BFR_NOTIFICATION", "DMA_VTX_PROTECTION", "DMA_WIDTH_A", "DMA_WIDTH_B"]
            stnames = {23: "STATE_IN_USE", 24: "INVALID_STATE", 25: "BAD_ARGUMENT", 26: "PROTECTION_FAULT"}
            msgs.append(f"PGRAPH_INTR {gi:08X} [" + " ".join(n for b, n in inames.items() if gi >> b & 1) +
                        f"] nsource {ns:08X} [" + " ".join(n for b, n in enumerate(snames) if ns >> b & 1) +
                        f"] nstatus {nst:08X} [" + " ".join(n for b, n in stnames.items() if nst >> b & 1) +
                        f"] ch {(addr >> 20) & 0x1F} subc {subc} class {cls:04X} "
                        f"mthd {addr & 0x1FFC:04X} ({mthd_name(cls, addr & 0x1FFC)}) data {data:08X}")
            if clear:          # nv10_gr_intr
                self.wr(PGRAPH_INTR, gi)
                self.wr(PGRAPH_FIFO, 1)
        if pmc & ~((1 << 8) | (1 << 12)) and pmc:
            msgs.append(f"PMC_INTR_0 {pmc:08X} (other sources: bit 16/24 display, 20 timer, 28 bus)")
        return msgs

    # ---- 2D objects (first light) --------------------------------------------------------------------------------
    def init_2d(self):
        self.note("== 2D: surf2d on subc 1, GDI rect on subc 2, blit on subc 3 (Mesa nv04_surface.c)")
        self.mthd(SUBC_SF2D, M_OBJECT, H_SF2D)
        self.mthd(SUBC_SF2D, SF2D["DMA_NOTIFY"], H_NOTIFY)
        self.mthd(SUBC_SF2D, SF2D["DMA_IMAGE_SOURCE"], H_VRAM, H_VRAM)
        self.mthd(SUBC_GDI, M_OBJECT, H_GDI)
        self.mthd(SUBC_GDI, GDI["DMA_NOTIFY"], H_NOTIFY)
        self.mthd(SUBC_GDI, GDI["SURFACE"], H_SF2D)
        self.mthd(SUBC_GDI, GDI["OPERATION"], 3)                  # SRCCOPY: no ROP/pattern needed
        self.mthd(SUBC_BLIT, M_OBJECT, H_BLIT)
        self.mthd(SUBC_BLIT, BLIT["DMA_NOTIFY"], H_NOTIFY)
        self.mthd(SUBC_BLIT, BLIT["SURFACES"], H_SF2D)
        self.mthd(SUBC_BLIT, BLIT["OPERATION"], 3)

    def surface_2d(self, src, dst, pitch, fmt=0xB):
        """fmt: 0xB Y32 (Mesa's choice for 32 bpp), 0x4 R5G6B5, 0x1 Y8."""
        self.mthd(SUBC_SF2D, SF2D["FORMAT"], fmt, (pitch << 16) | pitch, src, dst)

    def fill_rect_2d(self, offset, pitch, x, y, w, h, color, cpp=4):
        self.surface_2d(offset, offset, pitch, {4: 0xB, 2: 0x4, 1: 0x1}[cpp])
        self.mthd(SUBC_GDI, GDI["COLOR_FORMAT"], 3 if cpp != 2 else 1)    # A8R8G8B8 / A16R5G6B5
        self.mthd(SUBC_GDI, GDI["COLOR1_A"], color)
        self.mthd(SUBC_GDI, GDI["RECT_POINT"], (x << 16) | y, (w << 16) | h)

    def blit_2d(self, src_off, dst_off, pitch, sx, sy, dx, dy, w, h):
        self.surface_2d(src_off, dst_off, pitch)
        self.mthd(SUBC_BLIT, BLIT["POINT_IN"], (sy << 16) | sx, (dy << 16) | dx, (h << 16) | w)

    # ---- g. celsius --------------------------------------------------------------------------------------------
    def init_3d(self):
        """Mesa nv10_context.c nv10_hwctx_init + xf86-video-nouveau nv10_exa.c NVAccelInitNV10TCL."""
        self.note("== 3D: bind celsius (class 0x96) on subc 0 and set every piece of state once")
        s, M = SUBC_3D, C3D
        nop = lambda: self.mthd(s, M_NOP, 0)
        self.mthd(s, M_OBJECT, H_3D)
        self.mthd(s, M["DMA_NOTIFY"], H_NOTIFY)
        self.mthd(s, M["DMA_TEXTURE0"], H_VRAM, H_VRAM)
        self.mthd(s, M["DMA_COLOR"], H_VRAM, H_VRAM)            # DMA_COLOR, DMA_ZETA
        nop()
        self.mthd(s, M["RT_HORIZ"], 0, 0)
        self.mthd(s, M["VIEWPORT_CLIP_MODE"], 0)
        self.mthd(s, M["VIEWPORT_CLIP_HORIZ"], 0x7FF << 16 | 0x800)
        self.mthd(s, M["VIEWPORT_CLIP_VERT"], 0x7FF << 16 | 0x800)
        for i in range(1, 8):
            self.mthd(s, M["VIEWPORT_CLIP_HORIZ"] + 4 * i, 0)
            self.mthd(s, M["VIEWPORT_CLIP_VERT"] + 4 * i, 0)
        self.mthd(s, M["UNK0290"], (0x10 << 16) | 1)
        self.mthd(s, M["UNK03F4"], 0)
        nop()
        self.mthd(s, M["FLIP_SET_READ"], 0, 1, 2)               # class >= NV15 (0x96)
        nop()
        nop()
        self.mthd(s, M["FOG_ENABLE"], 0)
        self.mthd(s, M["ALPHA_FUNC_ENABLE"], 0)
        self.mthd(s, M["ALPHA_FUNC_FUNC"], 0x207, 0)            # ALWAYS, ref 0
        self.mthd(s, M["TEX_ENABLE"], 0, 0)
        self.mthd(s, M["RC_IN_ALPHA"], 0, 0, 0, 0, 0, 0)        # RC_IN_ALPHA(0..1), RC_IN_RGB(0..1), RC_COLOR(0..1)
        self.mthd(s, M["RC_OUT_ALPHA"], RC_OUT_SUM_SPARE0, 0, RC_OUT_SUM_SPARE0, RC_OUT_COUNT_1,
                  FINAL0_SPARE0, FINAL1_SPARE0_ALPHA)            # xf86-video-nouveau values
        self.mthd(s, M["BLEND_FUNC_ENABLE"], 0)
        self.mthd(s, M["DITHER_ENABLE"], 0, 0)                  # DITHER (Mesa: 1), LIGHTING. 0: exact maths
        self.mthd(s, M["LINE_SMOOTH_ENABLE"], 0)
        self.mthd(s, M["VERTEX_WEIGHT_ENABLE"], 0, 0)           # + STENCIL_ENABLE
        self.mthd(s, M["BLEND_FUNC_SRC"], 1, 0, 0, 0x8006)      # SRC ONE, DST ZERO, colour 0, FUNC_ADD
        self.mthd(s, M["STENCIL_MASK"], 0xFF, 0x207, 0, 0xFF, 0x1E00, 0x1E00, 0x1E00, 0x1D01)   # .. SHADE_MODEL
        self.mthd(s, M["NORMALIZE_ENABLE"], 0)
        self.mthd(s, M["FOG_ENABLE"], 0, 0)                     # FOG_ENABLE, FOG_COLOR
        self.mthd(s, M["LIGHT_MODEL"], 0)
        self.mthd(s, M["SEPARATE_SPECULAR_ENABLE"], 0)
        self.mthd(s, M["ENABLED_LIGHTS"], 0)
        self.mthd(s, M["POLYGON_OFFSET_POINT_ENABLE"], 0, 0, 0)
        self.mthd(s, M["DEPTH_FUNC"], 0x201)
        self.mthd(s, M["DEPTH_WRITE_ENABLE"], 0)
        self.mthd(s, M["DEPTH_TEST_ENABLE"], 0)
        self.mthd(s, M["POLYGON_OFFSET_FACTOR"], 0, 0)
        self.mthd(s, M["POINT_SIZE"], 8)
        self.mthd(s, M["POINT_PARAMETERS_ENABLE"], 0, 0)
        self.mthd(s, M["LINE_WIDTH"], 8)
        self.mthd(s, M["LINE_SMOOTH_ENABLE"], 0)
        self.mthd(s, M["POLYGON_MODE_FRONT"], 0x1B02, 0x1B02)   # FILL, FILL
        self.mthd(s, M["CULL_FACE"], 0x405, 0x901)              # BACK, CCW
        self.mthd(s, M["POLYGON_SMOOTH_ENABLE"], 0)
        self.mthd(s, M["CULL_FACE_ENABLE"], 0)
        self.mthd(s, M["TEX_GEN_MODE"], *[0] * 8)
        self.mthd(s, M["TEX_MATRIX_ENABLE"], 0, 0)
        self.mthd(s, M["FOG_COEFF"], 0x3FC00000, 0xBDB8AA0A, 0)
        nop()
        self.mthd(s, M["FOG_MODE"], 0x802, 2)
        self.mthd(s, M["VIEW_MATRIX_ENABLE"], 6)                # "6 instead of 4 when using texturing" (Mesa)
        self.mthd(s, M["COLOR_MASK"], 0x01010101)
        self.mthdf(s, M["PROJECTION_MATRIX"], *[1.0 if i // 4 == i % 4 else 0.0 for i in range(16)])
        self.mthd(s, M["DEPTH_RANGE_NEAR"], 0, f32(65536.0))
        self.mthd(s, M["VIEWPORT_TRANSLATE"], f32(-2048.0), f32(-2048.0), 0, 0)   # pixel = position
        self.mthdf(s, M["VERTEX_COL_4F"], 1.0, 1.0, 1.0, 1.0)
        self.mthd(s, M["VERTEX_COL2_3F"], 0, 0, 0)
        self.mthdf(s, M["VERTEX_NOR_3F"], 0.0, 0.0, 1.0)
        self.mthdf(s, M["VERTEX_TX0_4F"], 0.0, 0.0, 0.0, 1.0)
        self.mthdf(s, M["VERTEX_TX1_4F"], 0.0, 0.0, 0.0, 1.0)
        self.mthdf(s, M["VERTEX_FOG_1F"], 0.0)
        self.mthd(s, M["EDGEFLAG_ENABLE"], 1)

    def set_render_target(self, offset, pitch, w, h, fmt="A8R8G8B8"):
        """Mesa nv10_state_fb.c nv10_emit_framebuffer / nv10_emit_scissor / nv10_emit_viewport."""
        s, M = SUBC_3D, C3D
        for _ in range(6):                                      # "nv11 seems to get sad" without these
            self.mthd(s, M_NOP, 0)
        self.mthd(s, M["RT_FORMAT"], RT_TYPE_LINEAR | RT_COLOR[fmt], (pitch << 16) | pitch, offset)
        self.mthd(s, M["RT_HORIZ"], (w << 16) | 0, (h << 16) | 0)
        self.mthd(s, M["VIEWPORT_CLIP_HORIZ"], ((w - 1) << 16) | 0x08000800)
        self.mthd(s, M["VIEWPORT_CLIP_VERT"], ((h - 1) << 16) | 0x08000800)

    def upload_texture(self, unit, w, h, texels, fmt="A8R8G8B8_RECT", offset=None, pitch=None):
        """Write texels (row-major list of ints in the format's size) to VRAM via BAR1; swizzles POT formats.
        Returns (offset, pitch). Texture upload needs no engine: the host writes VRAM directly."""
        code, cpp, rect = TEX_FMT[fmt]
        offset = TEX_VRAM[unit] if offset is None else offset
        if rect:
            pitch = pitch or ((w * cpp + 63) & ~63)
            data = bytearray(pitch * h)
            for y in range(h):
                for x in range(w):
                    data[y * pitch + x * cpp:(y * pitch + x * cpp) + cpp] = \
                        texels[y * w + x].to_bytes(cpp, "little")
        else:
            assert w & (w - 1) == 0 and h & (h - 1) == 0, "POT formats need power-of-two sizes"
            pitch = w * cpp
            data = bytearray(w * h * cpp)
            for y in range(h):
                for x in range(w):
                    i = swizzle_offset(x, y, w, h) * cpp
                    data[i:i + cpp] = texels[y * w + x].to_bytes(cpp, "little")
        data += bytes(-len(data) % 4)
        self.fb_write(offset, struct.unpack(f"<{len(data) // 4}I", data))
        return offset, pitch

    def upload_palette(self, colors, offset=PALETTE_VRAM):
        """256 A8R8G8B8 entries for INDEX8 textures. UNVERIFIED layout (see the guide)."""
        self.fb_write(offset, list(colors) + [0] * (256 - len(colors)))
        return offset

    def set_texture(self, unit, offset, w, h, fmt="A8R8G8B8_RECT", pitch=None, nearest=True, palette=None):
        """Mesa nv10_state_tex.c nv10_emit_tex_obj; xf86-video-nouveau nv10_exa.c setup_texture."""
        s, M = SUBC_3D, C3D
        code, cpp, rect = TEX_FMT[fmt]
        lw, lh = max(w - 1, 0).bit_length(), max(h - 1, 0).bit_length()
        tf = (0x3 << 28) | (0x3 << 24) | (lh << 20) | (lw << 16) | (1 << 12) | (5 << 4) | code | 0x1   # DMA0
        self.mthd(s, M["TEX_OFFSET"] + 4 * unit, offset)
        self.mthd(s, M["TEX_FORMAT"] + 4 * unit, tf)
        if rect:
            pitch = pitch or ((w * cpp + 63) & ~63)
            self.mthd(s, M["TEX_NPOT_PITCH"] + 4 * unit, pitch << 16)
            self.mthd(s, M["TEX_NPOT_SIZE"] + 4 * unit, (((w + 1) & ~1) << 16) | h)
        self.mthd(s, M["TEX_FILTER"] + 4 * unit, 0x11000000 if nearest else 0x22000000)
        if palette is not None:
            self.mthd(s, M["TEX_PALETTE_OFFSET"] + 4 * unit, palette)
        self.mthd(s, M["TEX_MATRIX_ENABLE"] + 4 * unit, 0)
        self.mthd(s, M["TEX_ENABLE"] + 4 * unit, 0x40000000)

    def disable_texture(self, unit):
        self.mthd(SUBC_3D, C3D["TEX_ENABLE"] + 4 * unit, 0)

    def set_combiners(self, mode="modulate", const0=0, const1=0):
        """Program both general combiners and the final combiner.
          'const'    : out = const0 (a 3D clear)
          'tex0'     : out = tex0
          'modulate' : out = tex0 * tex1 per channel (RGB and A)
          'dot3'     : out.rgb = (dot(2*tex0-1, 2*tex1-1) + 1) / 2, out.a = 1   (signed DOT3, re-biased)
        Encoding: Mesa nv10_state_frag.c (setup_combiner, nv10_get_final_combiner, nv10_emit_tex_env)."""
        s, M = SUBC_3D, C3D
        A = USE_ALPHA
        if mode == "const":
            ia0 = rc_inputs(rc_in(RC_CONST0, A), ONE_A)
            ic0 = rc_inputs(rc_in(RC_CONST0), ONE)
            oa0 = oc0 = RC_OUT_AB_SPARE0
            ia1 = ic1 = oa1 = 0
            oc1 = RC_OUT_COUNT_1
        elif mode == "tex0":
            ia0 = rc_inputs(rc_in(RC_TEX0, A), ONE_A)
            ic0 = rc_inputs(rc_in(RC_TEX0), ONE)
            oa0 = oc0 = RC_OUT_AB_SPARE0
            ia1 = ic1 = oa1 = 0
            oc1 = RC_OUT_COUNT_1
        elif mode == "modulate":
            ia0 = rc_inputs(rc_in(RC_TEX0, A), rc_in(RC_TEX1, A))
            ic0 = rc_inputs(rc_in(RC_TEX0), rc_in(RC_TEX1))
            oa0 = oc0 = RC_OUT_AB_SPARE0
            ia1 = ic1 = oa1 = 0
            oc1 = RC_OUT_COUNT_1
        elif mode == "dot3":
            ic0 = rc_inputs(rc_in(RC_TEX0, mapping=MAP_EXPAND_NORMAL), rc_in(RC_TEX1, mapping=MAP_EXPAND_NORMAL))
            oc0 = RC_OUT_AB_SPARE0 | RC_OUT_AB_DOT                  # spare0.rgb = dot (signed, clamped [-1,1])
            ia0, oa0 = rc_inputs(ONE_A, ONE_A), RC_OUT_AB_SPARE0     # spare0.a = 1
            # combiner 1: spare0 = spare0 * 0.5 + 1 * 0.5
            ic1 = rc_inputs(rc_in(RC_SPARE0, mapping=MAP_SIGNED_IDENTITY), HALF, ONE, HALF)
            oc1 = RC_OUT_SUM_SPARE0 | RC_OUT_COUNT_2
            ia1, oa1 = rc_inputs(rc_in(RC_SPARE0, A), ONE_A), RC_OUT_AB_SPARE0
        else:
            raise ValueError(mode)
        self.mthd(s, M["RC_IN_ALPHA"], ia0, ia1, ic0, ic1, const0, const1)     # IN_ALPHA, IN_RGB, RC_COLOR
        self.mthd(s, M["RC_OUT_ALPHA"], oa0, oa1, oc0, oc1, FINAL0_SPARE0, FINAL1_SPARE0_ALPHA)

    def set_blend(self, mode="off"):
        """'off', 'add' (ONE, ONE, FUNC_ADD: dst = sat(src + dst)), 'max', 'min', 'rsub' (dst - src)."""
        s, M = SUBC_3D, C3D
        if mode == "off":
            self.mthd(s, M["BLEND_FUNC_ENABLE"], 0)
            return
        eq = {"add": 0x8006, "min": 0x8007, "max": 0x8008, "sub": 0x800A, "rsub": 0x800B}[mode]
        self.mthd(s, M["BLEND_FUNC_SRC"], 1, 1)
        self.mthd(s, M["BLEND_EQUATION"], eq)
        self.mthd(s, M["BLEND_FUNC_ENABLE"], 1)

    def draw_quad(self, x0, y0, x1, y1, t0=None, t1=None):
        """Screen-space quad (pixels; projection identity, translate -2048: xf86-video-nouveau NV10EXAComposite).
        t0/t1: (s0, t0, s1, t1) texture coordinates for the corners (texels for RECT formats, 0..1 for POT)."""
        s, M = SUBC_3D, C3D
        t0 = t0 or (0.0, 0.0, 0.0, 0.0)
        t1 = t1 or (0.0, 0.0, 0.0, 0.0)
        corners = [(x0, y0, 0, 1), (x1, y0, 2, 1), (x1, y1, 2, 3), (x0, y1, 0, 3)]
        self.mthd(s, M["VERTEX_BEGIN_END"], PRIM_QUADS)
        for x, y, si, ti in corners:
            self.mthdf(s, M["VERTEX_TX0_2F"], t0[si], t0[ti])
            self.mthdf(s, M["VERTEX_TX1_2F"], t1[si], t1[ti])
            self.mthdf(s, M["VERTEX_POS_3F"], x, y, 0.0)       # position last: emits the vertex
        self.mthd(s, M["VERTEX_BEGIN_END"], 0)

    def extend_push_dma(self, size):
        """Grow the pushbuffer ctxdma (H_PUSH, based at PUSH_VRAM) to `size` bytes, so command segments kept in VRAM
        above the ring can be JUMPed to (exec/nv11card.py ResidentNv11Card). The ring itself is unchanged (it still
        wraps at PUSH_SIZE). MEASURED: changing the ctxdma after make_channel() has no effect (PFIFO keeps the limit
        it fetched; a JUMP past it gives DMA_PUSHER MEM_FAULT), so this sets the size the ctxdma is created with:
        call it BEFORE bring_up()."""
        self.push_dma_size = size

    # ---- one-call bring-up --------------------------------------------------------------------------------------
    def bring_up(self):
        self.detect()
        self.init_engines()
        self.create_objects()
        self.make_channel()
        self.check_errors()


# --------------------------------------------------------------------------------------------------------------
# Self test
# --------------------------------------------------------------------------------------------------------------
W = H = 256
PITCH = W * 4


def tex0_pattern():
    return [0xFF000000 | (x << 16) | (y << 8) | ((x ^ y) & 0xFF) for y in range(H) for x in range(W)]


def tex1_pattern():
    out = []
    for y in range(H):
        for x in range(W):
            v = (x * 37 + y * 101) & 0xFF
            out.append((((255 - v) & 0xFF) << 24) | (v << 16) | (((v * 3) & 0xFF) << 8) | 0x80)
    return out


def chans(p):
    return [(p >> s) & 0xFF for s in (16, 8, 0, 24)]          # r, g, b, a


def pack(r, g, b, a):
    return (a << 24) | (r << 16) | (g << 8) | b


def expect_modulate(a, b):
    return pack(*[(x * y + 127) // 255 for x, y in zip(chans(a), chans(b))])


def expect_dot3(a, b):
    ca, cb = chans(a), chans(b)
    d = sum((2 * ca[i] / 255 - 1) * (2 * cb[i] / 255 - 1) for i in range(3))
    d = max(-1.0, min(1.0, d))
    v = round((d * 0.5 + 0.5) * 255)
    return pack(v, v, v, 255)


def compare(gpu, offset, expect, tol, full, label):
    pts = [(x, y) for y in range(H) for x in range(W)] if full else \
          [(x, y) for y in range(0, H, 37) for x in range(0, W, 29)] + [(0, 0), (W - 1, H - 1), (W - 1, 0), (0, H - 1)]
    bad = 0
    first = []
    for x, y in pts:
        got = gpu.fb_read(offset + y * PITCH + 4 * x)[0]
        want = expect(x, y)
        if any(abs(g - w) > tol for g, w in zip(chans(got), chans(want))):
            bad += 1
            if len(first) < 5:
                first.append(f"({x},{y}) got {got:08X} want {want:08X}")
    print(f"  {label}: {len(pts) - bad}/{len(pts)} pixels within +-{tol}" + ("" if not bad else
          "  e.g. " + "; ".join(first)))
    return bad == 0


def selftest(gpu, dry, stage=99, full=False):
    ok = True
    if gpu.vram_size is None:
        gpu.detect()
    gpu.note("\n######## stage 1: status reads only")
    for r in (PMC_INTR_0, PFIFO_INTR_0, PGRAPH_INTR, PGRAPH_STATUS, PFIFO_CACHE1_PUSH1, PFIFO_MODE):
        gpu.rd(r)
    if stage <= 1:
        return True

    gpu.note("\n######## stage 2: engines, RAMIN, channel; first fence")
    gpu.init_engines()
    gpu.create_objects()
    gpu.make_channel()
    gpu.sync()                       # an empty fence: PFIFO pulls and the puller sets REF
    if stage <= 2:
        return True

    gpu.note("\n######## stage 3: 2D solid fill 256x256 via NV04 GDI rect (class 0x4A) into the RT")
    gpu.init_2d()
    gpu.fill_rect_2d(RT_VRAM, PITCH, 0, 0, W, H, 0xFF204060)
    gpu.sync()
    if not dry:
        ok &= compare(gpu, RT_VRAM, lambda x, y: 0xFF204060, 0, full, "2D fill")
    if stage <= 3:
        return ok

    gpu.note("\n######## stage 4: 3D clear: quad with the combiners outputting constant colour 0")
    gpu.init_3d()
    gpu.set_render_target(RT_VRAM, PITCH, W, H)
    gpu.disable_texture(0)
    gpu.disable_texture(1)
    gpu.set_combiners("const", const0=0x80402010)
    gpu.set_blend("off")
    gpu.draw_quad(0, 0, W, H)
    gpu.sync()
    if not dry:
        ok &= compare(gpu, RT_VRAM, lambda x, y: 0x80402010, 1, full, "3D clear")
    if stage <= 4:
        return ok

    gpu.note("\n######## stage 5: textured quad, out = tex0 * tex1 (A8R8G8B8_RECT, NEAREST)")
    t0, t1 = tex0_pattern(), tex1_pattern()
    o0, p0 = gpu.upload_texture(0, W, H, t0)
    o1, p1 = gpu.upload_texture(1, W, H, t1)
    gpu.set_texture(0, o0, W, H, pitch=p0)
    gpu.set_texture(1, o1, W, H, pitch=p1)
    gpu.set_combiners("modulate")
    tc = (0.0, 0.0, float(W), float(H))
    gpu.draw_quad(0, 0, W, H, tc, tc)
    gpu.sync()
    if not dry:
        ok &= compare(gpu, RT_VRAM, lambda x, y: expect_modulate(t0[y * W + x], t1[y * W + x]), 2, full,
                      "tex0*tex1")
    if stage <= 5:
        return ok

    gpu.note("\n######## stage 6: the same quad again with additive blending (ONE, ONE)")
    gpu.set_blend("add")
    gpu.draw_quad(0, 0, W, H, tc, tc)
    gpu.sync()
    gpu.set_blend("off")
    if not dry:
        def twice(x, y):
            m = expect_modulate(t0[y * W + x], t1[y * W + x])
            return pack(*[min(255, 2 * c) for c in chans(m)])
        ok &= compare(gpu, RT_VRAM, twice, 3, full, "additive")
    if stage <= 6:
        return ok

    gpu.note("\n######## stage 7: signed DOT3 of tex0 and tex1, re-biased by the second combiner")
    gpu.set_combiners("dot3")
    gpu.draw_quad(0, 0, W, H, tc, tc)
    gpu.sync()
    if not dry:
        ok &= compare(gpu, RT_VRAM, lambda x, y: expect_dot3(t0[y * W + x], t1[y * W + x]), 4, full, "dot3")
    return ok


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--dry-run", action="store_true", help="print accesses, touch nothing (default)")
    g.add_argument("--teensy", action="store_true", help="run on the card through the Teensy link")
    g.add_argument("--jtag", action="store_true", help="run on the card over JTAG")
    ap.add_argument("-o", "--out", help="dry run: write the log here")
    ap.add_argument("--stage", type=int, default=99)
    ap.add_argument("--full", action="store_true", help="compare all 65536 pixels (slow: 4 us a read)")
    a = ap.parse_args()

    if not (a.teensy or a.jtag):
        out = open(a.out, "w") if a.out else sys.stdout
        card = DryRunCard(out)
        gpu = Nv11(card, log=lambda s: print(s, file=out))
        selftest(gpu, dry=True, stage=a.stage)
        card.close()
        if a.out:
            out.close()
            print(f"dry run written to {a.out}")
        return

    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "host"))
    if a.teensy:
        import teensy
        link = teensy.TeensyLink()
        if not link.enable(True) & 2:
            sys.exit("Teensy link would not enable")
        card = teensy.TeensyAgp(link)
    else:
        import agp
        link = agp.JtagLink()
        card = agp.Agp(link)
    try:
        gpu = Nv11(card)
        ok = selftest(gpu, dry=False, stage=a.stage, full=a.full)
        errs = gpu.check_errors()
        print("errors latched: " + ("; ".join(errs) if errs else "none"))
        print("SELFTEST " + ("PASSED" if ok else "FAILED"))
    except GpuError as e:
        print(f"GPU error: {e}")
        sys.exit(1)
    finally:
        link.close()


if __name__ == "__main__":
    main()
