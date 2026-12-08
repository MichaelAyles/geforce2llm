"""Texture units of the celsius engine: format decode, texel addressing (linear RECT and swizzled POT), wrap modes,
nearest filtering, INDEX8 palettes. Every fetch also returns the byte addresses it read, for the hazard checks.

Status of each piece (see README accuracy table):
  MEASURED  A8R8G8B8_RECT (texel units, pitch any multiple of 64, 2048 wide), INDEX8 POT swizzled through an
            A8R8G8B8 palette (normalised coordinates, REPEAT and CLAMP_TO_EDGE), I8_RECT (index in the blue byte),
            NEAREST = floor, TEX_OFFSET 128-aligned, RECT height 2048 rejected.
  ASSUMED   the other formats' bit expansion (replication), MIRRORED_REPEAT, CLAMP == CLAMP_TO_EDGE for NEAREST,
            I8/L8 channel replication, the alpha of I8_RECT.
"""
import numpy as np

from common import SimUnsupported

# code (TEX_FORMAT bits 11:7 << 7) -> (name, bytes per texel, rect, verified)
FORMATS = {
    0x000: ("L8", 1, False, False), 0x080: ("I8", 1, False, False), 0x100: ("A1R5G5B5", 2, False, False),
    0x200: ("A4R4G4B4", 2, False, False), 0x280: ("R5G6B5", 2, False, False), 0x300: ("A8R8G8B8", 4, False, False),
    0x380: ("X8R8G8B8", 4, False, False), 0x580: ("INDEX8", 1, False, True),
    0x800: ("A1R5G5B5_RECT", 2, True, False), 0x880: ("R5G6B5_RECT", 2, True, False),
    0x900: ("A8R8G8B8_RECT", 4, True, True), 0x980: ("I8_RECT", 1, True, True),
}
WRAP = {1: "repeat", 2: "mirror", 3: "edge", 5: "clamp"}


def spread(v):
    v = v.astype(np.int64)
    v = (v | (v << 8)) & 0x00FF00FF
    v = (v | (v << 4)) & 0x0F0F0F0F
    v = (v | (v << 2)) & 0x33333333
    return (v | (v << 1)) & 0x55555555


def swizzle(x, y, lw, lh):
    """texel index in an NV04-family swizzled POT surface (nv11.swizzle_offset, vectorised)."""
    k = min(lw, lh)
    km = (1 << k) - 1
    m = spread(x & km) | (spread(y & km) << 1)
    return m + ((((y >> k) << (lw - k)) + (x >> k)) << (2 * k))


def wrap(i, n, mode, what):
    if mode == "repeat":
        if n & (n - 1):
            raise SimUnsupported(f"{what}: REPEAT on a non-power-of-two size {n}")
        return i & (n - 1)
    if mode == "mirror":
        if n & (n - 1):
            raise SimUnsupported(f"{what}: MIRRORED_REPEAT on a non-power-of-two size {n}")
        p = i & (2 * n - 1)
        return np.where(p >= n, 2 * n - 1 - p, p)
    return np.clip(i, 0, n - 1)


class Unit:
    """The texture state of one unit, decoded from the celsius method values at draw time."""

    def __init__(self, k, st, dma_base, unverified):
        self.k = k
        off, fmt = st["offset"], st["format"]
        self.fmt_word = fmt
        code = fmt & 0xF80
        if code not in FORMATS:
            raise SimUnsupported(f"texture unit {k}: format code {code:#x} (TEX_FORMAT {fmt:#010x}) not modelled")
        self.name, self.cpp, self.rect, verified = FORMATS[code]
        if not verified:
            unverified.add(f"texture format {self.name}")
        dma = fmt & 3
        if dma not in (1, 2):
            raise SimUnsupported(f"texture unit {k}: DMA select {dma} in TEX_FORMAT")
        self.base = dma_base[dma - 1] + off
        self.lw, self.lh = (fmt >> 16) & 0xF, (fmt >> 20) & 0xF
        ws, wt = (fmt >> 24) & 0xF, (fmt >> 28) & 0xF
        if ws not in WRAP or wt not in WRAP:
            raise SimUnsupported(f"texture unit {k}: wrap mode {ws}/{wt} (CLAMP_TO_BORDER or unknown)")
        self.ws, self.wt = WRAP[ws], WRAP[wt]
        if "mirror" in (self.ws, self.wt):
            unverified.add("MIRRORED_REPEAT wrap")
        filt = st["filter"]
        if (filt >> 24) & 0xFF != 0x11:
            raise SimUnsupported(f"texture unit {k}: TEX_FILTER {filt:#010x}: only NEAREST/NEAREST is modelled")
        if self.rect:
            sz = st["npot_size"]
            self.w, self.h = sz >> 16, sz & 0xFFFF
            self.pitch = st["npot_pitch"] >> 16
        else:
            self.w, self.h = 1 << self.lw, 1 << self.lh
            self.pitch = None
        self.palette = st["palette"]
        if self.name == "INDEX8" and self.palette & 0x3F:
            unverified.add("TEX_PALETTE_OFFSET low bits set")

    def texel_index(self, s, t):
        """(s, t) float arrays -> integer texel coordinates after wrap"""
        if self.rect:
            i, j = np.floor(s), np.floor(t)
        else:
            i, j = np.floor(s * self.w), np.floor(t * self.h)
        i = np.clip(i, -(1 << 30), 1 << 30).astype(np.int64)
        j = np.clip(j, -(1 << 30), 1 << 30).astype(np.int64)
        return wrap(i, self.w, self.ws, f"unit {self.k} s"), wrap(j, self.h, self.wt, f"unit {self.k} t")

    def fetch(self, vram, vram32, s, t):
        """-> (texels (n, 4) int32 BGRA, [(byte address array, bytes per access), ...] every read made)"""
        i, j = self.texel_index(s, t)
        if self.rect:
            addr = self.base + j * self.pitch + i * self.cpp
        else:
            addr = self.base + swizzle(i, j, self.lw, self.lh) * self.cpp
        n = len(addr)
        out = np.empty((n, 4), np.int32)
        reads = [(addr, self.cpp)]
        nm = self.name
        if self.cpp == 4:
            if self.base & 3:
                raise SimUnsupported("4-byte texels at a misaligned address")
            v = vram32[addr >> 2].astype(np.int64)
            for c in range(4):
                out[:, c] = (v >> (8 * c)) & 255
            if nm == "X8R8G8B8":
                out[:, 3] = 255
        elif self.cpp == 1:
            b = vram[addr].astype(np.int32)
            if nm == "INDEX8":
                pal_addr = (self.palette & ~3) + 4 * b.astype(np.int64)
                v = vram32[pal_addr >> 2].astype(np.int64)
                for c in range(4):
                    out[:, c] = (v >> (8 * c)) & 255
                reads.append((pal_addr, 4))
            elif nm in ("I8", "I8_RECT"):
                out[:] = b[:, None]
            elif nm == "L8":
                out[:, 0:3] = b[:, None]
                out[:, 3] = 255
        else:
            v = (vram[addr].astype(np.int32) | (vram[addr + 1].astype(np.int32) << 8))
            if nm.startswith("R5G6B5"):
                r, g, bl = v >> 11 & 31, v >> 5 & 63, v & 31
                out[:, 2], out[:, 1], out[:, 0] = (r << 3) | (r >> 2), (g << 2) | (g >> 4), (bl << 3) | (bl >> 2)
                out[:, 3] = 255
            elif nm.startswith("A1R5G5B5"):
                r, g, bl = v >> 10 & 31, v >> 5 & 31, v & 31
                out[:, 2], out[:, 1], out[:, 0] = (r << 3) | (r >> 2), (g << 3) | (g >> 2), (bl << 3) | (bl >> 2)
                out[:, 3] = np.where(v & 0x8000, 255, 0)
            else:                                           # A4R4G4B4
                for c, sh in ((0, 0), (1, 4), (2, 8), (3, 12)):
                    q = (v >> sh) & 15
                    out[:, c] = q * 17
        return out, reads
