"""The NV04-style 2D objects nv11.py uses for its first-light test: NV10_SURFACE_2D (0x62), GDI_RECTANGLE_TEXT (0x4A,
unclipped solid rectangles only) and IMAGE_BLIT (0x5F / 0x9F, SRCCOPY). MEASURED: the 256x256 GDI fill of the
self test (exact). Blit: ASSUMED (never run on the card)."""
import numpy as np

from common import SimUnsupported

SURF_CPP = {0x1: 1, 0x4: 2, 0xA: 4, 0xB: 4, 0x6: 4, 0x7: 4}     # Y8, R5G6B5, A8R8G8B8, Y32, X8R8G8B8 variants


class Surf2D:
    CLASS = 0x62

    def __init__(self, card):
        self.card = card
        self.m = {}

    def method(self, subc, mthd, data):
        if mthd < 0x100:
            return self.card.pgraph_illegal(subc, mthd, data)
        self.m[mthd] = data

    def geometry(self, which):
        fmt = self.m.get(0x300, 0xB)
        if fmt not in SURF_CPP:
            raise SimUnsupported(f"surf2d FORMAT {fmt:#x}")
        pitch = self.m.get(0x304, 0)
        dma = self.m.get(0x184 if which == "src" else 0x188)
        base = self.card.ctxdma_range(dma, "surf2d DMA_IMAGE", need=False)[0]
        if which == "src":
            return SURF_CPP[fmt], pitch & 0xFFFF, base + self.m.get(0x308, 0)
        return SURF_CPP[fmt], pitch >> 16, base + self.m.get(0x30C, 0)


class Gdi:
    CLASS = 0x4A

    def __init__(self, card):
        self.card = card
        self.m = {}
        self.point = 0

    def method(self, subc, mthd, data):
        if mthd < 0x100:
            return self.card.pgraph_illegal(subc, mthd, data)
        self.m[mthd] = data
        if 0x400 <= mthd < 0x480:
            if mthd & 4 == 0:
                self.point = data
            else:
                self.fill(self.point, data)
        elif mthd >= 0x480 and mthd not in (0x3FC,):
            self.card.unmodelled_method(self.CLASS, mthd, data)

    def fill(self, point, size):
        card = self.card
        if self.m.get(0x2FC, 3) != 3:
            raise SimUnsupported("GDI OPERATION other than SRCCOPY")
        surf = card.instance_object(self.m.get(0x198))
        if not isinstance(surf, Surf2D):
            raise SimUnsupported("GDI rectangle without a surf2d SURFACE")
        cpp, pitch, off = surf.geometry("dst")
        x, y, w, h = point >> 16, point & 0xFFFF, size >> 16, size & 0xFFFF
        color = self.m.get(0x3FC, 0)
        gen = card.begin_draw()
        for yy in range(y, y + h):
            a = off + yy * pitch + x * cpp
            card.note_write(np.arange(a, a + w * cpp, cpp), cpp, gen)
            if cpp == 4:
                card.vram32[a >> 2:(a >> 2) + w] = color
            elif cpp == 2:
                card.vram[a:a + 2 * w].view(np.uint16)[:] = color & 0xFFFF
            else:
                card.vram[a:a + w] = color & 0xFF


class Blit:
    CLASS = 0x5F

    def __init__(self, card, cls=0x5F):
        self.card = card
        self.CLASS = cls
        self.m = {}

    def method(self, subc, mthd, data):
        if mthd < 0x100:
            return self.card.pgraph_illegal(subc, mthd, data)
        self.m[mthd] = data
        if mthd == 0x308:
            self.blit(self.m.get(0x300, 0), self.m.get(0x304, 0), data)

    def blit(self, pin, pout, size):
        card = self.card
        card.unverified.add("2D IMAGE_BLIT")
        surf = card.instance_object(self.m.get(0x19C))
        if not isinstance(surf, Surf2D):
            raise SimUnsupported("blit without a surf2d SURFACES")
        cpp, sp, so = surf.geometry("src")
        _, dp, do = surf.geometry("dst")
        sx, sy, dx, dy = pin & 0xFFFF, pin >> 16, pout & 0xFFFF, pout >> 16
        w, h = size & 0xFFFF, size >> 16
        rows = [card.vram[so + (sy + r) * sp + sx * cpp: so + (sy + r) * sp + (sx + w) * cpp].copy() for r in range(h)]
        gen = card.begin_draw()
        for r in range(h):
            a = do + (dy + r) * dp + dx * cpp
            card.note_write(np.arange(a, a + w * cpp, cpp), cpp, gen)
            card.vram[a:a + w * cpp] = rows[r]
