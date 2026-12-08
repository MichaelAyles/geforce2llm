"""VGA / CRTC / DAC state and the picture the CRTC scans out, plus the capture chain's geometry.

What a frame is made of here (and what is MEASURED vs ASSUMED):
  * start address: PCRTC_START (BAR0 + 0x600800), bits 1:0 ignored. MEASURED (scanout.py, card_loop, Doom page
    flips). The VGA start address registers CR0C/CR0D are ignored (ASSUMED: NV's extended start supersedes them).
  * pitch: CR13 | CR19[7:5] << 8 | CR42[6] << 11, in 8-byte units. MEASURED (scanout.py, align test at 1664).
  * active width / height: CR01 (+ CR2D bit 1) and CR12 (+ CR07 bits 1, 6, + CR25 bit 1), the standard VGA
    fields plus nouveau's NV extension bits. The values below for each VBE mode are what a VGA-compatible BIOS
    programs (ASSUMED: we never ran the VBIOS mode set in the simulator; set_mode() loads them).
  * pixel depth: CR28[1:0] (1 = 8 bpp palettised, 2 = 16 bpp R5G6B5, 3 = 32 bpp).
  * 8 bpp colour: DAC entry & pixel mask (0x3C6), 6-bit components expanded as c << 2 | c >> 4 (the same as
    j3link_fake.c; the real DAC output is analog: the capture differs by a few levels, see compare_capture).
  * scan doubling: CR09 bit 7 or the max-scanline field (CR09[4:0]) repeat each line.
Capture chain (VGA -> HDMI converter -> MS2130, 1920x1080 frames): see CAPTURE_MAPS.
"""
import numpy as np

# VBE mode -> (width, height, bpp, pitch). 101h and 4145h/145h used on the card (Doom: 101h; LLM view: 145h).
VBE_MODES = {0x100: (640, 400, 8, 640), 0x101: (640, 480, 8, 640), 0x103: (800, 600, 8, 800),
             0x105: (1024, 768, 8, 1024), 0x107: (1280, 1024, 8, 1280), 0x145: (1600, 1200, 8, 1600),
             0x111: (640, 480, 16, 1280), 0x114: (800, 600, 16, 1600), 0x117: (1024, 768, 16, 2048),
             0x11A: (1280, 1024, 16, 2560), 0x146: (1600, 1200, 16, 3200), 0x112: (640, 480, 32, 2560),
             0x115: (800, 600, 32, 3200), 0x118: (1024, 768, 32, 4096)}

# Capture geometry: capture_x = ax * screen_x + bx, capture_y = ay * screen_y + by (1920x1080 capture frames).
# MEASURED 2026-12-07 at 1600x1200 (lastcall/align_fit.txt): no letterbox, all 1200 rows fill 1080, the
# right ~36 columns are cropped. For 640x480 the earlier photos were letterboxed 4:3 inside 16:9; the numbers
# below for 640x480 are that ASSUMPTION (1440x1080 centred), to be replaced by a fit (compare_capture --fit).
CAPTURE_MAPS = {(1600, 1200): (1.2271, 0.2, 0.8996, 0.4), (640, 480): (2.25, 240.0, 2.25, 0.0)}


class Vga:
    def __init__(self):
        self.cr = [0] * 256
        self.sr = [0] * 256
        self.gr = [0] * 256
        self.ar = [0] * 32
        self.cr_index = self.sr_index = self.gr_index = self.ar_index = 0
        self.ar_flip = False
        self.dac = np.zeros((256, 3), np.uint8)        # 6-bit components
        self.dac_w = self.dac_r = self.dac_sub = self.dac_rsub = 0
        self.pel_mask = 0xFF
        self.misc = 0x67
        self.retrace = 0
        self.set_mode(0x101)

    # ---- mode presets (what the VBIOS would leave) -------------------------------------------------------------
    def set_mode(self, mode):
        mode &= 0x1FF
        if mode not in VBE_MODES:
            raise ValueError(f"VBE mode {mode:#x} not in the simulator's table")
        w, h, bpp, pitch = VBE_MODES[mode]
        self.mode = mode
        cr = self.cr
        cr[0x01] = (w // 8 - 1) & 0xFF
        cr[0x2D] = (cr[0x2D] & 0xFD) | (((w // 8 - 1) >> 8 & 1) << 1)
        v = h - 1
        cr[0x12] = v & 0xFF
        cr[0x07] = (cr[0x07] & 0xBD) | ((v >> 8 & 1) << 1) | ((v >> 9 & 1) << 6)
        cr[0x25] = (cr[0x25] & 0xFD) | ((v >> 10 & 1) << 1)
        cr[0x09] = 0
        self.set_pitch(pitch)
        cr[0x28] = (cr[0x28] & 0xFC) | {8: 1, 16: 2, 32: 3}[bpp]
        self.depth16 = bpp == 16

    def set_pitch(self, pitch):
        q = pitch // 8
        self.cr[0x13] = q & 0xFF
        self.cr[0x19] = (self.cr[0x19] & 0x1F) | (((q >> 8) & 7) << 5)
        self.cr[0x42] = (self.cr[0x42] & 0xBF) | (((q >> 11) & 1) << 6)

    # ---- decoded geometry --------------------------------------------------------------------------------------
    def geometry(self):
        cr = self.cr
        w = ((cr[0x01] | ((cr[0x2D] >> 1 & 1) << 8)) + 1) * 8
        h = (cr[0x12] | ((cr[0x07] >> 1 & 1) << 8) | ((cr[0x07] >> 6 & 1) << 9) | ((cr[0x25] >> 1 & 1) << 10)) + 1
        pitch = (cr[0x13] | ((cr[0x19] >> 5) << 8) | ((cr[0x42] >> 6 & 1) << 11)) * 8
        rep = 2 if cr[0x09] & 0x80 else 1
        rep *= (cr[0x09] & 0x1F) + 1
        bpp = {1: 8, 2: 16, 3: 32}.get(cr[0x28] & 3, 8)
        return dict(w=w, h=h, pitch=pitch, line_repeat=rep, bpp=bpp)

    # ---- ports -------------------------------------------------------------------------------------------------
    def io_write(self, port, v):
        v &= 0xFF
        if port in (0x3D4, 0x3B4):
            self.cr_index = v
        elif port in (0x3D5, 0x3B5):
            self.cr[self.cr_index] = v
        elif port == 0x3C4:
            self.sr_index = v
        elif port == 0x3C5:
            self.sr[self.sr_index] = v
        elif port == 0x3CE:
            self.gr_index = v
        elif port == 0x3CF:
            self.gr[self.gr_index] = v
        elif port == 0x3C0:
            if not self.ar_flip:
                self.ar_index = v & 0x1F
            else:
                self.ar[self.ar_index] = v
            self.ar_flip = not self.ar_flip
        elif port == 0x3C2:
            self.misc = v
        elif port == 0x3C6:
            self.pel_mask = v
        elif port == 0x3C7:
            self.dac_r, self.dac_rsub = v, 0
        elif port == 0x3C8:
            self.dac_w, self.dac_sub = v, 0
        elif port == 0x3C9:
            self.dac[self.dac_w, self.dac_sub] = v & 0x3F
            self.dac_sub += 1
            if self.dac_sub == 3:
                self.dac_sub = 0
                self.dac_w = (self.dac_w + 1) & 0xFF

    def io_read(self, port):
        if port in (0x3D5, 0x3B5):
            return int(self.cr[self.cr_index])
        if port in (0x3D4, 0x3B4):
            return self.cr_index
        if port == 0x3C5:
            return int(self.sr[self.sr_index])
        if port == 0x3CF:
            return int(self.gr[self.gr_index])
        if port == 0x3C6:
            return self.pel_mask
        if port == 0x3C8:
            return self.dac_w
        if port == 0x3C9:
            v = int(self.dac[self.dac_r, self.dac_rsub])
            self.dac_rsub += 1
            if self.dac_rsub == 3:
                self.dac_rsub = 0
                self.dac_r = (self.dac_r + 1) & 0xFF
            return v
        if port == 0x3CC:
            return self.misc
        if port in (0x3DA, 0x3BA):                  # input status 1: toggle display-enable / retrace
            self.ar_flip = False
            self.retrace ^= 0x09
            return self.retrace
        return 0xFF

    # ---- the picture --------------------------------------------------------------------------------------------
    def palette_rgb(self):
        d = self.dac.astype(np.uint16)
        return ((d << 2) | (d >> 4)).astype(np.uint8)

    def frame(self, vram, start):
        """-> (h, w, 3) uint8 RGB: what the monitor shows (before the analog chain)"""
        g = self.geometry()
        w, h, pitch, rep, bpp = g["w"], g["h"], g["pitch"], g["line_repeat"], g["bpp"]
        start &= ~3
        rows = (h + rep - 1) // rep
        cpp = bpp // 8
        out = np.zeros((rows, w, 3), np.uint8)
        for y in range(rows):
            a = start + y * pitch
            line = vram[a:a + w * cpp]
            if len(line) < w * cpp:
                line = np.concatenate([line, np.zeros(w * cpp - len(line), np.uint8)])
            if bpp == 8:
                out[y] = self.palette_rgb()[line & self.pel_mask]
            elif bpp == 16:
                v = line.view(np.uint16).astype(np.int32)
                r, gg, b = v >> 11 & 31, v >> 5 & 63, v & 31
                out[y, :, 0], out[y, :, 1], out[y, :, 2] = (r << 3) | (r >> 2), (gg << 2) | (gg >> 4), (b << 3) | (b >> 2)
            else:
                px = line.reshape(w, 4)
                out[y, :, 0], out[y, :, 1], out[y, :, 2] = px[:, 2], px[:, 1], px[:, 0]
        if rep > 1:
            out = np.repeat(out, rep, 0)[:h]
        return out


def to_capture(img, cap_w=1920, cap_h=1080, amap=None):
    """Resample a screen image into capture coordinates (nearest), with the measured / assumed affine map.
    -> (cap_h, cap_w, 3) uint8 and a bool mask of capture pixels that show the screen."""
    h, w = img.shape[:2]
    ax, bx, ay, by = amap or CAPTURE_MAPS.get((w, h), (cap_h / h * 4 / 3 * h / w if w else 1, 0, cap_h / h, 0))
    X, Y = np.meshgrid(np.arange(cap_w), np.arange(cap_h))
    sx = np.floor((X + 0.5 - bx) / ax).astype(np.int64)
    sy = np.floor((Y + 0.5 - by) / ay).astype(np.int64)
    ok = (sx >= 0) & (sx < w) & (sy >= 0) & (sy < h)
    out = np.zeros((cap_h, cap_w, 3), np.uint8)
    out[ok] = img[sy[ok], sx[ok]]
    return out, ok
