#!/usr/bin/env python3
"""Point the display at any part of VRAM, raw: the screen shows the bytes there as 8-bit palettised pixels.

  scanout.py --start 0x900000 [--pitch 640] [--palette diverging|gray|keep]
  scanout.py --pan 0x900000 0xC00000 --seconds 20      sweep the window through VRAM
  scanout.py --reset                                   back to the start of VRAM (where the VBE modes draw)

Needs an 8-bit mode already set (VBE 101h, 640x480x8: Doom and counter.py set it). Nothing is drawn: the CRTC is
simply told to fetch the frame from another address (PCRTC_START, BAR0 + 0x600800) with another line pitch
(CR13 + CR19[7:5] + CR42[6], in units of 8 bytes), so whatever the 3D engine does to that memory appears live.

Palettes for signed bytes (activations are stored as u - 128): 'diverging' is blue below 128, black at 128, red
above, brighter with magnitude; 'gray' is a plain ramp.
"""
import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import teensy  # noqa: E402

BAR0 = 0xE0000000
PCRTC_START = 0x600800


def crtc_w(card, i, v):
    card.io_write(0x3D4, i, 1)
    card.io_write(0x3D5, v, 1)


def crtc_r(card, i):
    card.io_write(0x3D4, i, 1)
    return card.io_read(0x3D5, 1)


def set_pitch(card, pitch):
    crtc_w(card, 0x1F, 0x57)                                  # unlock the NV extended CRTC registers
    q = pitch // 8
    crtc_w(card, 0x13, q & 0xFF)
    crtc_w(card, 0x19, (crtc_r(card, 0x19) & 0x1F) | (((q >> 8) & 7) << 5))
    crtc_w(card, 0x42, (crtc_r(card, 0x42) & ~0x40) | (((q >> 11) & 1) << 6))


def set_start(card, start):
    card.wr32(BAR0 + PCRTC_START, start & ~3)


def palette(card, kind):
    if kind == "keep":
        return
    card.io_write(0x3C6, 0xFF, 1)
    card.io_write(0x3C8, 0, 1)
    for i in range(256):
        if kind == "gray":
            r = g = b = i >> 2
        else:
            d = i - 128                                       # signed value of an S8 byte
            if kind == "sqrt":                                # small values visible: |d| 1 -> 6, 8 -> 16, 32 -> 32
                m = min(63, int(round(63 * (abs(d) / 128) ** 0.5)))
            else:
                m = min(63, abs(d) >> 1)
            r, g, b = (m, m // 3, 0) if d > 0 else (0, m // 3, m)
        for c in (r, g, b):
            card.queue_write(0x3, 0x3C9, c << 8, 0xD)          # IO write, byte lane 1
    card.flush()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--start", type=lambda v: int(v, 0))
    ap.add_argument("--pitch", type=int, default=640)
    ap.add_argument("--palette", default="keep", choices=["diverging", "gray", "keep"])
    ap.add_argument("--pan", nargs=2, type=lambda v: int(v, 0))
    ap.add_argument("--seconds", type=float, default=10)
    ap.add_argument("--reset", action="store_true")
    a = ap.parse_args()
    t = teensy.TeensyLink()
    try:
        if not t.enable(True) & 2:
            sys.exit("Teensy link would not enable")
        card = teensy.TeensyAgp(t)
        palette(card, a.palette)
        set_pitch(card, 640 if a.reset else a.pitch)
        if a.reset:
            set_start(card, 0)
        elif a.pan:
            t0 = time.time()
            while time.time() - t0 < a.seconds:
                f = (time.time() - t0) / a.seconds
                set_start(card, int(a.pan[0] + f * (a.pan[1] - a.pan[0])) // a.pitch * a.pitch)
                time.sleep(1 / 30)
        elif a.start is not None:
            set_start(card, a.start)
        print(f"scanout at 0x{card.rd32(BAR0 + PCRTC_START):08X}, pitch {a.pitch}")
    finally:
        t.close()


if __name__ == "__main__":
    main()
