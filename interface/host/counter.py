#!/usr/bin/env python3
"""A counter on the card's screen, counting up as fast as the link redraws it: a live check of the video path.

  counter.py [--mode 101] [--seconds N]

Needs the Teensy's post firmware with the card POSTed by teensy_post.py (it sets the VBE mode through the
Teensy-held BIOS state). Each update draws the number with Pillow and sends the band of rows it sits in to the
linear framebuffer as one burst (FPGA build 7). The line under it shows updates per second. Ctrl-C to stop.
"""
import argparse
import sys
import time
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parent))
import teensy  # noqa: E402
from teensy_post import PostLink  # noqa: E402

LFB = 0xD0000000
MODES = {0x101: (640, 480), 0x103: (800, 600), 0x105: (1024, 768)}     # 8 bits per pixel


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", type=lambda v: int(v, 16), default=0x101, choices=list(MODES))
    ap.add_argument("--seconds", type=float, default=0, help="stop after this long (0: run until Ctrl-C)")
    a = ap.parse_args()
    w, h = MODES[a.mode]
    t = teensy.TeensyLink()
    try:
        if not t.enable(True) & 2:
            sys.exit("Teensy link would not enable (READY not up)")
        r = PostLink(t).int_call(0x10, eax=0x4F02, ebx=0x4000 | a.mode)     # LFB, clear
        if r["eax"] & 0xFFFF != 0x004F:
            sys.exit(f"VBE 4F02 {a.mode:03X} failed: AX={r['eax'] & 0xFFFF:04X} (POSTed with teensy_post.py?)")
        card = teensy.TeensyAgp(t)
        card.io_write(0x3C8, 0, 1)                                           # DAC: 0 black, 1 white, 2 grey
        for rgb in ((0, 0, 0), (63, 63, 63), (30, 40, 63)):
            for v in rgb:
                card.io_write(0x3C9, v, 1)
        big = ImageFont.truetype("/usr/share/fonts/google-noto/NotoSansMono-Bold.ttf", h // 3)
        small = ImageFont.truetype("/usr/share/fonts/google-noto/NotoSansMono-Bold.ttf", h // 20)
        top, band = h // 4, h // 2                                            # rows redrawn each update
        n, t0, rate, last = 0, time.time(), 0.0, time.time()
        while not a.seconds or time.time() - t0 < a.seconds:
            img = Image.new("L", (w, band), 0)
            d = ImageDraw.Draw(img)
            d.text((w // 2, band * 2 // 5), str(n), font=big, fill=1, anchor="mm")
            d.text((w // 2, band - h // 20), f"{rate:5.1f} updates/s, {w}x{band // 1} px each", font=small,
                   fill=2, anchor="mm")
            px = img.tobytes()
            card.burst32(LFB + top * w, list(memoryview(px).cast("I")))
            n += 1
            if n % 10 == 0:
                card.flush()                                                  # keep the PC within a few frames
                now = time.time()
                rate, last = 10 / (now - last), now
    except KeyboardInterrupt:
        pass
    finally:
        t.close()


if __name__ == "__main__":
    main()
