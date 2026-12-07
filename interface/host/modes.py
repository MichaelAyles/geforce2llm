#!/usr/bin/env python3
"""Try display modes on a POSTed card, each filled with one solid colour, and grab a frame of each.

  modes.py                         the default list below
  modes.py 12 13 4F02:101          mode numbers (hex): plain ones through int 10h AH=00, 4F02:xxx through VBE
  modes.py --color 255,0,0         colour as 8-bit R,G,B (default red)
  modes.py 12 --text "hello world"  set the mode (clearing the screen) and print with the BIOS teletype instead

Needs the state saved by the last post.py run (vbios/state_after_post.bin) and the card still POSTed since then.
Every mode is set without clearing video memory (AL bit 7 / VBE BX bit 15), then all 256 DAC entries are
loaded with the same colour, so the whole active area shows that colour whatever the memory holds. That needs
no framebuffer writes at all, so each mode costs only the mode set itself.
"""
import argparse
import struct
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import agp  # noqa: E402
import grab  # noqa: E402
from post import HERE, Machine  # noqa: E402
from unicorn.x86_const import UC_X86_REG_AX, UC_X86_REG_BX  # noqa: E402

DEFAULT = ["12", "13", "4F02:101", "4F02:103", "4F02:105", "03"]
NAMES = {"03": "80x25 text, 720x400 @ 70 Hz", "12": "640x480x16 @ 60 Hz", "13": "320x200x256 (640x400 @ 70 Hz)",
         "4F02:101": "VBE 640x480x8", "4F02:103": "VBE 800x600x8", "4F02:105": "VBE 1024x768x8"}


def frame_stats(png):
    """Mean R, G, B of a captured frame (8-bit)."""
    out = subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-i", str(png), "-vf", "scale=64:36",
                          "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], capture_output=True, check=True).stdout
    n = len(out) // 3
    return tuple(round(sum(out[i::3]) / n) for i in range(3))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("modes", nargs="*", default=DEFAULT)
    ap.add_argument("--color", default="255,0,0")
    ap.add_argument("--out", default="/tmp", help="directory for the frames")
    ap.add_argument("--hold", type=float, default=2.0, help="seconds to let the capture chain lock before grabbing")
    ap.add_argument("--text", help="print this with int 10h AH=0Eh (the BIOS's own font) instead of the colour fill")
    ap.add_argument("--attr", type=lambda v: int(v, 0), default=0x0F, help="colour for --text (default white)")
    a = ap.parse_args()
    r, g, b = (int(x) >> 2 for x in a.color.split(","))           # DAC is 6 bits per channel
    dev = grab.find_device()
    link = agp.JtagLink()
    try:
        card = agp.Agp(link)
        if card.cfg_read(0x04).rdata & 0x3 != 0x3:
            sys.exit("memory/IO decode is off: the card has been reset since the POST (rerun post.py)")
        rom = (HERE / "vbios/ms8816.rom").read_bytes()
        m = Machine(card, rom, None, False)
        s = (HERE / "vbios/state_after_post.bin").read_bytes()
        m.uc.mem_write(0, s[:0xA0000])
        m.uc.mem_write(0xC0000, s[0xA0000:])
        for mode in a.modes:
            t = time.time()
            keep = 0 if a.text else 0x80                            # with --text, let the BIOS clear the screen
            if mode.upper().startswith("4F02:"):
                m.int_call(0x10, {UC_X86_REG_AX: 0x4F02, UC_X86_REG_BX: (keep << 8) | int(mode[5:], 16)})
                ax = m.uc.reg_read(UC_X86_REG_AX)
                status = "ok" if ax == 0x004F else f"failed, AX={ax:04X}"
            else:
                m.int_call(0x10, {UC_X86_REG_AX: keep | int(mode, 16)})
                status = "set"
            if a.text:
                for ch in a.text:                                     # teletype: AH=0E, AL=char, BL=colour
                    m.int_call(0x10, {UC_X86_REG_AX: 0x0E00 | ord(ch), UC_X86_REG_BX: a.attr})
                card.flush()
            else:
                card.io_write(0x3C6, 0xFF, 1)                        # pixel mask
                card.io_write(0x3C8, 0x00, 1)
                for _ in range(256):
                    for v in (r, g, b):
                        card.queue_write(agp.CMD["io_write"], 0x3C9, v << 8, 0xD)  # byte lane 1 (port 0x3C9)
                card.flush()
            dt = time.time() - t
            time.sleep(a.hold)
            png = Path(a.out) / f"mode_{mode.replace(':', '_')}.png"
            subprocess.run([sys.executable, str(Path(__file__).with_name("grab.py")), str(png)] +
                           (["--device", dev] if dev else []), check=True, capture_output=True)
            rgb = frame_stats(png)
            print(f"{mode:9s} {NAMES.get(mode.upper(), ''):32s} {status} in {dt:.0f} s; frame mean RGB {rgb}"
                  f"{'  <- picture' if max(rgb) > 30 else ''}  {png}", flush=True)
    finally:
        link.close()


if __name__ == "__main__":
    main()
