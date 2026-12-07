#!/usr/bin/env python3
"""Set the video mode the Doom firmware (teensy/src/doom) draws into: VBE mode 0x101, 640x480 at 8 bits a pixel
with the linear framebuffer, and clear the screen.

  doom_mode.py                 set mode 0x101 and clear the framebuffer
  doom_mode.py --doublescan    also double every scan line in the CRTC (640x240 effective), for the firmware's
                               DOOM_VIDEO_MODE=2 (2x1: half the writes of 2x2). Untested on this card.
  doom_mode.py --teensy-post   the card was POSTed by the Teensy's post firmware (teensy_post.py), which still
                               runs: the mode is set through its BIOS state instead of the PC's emulator

Run with the bridge firmware on the Teensy (pio run -e bridge -t upload) and the card POSTed since its last reset
(post.py --teensy), or with the post firmware after teensy_post.py (--teensy-post); then load the Doom firmware
(pio run -e doom -t upload). The mode is set the way show.py does it: the video BIOS's int 10h 4F02 (BX = 0xC000 |
mode: linear framebuffer, memory not cleared by the BIOS) run in the emulator from the memory image post.py saved. The firmware assumes the framebuffer at 0xD0000000 with a pitch
of 640 and the DAC in 6-bit mode (the VBE default); this checks the first two against the mode's VBE info.
"""
import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import agp  # noqa: E402
import teensy  # noqa: E402

MODE = 0x101
FB_BASE = 0xD0000000         # teensy/src/doom/doom_platform.h DG_FB_BASE
PITCH, HEIGHT = 640, 480


def set_mode_pc(card):
    """int 10h 4F02 in the PC's emulator (post.py's Machine) from the state post.py saved, as show.py does."""
    from post import HERE, Machine
    from show import vbe_modes
    from unicorn.x86_const import UC_X86_REG_AX, UC_X86_REG_BX
    if card.cfg_read(0x04).rdata & 0x3 != 0x3:
        sys.exit("memory/IO decode is off: the card has been reset since the POST (post.py --teensy)")
    m = Machine(card, (HERE / "vbios/ms8816.rom").read_bytes(), None, False)
    s = (HERE / "vbios/state_after_post.bin").read_bytes()
    m.uc.mem_write(0, s[:0xA0000])
    m.uc.mem_write(0xC0000, s[0xA0000:])

    mi = next((x for x in vbe_modes(m) if x["mode"] == MODE), None)
    if not mi:
        sys.exit(f"mode {MODE:03X} is not in the card's VBE mode list")
    print(f"mode {MODE:03X}: {mi['x']}x{mi['y']}, {mi['bpp']} bpp, pitch {mi['pitch']}, LFB 0x{mi['lfb']:08X}")
    if (mi["x"], mi["y"], mi["bpp"], mi["pitch"], mi["lfb"]) != (640, 480, 8, PITCH, FB_BASE) or not mi["has_lfb"]:
        print(f"  WARNING: the Doom firmware assumes 640x480x8, pitch {PITCH}, LFB 0x{FB_BASE:08X}: "
              "change DG_FB_BASE / DG_FB_PITCH in teensy/src/doom/doom_platform.h")

    t0 = time.time()
    m.int_call(0x10, {UC_X86_REG_AX: 0x4F02, UC_X86_REG_BX: 0xC000 | MODE})
    ax = m.uc.reg_read(UC_X86_REG_AX) & 0xFFFF
    if ax != 0x004F:
        sys.exit(f"VBE 4F02 {MODE:03X} failed: AX={ax:04X}")
    card.flush()
    print(f"mode set in {time.time() - t0:.1f} s")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--doublescan", action="store_true", help="CRTC scan doubling (for DOOM_VIDEO_MODE=2)")
    ap.add_argument("--no-clear", action="store_true", help="leave the framebuffer as it is")
    ap.add_argument("--teensy-post", action="store_true", help="set the mode through the Teensy's post firmware")
    a = ap.parse_args()
    t = teensy.TeensyLink()
    try:
        if not t.enable(True) & 2:
            sys.exit("Teensy link would not enable (READY not up)")
        if a.teensy_post:
            from teensy_post import PostLink
            t0 = time.time()
            r = PostLink(t).int_call(0x10, eax=0x4F02, ebx=0xC000 | MODE)
            if r["eax"] & 0xFFFF != 0x004F:
                sys.exit(f"VBE 4F02 {MODE:03X} failed: AX={r['eax'] & 0xFFFF:04X} (POSTed with teensy_post.py?)")
            card = teensy.TeensyAgp(t)
            print(f"mode {MODE:03X} set in {time.time() - t0:.1f} s (Teensy-held BIOS state; LFB assumed at "
                  f"0x{FB_BASE:08X}, pitch {PITCH})")
        else:
            card = teensy.TeensyAgp(t)
            set_mode_pc(card)

        if a.doublescan:
            card.io_write(0x3D4, 0x09)
            v = card.io_read(0x3D5)
            card.io_write(0x3D5, v | 0x80)          # CR09 bit 7: scan doubling
            card.flush()
            print(f"CRTC 09h: {v:02X} -> {v | 0x80:02X} (scan doubling)")

        # colour 0 black, as Doom's palette has it, until the firmware loads the palette
        card.io_write(0x3C8, 0)
        for _ in range(3):
            card.io_write(0x3C9, 0)

        if not a.no_clear:
            t0 = time.time()
            for addr in range(FB_BASE, FB_BASE + PITCH * HEIGHT, 4):
                card.queue_write(agp.CMD["mem_write"], addr, 0, 0)
            card.flush()
            print(f"framebuffer cleared ({PITCH * HEIGHT // 4} writes) in {time.time() - t0:.1f} s, "
                  f"{card.stream_errors} bus errors")
    finally:
        t.close()


if __name__ == "__main__":
    main()
