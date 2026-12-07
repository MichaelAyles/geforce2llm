#!/usr/bin/env python3
"""Show a picture on the card: set a VESA (VBE) mode with a linear framebuffer and write the image into it.

  show.py --list                      the card's VBE modes (resolution, depth, pitch, framebuffer address)
  show.py --mode 115 photo.jpg        set VBE mode 0x115 and show the photo, scaled to fit (letterboxed)
  show.py --mode 115 photo.jpg --grab out.png

Runs over the Teensy link (teensy.py). The card must be POSTed (post.py --teensy) since its last reset; the BIOS
is run from the memory image post.py saved. Pixels go straight into BAR1 (the framebuffer) as 32-bit writes in
burst frames (FPGA build 7): one burst per run of contiguous rows. --single sends one frame per write instead.
"""
import argparse
import struct
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import agp  # noqa: E402
import teensy  # noqa: E402
from post import HERE, Machine  # noqa: E402
from unicorn.x86_const import UC_X86_REG_AX, UC_X86_REG_BX, UC_X86_REG_CX, UC_X86_REG_DI, UC_X86_REG_ES  # noqa: E402

BUF = 0x80000            # scratch for the VBE info blocks, in the emulator's RAM


def vbe_modes(m):
    uc = m.uc
    uc.mem_write(BUF, b"VBE2" + bytes(508))
    m.int_call(0x10, {UC_X86_REG_AX: 0x4F00, UC_X86_REG_ES: BUF >> 4, UC_X86_REG_DI: 0})
    if uc.reg_read(UC_X86_REG_AX) & 0xFFFF != 0x004F:
        sys.exit("VBE 4F00 failed")
    info = bytes(uc.mem_read(BUF, 512))
    off, seg = struct.unpack_from("<HH", info, 0x0E)
    modes, p = [], seg * 16 + off
    while True:
        (mode,) = struct.unpack("<H", bytes(uc.mem_read(p, 2)))
        if mode == 0xFFFF or len(modes) > 200:
            break
        modes.append(mode)
        p += 2
    out = []
    for mode in modes:
        uc.mem_write(BUF + 0x200, bytes(256))
        m.int_call(0x10, {UC_X86_REG_AX: 0x4F01, UC_X86_REG_CX: mode, UC_X86_REG_ES: (BUF + 0x200) >> 4,
                          UC_X86_REG_DI: 0})
        if uc.reg_read(UC_X86_REG_AX) & 0xFFFF != 0x004F:
            continue
        mi = bytes(uc.mem_read(BUF + 0x200, 256))
        attr, = struct.unpack_from("<H", mi, 0)
        pitch, xres, yres = struct.unpack_from("<HHH", mi, 0x10)
        bpp, model = mi[0x19], mi[0x1B]
        rs, rp, gs, gp, bs, bp = mi[0x1F:0x25]
        lfb, = struct.unpack_from("<I", mi, 0x28)
        out.append(dict(mode=mode, x=xres, y=yres, bpp=bpp, model=model, pitch=pitch, lfb=lfb,
                        has_lfb=bool(attr & 0x80), ok=bool(attr & 1), rgb=(rs, rp, gs, gp, bs, bp)))
    return out


def pack(img, mi):
    """Rows of 32-bit words for the framebuffer, in the mode's pixel format."""
    rs, rp, gs, gp, bs, bp = mi["rgb"]
    px = img.load()
    w, h = img.size
    rows = []
    for y in range(h):
        if mi["bpp"] == 32 or mi["bpp"] == 24 and mi["pitch"] >= 4 * w:
            row = [((px[x, y][0] >> (8 - rs)) << rp) | ((px[x, y][1] >> (8 - gs)) << gp) | ((px[x, y][2] >> (8 - bs)) << bp)
                   for x in range(w)]
        elif mi["bpp"] in (15, 16):
            p16 = [((px[x, y][0] >> (8 - rs)) << rp) | ((px[x, y][1] >> (8 - gs)) << gp) | ((px[x, y][2] >> (8 - bs)) << bp)
                   for x in range(w)]
            if len(p16) % 2:
                p16.append(0)
            row = [p16[i] | (p16[i + 1] << 16) for i in range(0, len(p16), 2)]
        else:
            sys.exit(f"{mi['bpp']} bits per pixel: not supported here (pick a 15/16/32-bit mode)")
        rows.append(row)
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("image", nargs="?")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--mode", type=lambda v: int(v, 16))
    ap.add_argument("--grab", metavar="PNG")
    ap.add_argument("--single", action="store_true", help="one frame per write (FPGA builds before 7)")
    a = ap.parse_args()
    t = teensy.TeensyLink()
    try:
        if not t.enable(True) & 2:
            sys.exit("Teensy link would not enable (READY not up)")
        card = teensy.TeensyAgp(t)
        if card.cfg_read(0x04).rdata & 0x3 != 0x3:
            sys.exit("memory/IO decode is off: the card has been reset since the POST (post.py --teensy)")
        m = Machine(card, (HERE / "vbios/ms8816.rom").read_bytes(), None, False)
        s = (HERE / "vbios/state_after_post.bin").read_bytes()
        m.uc.mem_write(0, s[:0xA0000])
        m.uc.mem_write(0xC0000, s[0xA0000:])
        modes = vbe_modes(m)
        if a.list or a.mode is None:
            for mi in modes:
                if mi["model"] in (4, 6) and mi["bpp"] >= 8:
                    print(f"  {mi['mode']:03X}  {mi['x']:4d}x{mi['y']:<4d} {mi['bpp']:2d} bpp  pitch {mi['pitch']:5d}  "
                          f"LFB 0x{mi['lfb']:08X}{'' if mi['has_lfb'] else ' (no LFB)'}{'' if mi['ok'] else ' (not supported)'}")
            if a.mode is None:
                return
        mi = next((x for x in modes if x["mode"] == a.mode), None)
        if not mi:
            sys.exit(f"mode {a.mode:03X} is not in the card's VBE mode list")
        from PIL import Image
        img = Image.open(a.image).convert("RGB")
        img.thumbnail((mi["x"], mi["y"]), Image.LANCZOS)
        canvas = Image.new("RGB", (mi["x"], mi["y"]))
        canvas.paste(img, ((mi["x"] - img.width) // 2, (mi["y"] - img.height) // 2))
        t0 = time.time()
        m.int_call(0x10, {UC_X86_REG_AX: 0x4F02, UC_X86_REG_BX: 0xC000 | a.mode})   # LFB, don't clear
        ax = m.uc.reg_read(UC_X86_REG_AX) & 0xFFFF
        if ax != 0x004F:
            sys.exit(f"VBE 4F02 {a.mode:03X} failed: AX={ax:04X}")
        card.flush()
        print(f"mode {a.mode:03X} ({mi['x']}x{mi['y']}, {mi['bpp']} bpp) set in {time.time() - t0:.1f} s")
        rows = pack(canvas, mi)
        t0 = time.time()
        n = 0
        if a.single:
            for y, row in enumerate(rows):
                base = mi["lfb"] + y * mi["pitch"]
                for i, w in enumerate(row):
                    card.queue_write(agp.CMD["mem_write"], base + 4 * i, w, 0)
                n += len(row)
        elif all(4 * len(r) == mi["pitch"] for r in rows):    # rows back to back: one burst for the lot
            words = [w for r in rows for w in r]
            card.burst32(mi["lfb"], words)
            n = len(words)
        else:
            for y, row in enumerate(rows):
                card.burst32(mi["lfb"] + y * mi["pitch"], row)
                n += len(row)
        card.flush()
        dt = time.time() - t0
        print(f"{n} writes ({4 * n / 1e6:.1f} MB) in {dt:.1f} s: {n / dt:,.0f} writes/s, "
              f"{card.stream_errors} bus errors")
    finally:
        t.close()
    if a.grab:
        subprocess.run([sys.executable, str(Path(__file__).with_name("grab.py")), a.grab], check=True)


if __name__ == "__main__":
    main()
