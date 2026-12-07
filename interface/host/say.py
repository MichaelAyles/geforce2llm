#!/usr/bin/env python3
"""Write text on the card's screen (VGA text mode 3, 80x25), with no emulator: straight into text memory.

  say.py "hello world"                  at the top left, white on black
  say.py --clear --row 12 --col 34 --attr 0x1F "hello world"
  say.py --grab frame.png "hello"       write, then capture a frame

The card must be POSTed and in mode 3 (post.py). Text memory is 0xB8000: one word per cell, character in the low
byte, attribute (background << 4 | foreground) in the high byte. Writes are streamed, so a full clear is one scan.
"""
import argparse
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import agp  # noqa: E402

COLS, ROWS, TEXT = 80, 25, 0xB8000


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("text")
    ap.add_argument("--row", type=int, default=0)
    ap.add_argument("--col", type=int, default=0)
    ap.add_argument("--attr", type=lambda s: int(s, 0), default=0x0F)
    ap.add_argument("--clear", action="store_true", help="blank the screen first (grey on black)")
    ap.add_argument("--grab", metavar="PNG", help="capture a frame afterwards")
    a = ap.parse_args()
    link = agp.JtagLink()
    try:
        card = agp.Agp(link)
        if card.cfg_read(0x04).rdata & 0x3 != 0x3:
            sys.exit("memory/IO decode is off: has the card been POSTed since its last reset? (post.py)")
        if a.clear:
            for i in range(0, COLS * ROWS, 2):                       # two cells per dword
                card.wr32(TEXT + 2 * i, 0x07200720)
        base = TEXT + 2 * (a.row * COLS + a.col)
        cells = [(a.attr << 8) | ord(c) for c in a.text]
        if len(cells) % 2:
            cells.append(None)
        for i in range(0, len(cells), 2):
            lo, hi = cells[i], cells[i + 1]
            if hi is None:
                card.xfer(agp.CMD["mem_write"], base + 2 * i, lo, 0xC)  # low half only
            else:
                card.wr32(base + 2 * i, (hi << 16) | lo)
        card.flush()
        print(f'"{a.text}" at row {a.row}, column {a.col}, attribute 0x{a.attr:02X}')
    finally:
        link.close()
    if a.grab:
        subprocess.run([sys.executable, str(Path(__file__).with_name("grab.py")), a.grab], check=True)


if __name__ == "__main__":
    main()
