#!/usr/bin/env python3
"""POST the card by replaying a recorded trace (vbios/post.trace from post.py), with no emulator.

  replay.py [vbios/post.trace] [--min-gap-ms 2] [--strict]

Each access is repeated in order. Writes are streamed. Reads are performed too, because some have side effects
(port 0x3DA resets the attribute flip-flop), and their values are compared with the recording. Gaps longer than
--min-gap-ms in the recording are kept as real delays (the writes before a gap are flushed first), so PLL and
memory settle times survive. Polling loops replay with the recorded iteration count; --strict stops at the first
read that differs, otherwise differences are counted and summarised.

Needs a trace with timestamps (post.py from build 3 onwards). The card must be freshly reset, as for a real POST.
"""
import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import agp  # noqa: E402
from post import Card, split  # noqa: E402,F401

HERE = Path(__file__).resolve().parent.parent


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("trace", nargs="?", default=str(HERE / "vbios/post.trace"))
    ap.add_argument("--min-gap-ms", type=float, default=2.0)
    ap.add_argument("--strict", action="store_true")
    a = ap.parse_args()
    lines = Path(a.trace).read_text().splitlines()
    if not lines or not lines[0].split()[0].replace(".", "").isdigit():
        sys.exit(f"{a.trace} has no timestamps: record it with the current post.py")
    link = agp.JtagLink()
    try:
        card = agp.Agp(link)
        print(agp.describe(card.probe()))
        agp.setup(card)
        c = Card(card, None)
        prev, t0, diffs = None, time.time(), {}
        for n, line in enumerate(lines):
            f = line.split()
            ts, op = float(f[0]), f[1]
            if prev is not None and ts - prev > a.min_gap_ms:
                card.flush()
                time.sleep((ts - prev) / 1000)
            prev = ts
            if op.startswith(("OUT", "WR")):
                size, addr, val = int(op[-1]), int(f[2], 16), int(f[4], 16)
                (c.io_out if op.startswith("OUT") else c.mem_write)(addr, size, val)
            elif op.startswith(("IN", "RD")):
                size, addr, want = int(op[-1]), int(f[2], 16), int(f[4], 16)
                got = (c.io_in if op.startswith("IN") else c.mem_read)(addr, size)
                if got != want:
                    diffs[(op, addr)] = diffs.get((op, addr), 0) + 1
                    if a.strict:
                        sys.exit(f"line {n + 1}: {op} {addr:X} read {got:X}, recorded {want:X}")
            elif op.startswith("CFGRD"):
                card.cfg_read(int(f[2], 16))
            elif op.startswith("CFGWR"):
                size, reg, val = int(op[-1]), int(f[2], 16), int(f[4], 16)
                lane = reg & 3
                be = ((1 << size) - 1) << lane
                card.xfer(agp.CMD["cfg_write"], (1 << 16) | (reg & 0xFC), (val << (8 * lane)) & 0xFFFFFFFF, 0xF & ~be)
            if n % 20000 == 0 and n:
                print(f"  {n}/{len(lines)} accesses, {time.time() - t0:.0f} s", flush=True)
        card.flush()
        print(f"replayed {len(lines)} accesses in {time.time() - t0:.0f} s; "
              f"{card.stream_errors} streamed bus errors; reads that differed from the recording: "
              + (", ".join(f"{op} {addr:X} x{k}" for (op, addr), k in sorted(diffs.items())) or "none"))
    finally:
        link.close()


if __name__ == "__main__":
    main()
