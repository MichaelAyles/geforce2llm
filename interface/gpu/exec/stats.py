#!/usr/bin/env python3
"""Dry run: what one token costs at each Tp (= pow2(pos + 1)): passes, quads, pixels, pushbuffer dwords when
streamed through the ring, the dwords a resident stream patches per token, and the largest items.

  python3 stats.py [--pos 63] [--barrier none|nop|ref] [--list]
"""
import argparse
import os
import sys
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import calib  # noqa: E402
from compiler import Compiler, pow2  # noqa: E402
from nv11card import DryCard  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pos", type=int, default=None, help="one position in detail (default: a row per Tp)")
    ap.add_argument("--barrier", default="none")
    ap.add_argument("--list", action="store_true", help="every pass of --pos")
    a = ap.parse_args()
    cfg, w, tok, gm = calib.calibrated()
    comp = Compiler(gm, cfg)
    comp.load_uploads()
    print(f"working set: {comp.ws_rows} rows of 640 bytes at {0xC00000:#x}; constants "
          f"{(comp.mem.cur - comp.mem.base) / 1024:.0f} KB after it")
    positions = [a.pos] if a.pos is not None else [(1 << i) - 1 for i in range(10)]
    print(f"{'pos':>4} {'Tp':>4} {'passes':>7} {'quads':>6} {'pixels':>8} {'dwords':>7} {'patched':>7} "
          f"{'state chg':>9} {'barriers':>8}")
    for pos in positions:
        Tp = pow2(pos + 1)
        passes, _ = comp.compile(Tp)
        env = {"token": 1, "pos": pos}
        d = DryCard(a.barrier).count(passes, env)
        px = sum(p.pixels(env) for p in passes)
        print(f"{pos:4d} {Tp:4d} {len(passes):7d} {d['quads']:6d} {px:8d} {d['dwords']:7d} {d['slot_dwords']:7d} "
              f"{d['state']:9d} {d['barriers']:8d}")
    if a.pos is not None:
        passes, _ = comp.compile(pow2(a.pos + 1))
        env = {"token": 1, "pos": a.pos}
        by = defaultdict(lambda: [0, 0])
        for p in passes:
            k = p.name.split(" ", 1)[1] if p.name.startswith("L") else p.name
            k = k.split(" h")[0].split(" byte")[0]
            by[k][0] += 1
            by[k][1] += p.pixels(env)
        print("\nby kind (all layers):")
        for k, (n, px) in sorted(by.items(), key=lambda t: -t[1][0])[:40]:
            print(f"  {k:40s} passes {n:5d}  pixels {px:7d}")
        if a.list:
            for p in passes:
                print(f"  {p.name:50s} quads {len(p.quads):3d} px {p.pixels(env):6d} blend {p.blend}")


if __name__ == "__main__":
    main()
