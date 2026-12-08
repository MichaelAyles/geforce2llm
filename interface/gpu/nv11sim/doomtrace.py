"""Replay a link trace of the Doom host test (teensy/test/doom_host, NVF_TRACE=file) into the simulated NV11 and
compare what the CRTC shows at every screenshot with the PPM nv11_fake.c wrote for the same frame.

    make -C teensy/test/doom_host GPU=1 doom_host_gpu
    cd somewhere && NVF_TRACE=e1m1.trace .../doom_host_gpu --wad doom1.wad --frames 130 --out . --shot 30,120 \
        -- -warp 1 1
    python nv11sim/doomtrace.py e1m1.trace [--base somewhere] [--save-dir out] [--hazards record]

The trace holds everything the Teensy put on the link: the bring-up table (nv11_init.h), texture / palette uploads,
pushbuffer bursts, PUT doorbells, PCRTC_START page flips, DAC writes, and the reads with the values the fake
returned. Reads are re-issued to the simulator (they have side effects: REF / status polls) and their values
compared; the firmware's control flow followed the fake's answers, so a differing answer is reported, not
re-played. Each screenshot is the simulated scanout (CRTC start / pitch / DAC, VBE mode 101h preset as the VBIOS
leaves it) vs the fake's frame (fixed pitch 640, start from PCRTC_START).
"""
import argparse
import os
import struct
import sys
import time
from collections import Counter

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from card import Nv11Sim  # noqa: E402
from common import BAR1, SimHazard, SimUnsupported  # noqa: E402


def read_ppm(path):
    with open(path, "rb") as f:
        data = f.read()
    parts = data.split(b"\n", 3)
    w, h = map(int, parts[1].split())
    return np.frombuffer(parts[3], np.uint8)[:w * h * 3].reshape(h, w, 3)


def records(data):
    """-> iterator of (type, size, port, addr, value, path or None)"""
    pos, n = 0, len(data)
    unpack = struct.Struct("<BBHII").unpack_from
    while pos + 12 <= n:
        t, size, port, addr, v = unpack(data, pos)
        pos += 12
        path = None
        if t == 4:
            path = data[pos:pos + 64].split(b"\0", 1)[0].decode()
            pos += 64
        yield t, size, port, addr, v, path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("trace")
    ap.add_argument("--base", help="directory doom_host ran in (screenshot paths are relative to it); "
                                   "default: the current directory")
    ap.add_argument("--save-dir", help="write sim_<frame>.png and diff_<frame>.png here")
    ap.add_argument("--hazards", default="record")
    ap.add_argument("--mode", type=lambda s: int(s, 0), default=0x101)
    a = ap.parse_args()
    base = a.base or os.getcwd()
    with open(a.trace, "rb") as f:
        data = f.read()
    card = Nv11Sim(hazards=a.hazards, mode=a.mode)
    t0 = time.time()
    run = []                         # pending contiguous BAR1 words
    run_addr = None
    read_diff = Counter()
    nrec = shots = bad_shots = 0

    def flush():
        nonlocal run, run_addr
        if run:
            card.burst32(run_addr, np.array(run, np.uint32))
        run, run_addr = [], None

    try:
        for t, size, port, addr, v, path in records(data):
            nrec += 1
            if t == 1:
                if BAR1 <= addr < BAR1 + card.vram_size:
                    if run and addr == run_addr + 4 * len(run):
                        run.append(v)
                        continue
                    flush()
                    run, run_addr = [v], addr
                    continue
                flush()
                card.wr32(addr, v)
            elif t == 2:
                flush()
                got = card.rd32(addr & ~3)
                if size < 4:
                    got = (got >> (8 * (addr & 3))) & ((1 << (8 * size)) - 1)
                if got != v:
                    read_diff[(addr, v, got)] += 1
            elif t == 3:
                flush()
                card.io_write(port, v, size)
            elif t == 4:
                flush()
                shots += 1
                img = card.frame()
                p = os.path.join(base, path)
                ref = read_ppm(p) if os.path.exists(p) else None
                name = os.path.splitext(os.path.basename(path))[0]
                if ref is None:
                    print(f"{path}: no reference frame")
                    continue
                h = min(ref.shape[0], img.shape[0])
                w = min(ref.shape[1], img.shape[1])
                diff = np.any(ref[:h, :w] != img[:h, :w], axis=2)
                nd = int(diff.sum())
                bad_shots += nd > 0
                print(f"{path}: sim {img.shape[1]}x{img.shape[0]} vs fake {ref.shape[1]}x{ref.shape[0]}: "
                      f"{nd} of {h * w} pixels differ" +
                      (f" (rows {np.nonzero(diff.any(1))[0][[0, -1]].tolist()}, "
                       f"cols {np.nonzero(diff.any(0))[0][[0, -1]].tolist()})" if nd else ""))
                if a.save_dir:
                    from PIL import Image
                    os.makedirs(a.save_dir, exist_ok=True)
                    Image.fromarray(img).save(os.path.join(a.save_dir, f"sim_{name}.png"))
                    dimg = ref[:h, :w].copy() // 3
                    dimg[diff] = (255, 0, 255)
                    Image.fromarray(dimg).save(os.path.join(a.save_dir, f"diff_{name}.png"))
        flush()
    except (SimHazard, SimUnsupported) as e:
        print(f"replay stopped at record {nrec}: {type(e).__name__}: {e}")
    print(f"{nrec} records replayed in {time.time() - t0:.1f} s; {shots} screenshots, {bad_shots} differ")
    if read_diff:
        print(f"reads that the simulator answers differently from nv11_fake ({sum(read_diff.values())}):")
        for (addr, v, got), n in read_diff.most_common(12):
            print(f"  {addr:#010x}: fake {v:#010x}, sim {got:#010x}  x{n}")
    s = card.summary()
    cel = card.celsius()
    print("[nv11sim]", s)
    if cel:
        print("[celsius]", cel.stats)
    for kind, msg, _ in card.policy.events[:5]:
        print(f"hazard {kind}: {msg}")
    return 1 if bad_shots else 0


if __name__ == "__main__":
    sys.exit(main())
