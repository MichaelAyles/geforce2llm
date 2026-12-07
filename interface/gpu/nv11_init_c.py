#!/usr/bin/env python3
"""Record nv11.py's bring-up (bring_up + init_3d + one fence) as a table of bus operations, for firmware to replay.

  nv11_init_c.py [--ring-bytes 0x100000] [-o ../teensy/src/doom/nv11_init.h]

The Teensy's Doom firmware (teensy/src/doom/gpu_render.c) drives the 3D engine itself, with no host in the loop. Rather
than port nv11.py's ~2,500 register, RAMIN, context and pipe writes to C by hand, this runs the same Python code against
a recording card and writes the accesses out as data. The bring-up has a single source and stays the one that passed
every self test. Reads whose values matter become operations the firmware performs: read-modify-write, poll until
(value & mask) == want, save a register and write it back later (XFMODE around the pipe load), wait for the channel
to go idle, check the chip ID, check the error latches.

The push ctxdma is created --ring-bytes long (nv11.Nv11.extend_push_dma), so the firmware's ring can be bigger than
nv11.py's 256 KB.
"""
import argparse
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import nv11  # noqa: E402

OP_END, OP_WR, OP_RD, OP_RMW, OP_POLL, OP_BURST, OP_WAIT_IDLE, OP_CHECK, OP_CHECKID, OP_SAVE, OP_RESTORE = range(11)
NAMES = ["END", "WR", "RD", "RMW", "POLL", "BURST", "WAIT_IDLE", "CHECK", "CHECKID", "SAVE", "RESTORE"]


class Saved:
    """a register value read at run time (slot), possibly ANDed with a mask before it is written back"""

    def __init__(self, slot, andmask=0xFFFFFFFF):
        self.slot, self.andmask = slot, andmask

    def __and__(self, m):
        return Saved(self.slot, self.andmask & m)

    __rand__ = __and__


class RecCard:
    def __init__(self):
        self.ops = []

    def wr32(self, addr, val):
        if isinstance(val, Saved):
            self.ops.append((OP_RESTORE, addr, val.slot, val.andmask))
        else:
            self.ops.append((OP_WR, addr, val & 0xFFFFFFFF))

    def rd32(self, addr):
        self.ops.append((OP_RD, addr))
        return 0

    def burst32(self, addr, words):
        self.ops.append((OP_BURST, addr, [w & 0xFFFFFFFF for w in words]))


class RecNv11(nv11.Nv11):
    SAVE_REGS = (nv11.PMC_ENABLE, nv11.PGRAPH_XFMODE0, nv11.PGRAPH_XFMODE1)

    def __init__(self, card):
        super().__init__(card, log=None)
        self.slots = 0

    def note(self, text):
        pass

    def rd(self, off):
        if off in self.SAVE_REGS:
            s = Saved(self.slots)
            self.slots += 1
            self.card.ops.append((OP_SAVE, self.bar0 + off, s.slot))
            return s
        return super().rd(off)

    def wr(self, off, val):
        self.card.wr32(self.bar0 + off, val if isinstance(val, Saved) else val & 0xFFFFFFFF)

    def mask(self, off, m, v):
        self.card.ops.append((OP_RMW, self.bar0 + off, m, v))
        return 0

    def poll(self, off, m, want, timeout=1.0, what=""):
        self.card.ops.append((OP_POLL, self.bar0 + off, m, want))
        return want

    def detect(self):
        self.card.ops.append((OP_CHECKID,))
        self.vram_size = 32 << 20                   # measured on this card (PFB_CSTATUS); the firmware checks it
        return dict(vram=self.vram_size)

    def wait_idle(self, timeout=2.0):
        self.card.ops.append((OP_WAIT_IDLE, self.put * 4, self.ref))

    def check_errors(self, clear=True):
        self.card.ops.append((OP_CHECK,))
        return []


def merge(ops):
    """consecutive WRs to consecutive addresses -> one BURST"""
    out = []
    for op in ops:
        if op[0] == OP_WR and out and out[-1][0] in (OP_WR, OP_BURST):
            prev = out[-1]
            if prev[0] == OP_WR and op[1] == prev[1] + 4 and not (0xE0800000 <= op[1] < 0xE0A00000):
                out[-1] = (OP_BURST, prev[1], [prev[2], op[2]])
                continue
            if prev[0] == OP_BURST and op[1] == prev[1] + 4 * len(prev[2]) and prev[1] >= 0xE0000000 \
                    and not (0xE0800000 <= op[1] < 0xE0A00000):
                prev[2].append(op[2])
                continue
        out.append(op)
    return out


def replay(card, ops, log=print):
    """run the recorded operations on a real card (what the firmware does): validates the table"""
    import time
    saved = {}
    for op in ops:
        k = op[0]
        if k == OP_WR:
            card.wr32(op[1], op[2])
        elif k == OP_RD:
            card.rd32(op[1])
        elif k == OP_BURST:
            card.burst32(op[1], op[2])
        elif k == OP_RMW:
            card.wr32(op[1], (card.rd32(op[1]) & ~op[2]) | op[3])
        elif k == OP_SAVE:
            saved[op[2]] = card.rd32(op[1])
        elif k == OP_RESTORE:
            card.wr32(op[1], saved[op[2]] & op[3])
        elif k == OP_POLL:
            t0 = time.time()
            while card.rd32(op[1]) & op[2] != op[3]:
                if time.time() - t0 > 1:
                    raise RuntimeError(f"poll {op[1]:08X} timed out")
        elif k == OP_WAIT_IDLE:
            t0 = time.time()
            user = nv11.BAR0 + nv11.USER
            while card.rd32(user + nv11.USER_DMA_GET) != op[1] or card.rd32(user + nv11.USER_REF) != op[2] \
                    or card.rd32(nv11.BAR0 + nv11.PGRAPH_STATUS):
                if time.time() - t0 > 1:
                    raise RuntimeError("wait idle timed out")
        elif k == OP_CHECK:
            g = nv11.Nv11(card, log=None)
            errs = g.check_errors()
            if errs:
                log("errors: " + "; ".join(errs))
        elif k == OP_CHECKID:
            boot = card.rd32(nv11.BAR0 + nv11.PMC_BOOT_0)
            size = card.rd32(nv11.BAR0 + nv11.PFB_CSTATUS) & 0xFF000000
            log(f"PMC_BOOT_0 {boot:08X}, VRAM {size >> 20} MB")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ring-bytes", type=lambda s: int(s, 0), default=0x100000)
    ap.add_argument("--test", action="store_true", help="replay the table on the card (bridge firmware), then run "
                    "doom_probe.py's INDEX8 -> B8 test through a channel in the state the table leaves")
    ap.add_argument("-o", "--out", default=str(HERE.parent / "teensy/src/doom/nv11_init.h"))
    a = ap.parse_args()
    card = RecCard()
    g = RecNv11(card)
    g.extend_push_dma(a.ring_bytes)
    g.bring_up()
    g.init_3d()
    g.sync()
    ops = merge(card.ops)
    words, data = [], []
    counts = {}
    for op in ops:
        counts[NAMES[op[0]]] = counts.get(NAMES[op[0]], 0) + 1
        if op[0] == OP_BURST:
            words += [OP_BURST, op[1], len(op[2]), len(data)]
            data += op[2]
        else:
            words += list(op) + [0] * (4 - len(op))
    words += [OP_END, 0, 0, 0]
    lines = [
        "// GENERATED by interface/gpu/nv11_init_c.py from nv11.py (bring_up + init_3d + one fence): do not edit.",
        "// The NV11 bring-up as bus operations, replayed by gpu_render.c (nv11_replay_init). Each op is 4 words:",
        "//   WR addr val | RD addr (posting read) | RMW addr mask val | POLL addr mask want (until (rd & mask) == want)",
        "//   BURST addr count index (into nv11_init_data) | WAIT_IDLE put ref (channel 0 GET == put, REF == ref,",
        "//   PGRAPH idle) | CHECK (error latches) | CHECKID (PMC_BOOT_0 is an NV11, PFB_CSTATUS 32 MB) |",
        "//   SAVE addr slot | RESTORE addr slot andmask (write back a saved register, ANDed)",
        f"// {sum(counts.values())} ops: " + ", ".join(f"{k} {v}" for k, v in sorted(counts.items())) +
        f"; {len(data)} burst words",
        "#pragma once",
        "#include <stdint.h>",
        "",
        "enum { " + ", ".join(f"NV11_OP_{n} = {i}" for i, n in enumerate(NAMES)) + " };",
        f"#define NV11_INIT_PUSH_VRAM   0x{nv11.PUSH_VRAM:08X}u   // push ctxdma base (VRAM offset)",
        f"#define NV11_INIT_PUSH_BYTES  0x{a.ring_bytes:08X}u   // push ctxdma size",
        f"#define NV11_INIT_SKIPS       {nv11.SKIPS}             // NOP dwords at the ring start (JUMP target on wrap)",
        f"#define NV11_INIT_RING_CUR    {g.cur}            // next free ring dword after the bring-up",
        f"#define NV11_INIT_REF         {g.ref}              // REF after the bring-up's fence",
        f"#define NV11_H_VRAM           0x{nv11.H_VRAM:08X}u",
        f"#define NV11_H_NOTIFY         0x{nv11.H_NOTIFY:08X}u",
        "",
        "#ifndef NV11_INIT_SECTION",
        "#define NV11_INIT_SECTION       // gpu_render.c puts the tables in flash on the Teensy",
        "#endif",
        "",
        "static const uint32_t nv11_init_ops[] NV11_INIT_SECTION = {",
    ]
    for i in range(0, len(words), 4):
        w = words[i:i + 4]
        lines.append(f"    {NAMES[w[0]]:>9s}_, 0x{w[1]:08X}, 0x{w[2]:08X}, 0x{w[3]:08X},".replace(
            f"{NAMES[w[0]]}_", f"NV11_OP_{NAMES[w[0]]}"))
    lines.append("};")
    lines.append("static const uint32_t nv11_init_data[] NV11_INIT_SECTION = {")
    for i in range(0, len(data), 8):
        lines.append("    " + " ".join(f"0x{v:08X}," for v in data[i:i + 8]))
    lines.append("};")
    if a.test:
        sys.path.insert(0, str(HERE.parent / "host"))
        import teensy
        import doom_probe
        link = teensy.TeensyLink()
        if not link.enable(True) & 2:
            sys.exit("Teensy link would not enable")
        try:
            agp = teensy.TeensyAgp(link)
            replay(agp, ops)
            gpu = nv11.Nv11(agp, log=lambda s: None)
            gpu.vram_size = 32 << 20
            gpu.cur = gpu.put = g.cur
            gpu.ref = g.ref
            doom_probe.t_b8pal(gpu)
            print("errors latched: " + ("; ".join(gpu.check_errors()) or "none"))
        finally:
            link.close()
        return
    Path(a.out).write_text("\n".join(lines) + "\n")
    print(f"{a.out}: {sum(counts.values())} ops ({counts}), {len(data)} burst words, ring cur {g.cur}, ref {g.ref}")


if __name__ == "__main__":
    main()
