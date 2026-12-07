#!/usr/bin/env python3
"""POST the GeForce from the Teensy: send the video BIOS to the POST firmware (teensy/src/post, `pio run -e post`),
which runs it in an x86 emulator next to the card, then optionally call int 10h on the state it keeps.

  teensy_post.py [--rom vbios/ms8816.rom] [--no-setup] [--timeout S]     POST (the default)
  teensy_post.py --skip-post --vbe                                       list VBE modes from the Teensy-held state
  teensy_post.py --hello                                                 POST, text mode 3, "hello world"
  teensy_post.py --skip-post --int10 4F02,4111                           int 10h with AX,BX[,CX,DX,ES,DI] (hex)

host/post.py does the same with the emulator on the PC and every card access over the link (88 s); here only the
ROM and the results cross USB. The firmware is the USB bridge plus the commands 'X' (POST), 'N' (int), 'M'/'W'
(emulator memory): see the protocol comment in teensy/src/post/main.cpp. The FPGA must run the J3 link (build 5+).
"""
import argparse
import struct
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from teensy import TeensyLink  # noqa: E402

HERE = Path(__file__).resolve().parent.parent
STOPS = {0: "returned", 1: "halted (hlt, or an opcode the emulator does not know)", 2: "unmapped memory access",
         3: "time limit", 4: "out of RAM pages", 5: "bad ROM", 6: "no ROM loaded (POST first)",
         7: "J3 link not enabled"}
RESULT = struct.Struct("<B7I8I8H")                 # see main.cpp: stop, 7 counters, 8 x u32 and 8 x u16 registers
REG32 = ("eax", "ebx", "ecx", "edx", "esi", "edi", "ebp", "esp")
REG16 = ("cs", "ip", "ds", "es", "ss", "fs", "gs", "flags")
BUF = 0x8000                                       # scratch buffers for VBE calls: above the stack at 0000:7000


class PostLink:
    def __init__(self, t):
        self.t = t
        self.s = t.s

    def _log_then_result(self, op, wait_s):
        """Print the log lines as they come, up to the 0 byte, then read the binary result."""
        deadline = time.time() + wait_s
        line = b""
        while True:
            b = self.s.read(1)
            if not b:
                if time.time() > deadline:
                    raise IOError("Teensy: no end of log (is it running the post firmware?)")
                continue
            if b == b"\0":
                break
            if b == b"\n":
                print(line.decode(errors="replace"), flush=True)
                line = b""
            else:
                line += b
        r = self.t._rx(1 + RESULT.size)
        if r[:1] != op:
            raise IOError(f"Teensy: reply {r[:1]!r} to {op!r}")
        v = RESULT.unpack(r[1:])
        res = dict(stop=v[0], io=v[1], mem=v[2], polls=v[3], cfg=v[4], ms=v[5], pages=v[6], int10=v[7])
        res.update(zip(REG32, v[8:16]))
        res.update(zip(REG16, v[16:24]))
        return res

    def post(self, rom, setup=True, timeout=0):
        self.s.write(b"X" + struct.pack("<BHI", 1 if setup else 0, timeout, len(rom)) + rom)
        return self._log_then_result(b"X", (timeout or 60) + 10)

    def int_call(self, n, timeout=0, eax=0, ebx=0, ecx=0, edx=0, esi=0, edi=0, ebp=0, ds=0, es=0):
        self.s.write(b"N" + struct.pack("<BH7I2H", n, timeout, eax, ebx, ecx, edx, esi, edi, ebp, ds, es))
        return self._log_then_result(b"N", (timeout or 10) + 10)

    def read(self, addr, n):
        out = b""
        while n:
            k = min(n, 0xFFFF)
            self.s.write(b"M" + struct.pack("<IH", addr, k))
            r = self.t._rx(2 + k)
            if r[:1] != b"M":
                raise IOError(f"Teensy: reply {r[:1]!r} to 'M'")
            if not r[1]:
                raise IOError(f"emulator memory 0x{addr:X}+{k}: unmapped")
            out += r[2:]
            addr += k
            n -= k
        return out

    def write(self, addr, data):
        for i in range(0, len(data), 0xFFFF):
            chunk = data[i:i + 0xFFFF]
            self.s.write(b"W" + struct.pack("<IH", addr + i, len(chunk)) + chunk)
            r = self.t._rx(2)
            if r[:1] != b"W" or not r[1]:
                raise IOError(f"emulator memory write at 0x{addr + i:X} failed")


def show(res, what):
    print(f"{what}: {STOPS.get(res['stop'], res['stop'])}; {res['io']} IO ({res['polls']} poll loops) + "
          f"{res['mem']} memory + {res['cfg']} config accesses to the card in {res['ms']} ms; "
          f"{res['pages']} RAM pages")
    print("  " + " ".join(f"{r.upper()}={res[r]:08X}" for r in REG32))
    print("  " + " ".join(f"{r.upper()}={res[r]:04X}" for r in REG16) +
          f"   int 10h vector {res['int10'] >> 16:04X}:{res['int10'] & 0xFFFF:04X}")


def far(ptr):
    """A real-mode far pointer (offset, segment) -> linear address."""
    return (ptr >> 16) * 16 + (ptr & 0xFFFF)


def cstring(p, addr, n=80):
    return p.read(addr, n).split(b"\0")[0].decode(errors="replace")


def vbe(p):
    p.write(BUF, b"VBE2" + bytes(508))
    r = p.int_call(0x10, eax=0x4F00, es=0, edi=BUF)
    if r["eax"] & 0xFFFF != 0x004F:
        show(r, "int 10h AX=4F00")
        sys.exit(f"VBE not supported (AX={r['eax'] & 0xFFFF:04X})")
    info = p.read(BUF, 512)
    sig, ver, oem, caps, modes, mem = struct.unpack("<4sHIIIH", info[:20])
    print(f"{sig.decode(errors='replace')} {ver >> 8}.{ver & 0xFF}, {mem * 64} KB, OEM \"{cstring(p, far(oem))}\"")
    raw = p.read(far(modes), 512)
    mode_list = []
    for (m,) in struct.iter_unpack("<H", raw):
        if m == 0xFFFF:
            break
        mode_list.append(m)
    for m in mode_list:
        r = p.int_call(0x10, eax=0x4F01, ecx=m, es=0, edi=BUF + 0x200)
        if r["eax"] & 0xFFFF != 0x004F:
            print(f"  mode {m:03X}: 4F01 failed (AX={r['eax'] & 0xFFFF:04X})")
            continue
        mi = p.read(BUF + 0x200, 256)
        attr, = struct.unpack_from("<H", mi, 0)
        pitch, xres, yres = struct.unpack_from("<HHH", mi, 16)
        bpp = mi[25]
        lfb, = struct.unpack_from("<I", mi, 40)
        print(f"  mode {m:03X}: {xres}x{yres} {bpp} bpp, pitch {pitch}, attr {attr:04X}"
              + (f", LFB 0x{lfb:08X}" if attr & 0x80 else ""))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rom", default=str(HERE / "vbios/ms8816.rom"))
    ap.add_argument("--no-setup", action="store_true",
                    help="leave the BARs and command register as they are (else the firmware assigns them first)")
    ap.add_argument("--timeout", type=int, default=0, help="POST time limit in seconds (0: firmware default, 60)")
    ap.add_argument("--skip-post", action="store_true", help="use the state the Teensy kept from the last POST")
    ap.add_argument("--vbe", action="store_true", help="list the VBE modes (int 10h 4F00/4F01)")
    ap.add_argument("--hello", action="store_true", help="text mode 3 and \"hello world\" at B8000")
    ap.add_argument("--int10", help="int 10h with AX,BX,CX,DX,ES,DI in hex, e.g. 0003 or 4F02,4111")
    a = ap.parse_args()

    t = TeensyLink()
    try:
        p = PostLink(t)
        if not t.enable(True) & 2:
            sys.exit("J3 link would not enable (READY not up): is the FPGA running the link? teensy.py wiretest")
        if not a.skip_post:
            rom = Path(a.rom).read_bytes()
            if rom[:2] != b"\x55\xaa" or sum(rom[:rom[2] * 512]) & 0xFF:
                sys.exit(f"{a.rom}: not a valid option ROM (signature/checksum)")
            print(f"sending {len(rom)} bytes of ROM; POST runs on the Teensy")
            t0 = time.time()
            res = p.post(rom, setup=not a.no_setup, timeout=a.timeout)
            show(res, "POST")
            print(f"  ({time.time() - t0:.1f} s including the transfer)")
            if res["stop"] != 0:
                sys.exit(1)
        if a.int10:
            v = [int(x, 16) for x in a.int10.split(",")] + [0] * 6
            res = p.int_call(0x10, eax=v[0], ebx=v[1], ecx=v[2], edx=v[3], es=v[4], edi=v[5])
            show(res, f"int 10h AX={v[0]:04X}")
        if a.vbe:
            vbe(p)
        if a.hello:
            res = p.int_call(0x10, eax=0x0003)
            show(res, "int 10h AX=0003 (text mode 3)")
            text = "hello world"
            p.write(0xB8000, b"".join(struct.pack("<H", 0x0F00 | ord(c)) for c in text))   # white on black
            print(f'wrote "{text}" to 0xB8000')
    finally:
        t.close()


if __name__ == "__main__":
    main()
