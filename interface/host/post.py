#!/usr/bin/env python3
"""POST the GeForce: run its video BIOS (x86 real-mode code) in Unicorn, with the card's own resources forwarded
over the FPGA PCI host, and a small fake PC BIOS around it.

  post.py [--rom vbios/ms8816.rom] [--hello] [--trace vbios/post.trace]

Writes to the card are queued and streamed (agp.py); every timer access (port 0x61, the PIT, int 15h/86h, the
tick count) first flushes the queue and waits for the FPGA to run it, so the BIOS's delays fall between the same
writes on the card as they would on a real PC. The trace (vbios/post.trace) has a millisecond timestamp per access.

Forwarded to the card (agp.py): VGA I/O ports 0x3B0-0x3DF, legacy VGA memory 0xA0000-0xBFFFF, BAR0 (registers)
and BAR1 (framebuffer). Emulated here: RAM, the ROM shadow at 0xC0000, the interrupt vector table, int 1Ah PCI BIOS,
PCI config mechanism #1 (ports 0xCF8/0xCFC, the card is bus 1 device 0), the PIT and port 0x61 (driven from the
real clock, so the BIOS's delay loops take real time), CMOS, POST codes on port 0x80.

The BIOS is entered at C000:0003 with AX = bus/devfn, as a PC BIOS would. With --hello, int 10h is then used to
set text mode 3 and "hello world" is written into text memory at 0xB8000 (on the card).
"""
import argparse
import struct
import sys
import time
from pathlib import Path

from unicorn import (UC_ARCH_X86, UC_HOOK_INSN, UC_HOOK_INTR, UC_HOOK_MEM_UNMAPPED, UC_MODE_16, Uc, UcError)
from unicorn.x86_const import (UC_X86_INS_IN, UC_X86_INS_OUT, UC_X86_REG_AX, UC_X86_REG_BX, UC_X86_REG_CS,
                               UC_X86_REG_CX, UC_X86_REG_DI, UC_X86_REG_DS, UC_X86_REG_DX, UC_X86_REG_EAX,
                               UC_X86_REG_EBX, UC_X86_REG_ECX, UC_X86_REG_EDX, UC_X86_REG_EFLAGS,
                               UC_X86_REG_EIP, UC_X86_REG_ES, UC_X86_REG_SI, UC_X86_REG_SP, UC_X86_REG_SS)

sys.path.insert(0, str(Path(__file__).resolve().parent))
import agp  # noqa: E402

HERE = Path(__file__).resolve().parent.parent
BUS, DEVFN = 1, 0x00                       # where we tell the BIOS the card is
STUB_SEG = 0xF000
STUB_OFF = 0x1000                          # F000:1000 + 4*n: default handler for int n (iret)
RET_OFF = 0x0F00                           # F000:0F00: hlt, where the far call into the BIOS returns
CF = 1


class Card:
    """Card accesses with byte enables, plus a trace and counters."""

    def __init__(self, a, trace):
        self.a = a
        self.trace = trace
        self.n_io = self.n_mem = self.aborts = 0
        self.tp = time.perf_counter()
        self.t0 = time.time()
        self.last_report = 0

    def log(self, s):
        if self.trace:
            self.trace.write(f"{(time.perf_counter() - self.tp) * 1000:10.3f} {s}\n")

    def tick(self):
        n = self.n_io + self.n_mem
        if n - self.last_report >= 2000:
            self.last_report = n
            print(f"  ... {self.n_io} IO + {self.n_mem} memory accesses, {time.time() - self.t0:.0f} s", flush=True)

    def io_in(self, port, size):
        try:
            v = self.a.io_read(port, size)
        except agp.BusError:                      # nobody claimed it: a PC host bridge returns all ones
            v = (1 << (8 * size)) - 1
            self.aborts += 1
        self.n_io += 1
        self.log(f"IN{size}  {port:04X} = {v:0{2 * size}X}")
        self.tick()
        return v

    def io_out(self, port, size, v):
        self.a.io_write(port, v, size)
        self.n_io += 1
        self.log(f"OUT{size} {port:04X} : {v:0{2 * size}X}")
        self.tick()

    def io_poll(self, port, imm, stop_nonzero):
        """A whole poll loop in one call, run next to the card (Teensy): returns the first value that ends it."""
        v, tries = self.a.io_poll(port, imm, stop_nonzero)
        self.n_io += tries
        self.polls = getattr(self, "polls", 0) + 1
        self.log(f"POLL {port:04X} & {imm:02X} {'!=' if stop_nonzero else '=='} 0: {tries} reads, = {v:02X}")
        self.tick()
        return v

    def mem_read(self, addr, size):
        v = 0
        for i, (al, lane, n) in enumerate(split(addr, size)):
            be = ((1 << n) - 1) << lane
            try:
                d = self.a.xfer(agp.CMD["mem_read"], al, 0, 0xF & ~be).rdata
            except agp.BusError:
                d = 0xFFFFFFFF
                self.aborts += 1
            v |= ((d >> (8 * lane)) & ((1 << (8 * n)) - 1)) << (8 * sum(x[2] for x in split(addr, size)[:i]))
        self.n_mem += 1
        self.log(f"RD{size}  {addr:08X} = {v:0{2 * size}X}")
        self.tick()
        return v

    def mem_write(self, addr, size, v):
        done = 0
        for al, lane, n in split(addr, size):
            be = ((1 << n) - 1) << lane
            part = (v >> (8 * done)) & ((1 << (8 * n)) - 1)
            self.a.xfer(agp.CMD["mem_write"], al, (part << (8 * lane)) & 0xFFFFFFFF, 0xF & ~be)
            done += n
        self.n_mem += 1
        self.log(f"WR{size}  {addr:08X} : {v:0{2 * size}X}")
        self.tick()


def split(addr, size):
    """Split an access into dword-aligned pieces: (aligned address, byte lane, byte count)."""
    out = []
    while size:
        lane = addr & 3
        n = min(size, 4 - lane)
        out.append((addr & ~3, lane, n))
        addr += n
        size -= n
    return out


class Machine:
    def __init__(self, a, rom, trace=None, verbose=False):
        self.a, self.card, self.verbose = a, Card(a, trace), verbose
        self.uc = uc = Uc(UC_ARCH_X86, UC_MODE_16)
        uc.mem_map(0x00000, 0xA0000)                        # conventional RAM
        uc.mem_map(0xC0000, 0x40000)                        # ROM shadow (writable), option ROM space, PC BIOS
        uc.mem_write(0xC0000, rom)
        fwd_r = lambda base: (lambda uc, off, size, ud: self.card.mem_read(base + off, size))  # noqa: E731
        fwd_w = lambda base: (lambda uc, off, size, v, ud: self.card.mem_write(base + off, size, v))  # noqa: E731
        for base, size in ((0xA0000, 0x20000), (agp.BAR0_BASE, 0x1000000), (agp.BAR1_BASE, 0x8000000)):
            uc.mmio_map(base, size, fwd_r(base), None, fwd_w(base), None)
        self.post_codes = []
        self.cf8 = 0
        self.t0 = time.perf_counter()
        self.pit_bytes = []
        self.unknown_ports = {}
        self._fake_bios()
        uc.hook_add(UC_HOOK_INSN, self.on_in, None, 1, 0, UC_X86_INS_IN)
        uc.hook_add(UC_HOOK_INSN, self.on_out, None, 1, 0, UC_X86_INS_OUT)
        uc.hook_add(UC_HOOK_INTR, self.on_int)
        uc.hook_add(UC_HOOK_MEM_UNMAPPED, self.on_unmapped)

    # ------------------------------------------------------------------ fake PC BIOS
    def _fake_bios(self):
        uc = self.uc
        for n in range(256):                                # every vector -> F000:1000+4n, which holds iret
            uc.mem_write(n * 4, struct.pack("<HH", STUB_OFF + 4 * n, STUB_SEG))
            uc.mem_write(STUB_SEG * 16 + STUB_OFF + 4 * n, b"\xcf\x90\x90\x90")
        uc.mem_write(STUB_SEG * 16 + RET_OFF, b"\xf4")      # hlt
        bda = 0x400
        uc.mem_write(bda + 0x10, struct.pack("<H", 0x0021))  # equipment: 80x25 colour, FPU-less, floppy
        uc.mem_write(bda + 0x13, struct.pack("<H", 640))     # base memory KB
        uc.mem_write(bda + 0x63, struct.pack("<H", 0x3D4))   # CRTC base
        uc.mem_write(0xFFFF5, b"12/07/26")                   # BIOS date
        uc.mem_write(0xFFFFE, b"\xfc")                       # model byte: AT

    def is_stub(self, seg, off):
        return seg == STUB_SEG and STUB_OFF <= off < STUB_OFF + 1024

    def poll_loop(self, uc):
        """Is the IN being executed the head of a tight poll loop, `in al,dx; test al,imm; je/jne <the in>`?
        Returns (imm, stop_when_nonzero), or None. The VBIOS waits for retrace / display enable this way."""
        lin = uc.reg_read(UC_X86_REG_CS) * 16 + (uc.reg_read(UC_X86_REG_EIP) & 0xFFFF)
        code = bytes(uc.mem_read(lin, 5))
        if code[0] == 0xEC and code[1] == 0xA8 and code[3] in (0x74, 0x75) and code[4] == 0xFB:   # rel8 -5: back to the in
            return code[2], code[3] == 0x74             # je loops while zero, so it stops on non-zero
        return None

    def on_int(self, uc, n, ud):
        ip = uc.reg_read(UC_X86_REG_EIP) & 0xFFFF
        cs = uc.reg_read(UC_X86_REG_CS)
        off, seg = struct.unpack("<HH", bytes(uc.mem_read(n * 4, 4)))
        if self.is_stub(seg, off):
            self.service(n)                                 # handled here; execution continues after the int
            return
        # real handler (the video BIOS's own int 10h, say): push FLAGS, CS, IP and jump through the vector
        sp = uc.reg_read(UC_X86_REG_SP)
        ss = uc.reg_read(UC_X86_REG_SS)
        fl = uc.reg_read(UC_X86_REG_EFLAGS) & 0xFFFF
        sp = (sp - 6) & 0xFFFF
        uc.mem_write(ss * 16 + sp, struct.pack("<HHH", ip, cs, fl))
        uc.reg_write(UC_X86_REG_SP, sp)
        uc.reg_write(UC_X86_REG_EFLAGS, uc.reg_read(UC_X86_REG_EFLAGS) & ~0x300)   # IF, TF off
        uc.reg_write(UC_X86_REG_CS, seg)
        uc.reg_write(UC_X86_REG_EIP, off)

    def set_cf(self, on):
        f = self.uc.reg_read(UC_X86_REG_EFLAGS)
        self.uc.reg_write(UC_X86_REG_EFLAGS, (f | CF) if on else (f & ~CF))

    def service(self, n):
        uc = self.uc
        ax = uc.reg_read(UC_X86_REG_AX)
        ah, al = ax >> 8, ax & 0xFF
        if n == 0x1A and ah == 0xB1:
            self.pci_bios(al)
        elif n == 0x1A and ah == 0x00:                      # tick count
            self.a.flush()
            ticks = int((time.perf_counter() - self.t0) * 18.2065)
            uc.reg_write(UC_X86_REG_CX, ticks >> 16)
            uc.reg_write(UC_X86_REG_DX, ticks & 0xFFFF)
            uc.reg_write(UC_X86_REG_AX, 0)
        elif n == 0x15 and ah == 0x86:                      # wait CX:DX microseconds
            us = (uc.reg_read(UC_X86_REG_CX) << 16) | uc.reg_read(UC_X86_REG_DX)
            self.a.flush()
            time.sleep(us / 1e6)
            self.set_cf(False)
        elif n == 0x15:
            uc.reg_write(UC_X86_REG_AX, (0x86 << 8) | al)  # unsupported
            self.set_cf(True)
        elif n == 0x16 and ah in (0x01, 0x11):              # keyboard status: nothing waiting (ZF set)
            uc.reg_write(UC_X86_REG_EFLAGS, uc.reg_read(UC_X86_REG_EFLAGS) | 0x40)
        else:
            print(f"  int {n:02X}h AX={ax:04X} from {uc.reg_read(UC_X86_REG_CS):04X}:"
                  f"{uc.reg_read(UC_X86_REG_EIP):04X}: not implemented, ignored")
            self.set_cf(True)

    def pci_bios(self, fn):
        uc = self.uc
        ok = lambda: (uc.reg_write(UC_X86_REG_AX, uc.reg_read(UC_X86_REG_AX) & 0x00FF), self.set_cf(False))  # noqa: E731
        bx = uc.reg_read(UC_X86_REG_BX)
        di = uc.reg_read(UC_X86_REG_DI)
        mine = bx == (BUS << 8 | DEVFN)
        if fn == 0x01:                                      # installation check
            uc.reg_write(UC_X86_REG_EDX, 0x20494350)        # "PCI "
            uc.reg_write(UC_X86_REG_AX, 0x0001)
            uc.reg_write(UC_X86_REG_BX, 0x0210)
            uc.reg_write(UC_X86_REG_CX, BUS)
            self.set_cf(False)
        elif fn == 0x02:                                    # find device CX=device DX=vendor SI=index
            dev, ven, idx = uc.reg_read(UC_X86_REG_CX), uc.reg_read(UC_X86_REG_DX), uc.reg_read(UC_X86_REG_SI)
            if (ven, dev, idx) == (0x10DE, 0x0110, 0):
                uc.reg_write(UC_X86_REG_BX, BUS << 8 | DEVFN)
                ok()
            else:
                uc.reg_write(UC_X86_REG_AX, 0x8600)
                self.set_cf(True)
        elif fn == 0x03:                                    # find class ECX, SI=index
            cls = uc.reg_read(UC_X86_REG_ECX) & 0xFFFFFF
            if cls == 0x030000 and uc.reg_read(UC_X86_REG_SI) == 0:
                uc.reg_write(UC_X86_REG_BX, BUS << 8 | DEVFN)
                ok()
            else:
                uc.reg_write(UC_X86_REG_AX, 0x8600)
                self.set_cf(True)
        elif fn in (0x08, 0x09, 0x0A):                      # read config byte / word / dword
            size = {0x08: 1, 0x09: 2, 0x0A: 4}[fn]
            v = self.cfg_read(di, size) if mine else (1 << (8 * size)) - 1
            if size == 4:
                uc.reg_write(UC_X86_REG_ECX, v)
            else:
                cx = uc.reg_read(UC_X86_REG_CX)
                uc.reg_write(UC_X86_REG_CX, (cx & 0xFF00 | v) if size == 1 else v)
            ok()
        elif fn in (0x0B, 0x0C, 0x0D):                      # write config byte / word / dword
            size = {0x0B: 1, 0x0C: 2, 0x0D: 4}[fn]
            v = uc.reg_read(UC_X86_REG_ECX) & ((1 << (8 * size)) - 1)
            if mine:
                self.cfg_write(di, size, v)
            ok()
        else:
            print(f"  PCI BIOS function {fn:02X} not implemented")
            uc.reg_write(UC_X86_REG_AX, 0x8100)
            self.set_cf(True)

    def cfg_read(self, reg, size):
        lane = reg & 3
        v = (self.a.cfg_read(reg & 0xFC).rdata >> (8 * lane)) & ((1 << (8 * size)) - 1)
        self.card.log(f"CFGRD{size} {reg:02X} = {v:X}")
        return v

    def cfg_write(self, reg, size, v):
        lane = reg & 3
        be = ((1 << size) - 1) << lane
        self.a.xfer(agp.CMD["cfg_write"], (1 << 16) | (reg & 0xFC), (v << (8 * lane)) & 0xFFFFFFFF, 0xF & ~be)
        self.card.log(f"CFGWR{size} {reg:02X} : {v:X}")

    # ------------------------------------------------------------------ IO
    def pit_count(self):
        return 0xFFFF - (int((time.perf_counter() - self.t0) * 1193182) & 0xFFFF)

    def on_in(self, uc, port, size, ud):
        if 0x3B0 <= port <= 0x3DF:
            if size == 1 and hasattr(self.a, "io_poll"):
                poll = self.poll_loop(uc)
                if poll:
                    return self.card.io_poll(port, *poll)
            return self.card.io_in(port, size)
        if 0xCFC <= port <= 0xCFF:
            if self.cf8 & 0x80000000 and (self.cf8 >> 16) & 0xFF == BUS and (self.cf8 >> 8) & 0xFF == DEVFN:
                return self.cfg_read((self.cf8 & 0xFC) | (port & 3), size)
            return (1 << (8 * size)) - 1
        if port == 0xCF8:
            return self.cf8
        if port == 0x61:                                    # bit 4 toggles every 15.09 us (DRAM refresh)
            self.a.flush()                                  # a delay is starting: writes before it must land first
            return 0x20 | ((int((time.perf_counter() - self.t0) / 15.085e-6) & 1) << 4)
        if 0x40 <= port <= 0x42:                            # counter read: low byte then high byte
            self.a.flush()
            if not self.pit_bytes:
                c = self.pit_count()
                self.pit_bytes = [c & 0xFF, c >> 8]
            return self.pit_bytes.pop(0)
        if port in (0x71, 0x60, 0x64, 0x21, 0xA1):
            return 0
        self.unknown_ports[port] = self.unknown_ports.get(port, 0) + 1
        return (1 << (8 * size)) - 1

    def on_out(self, uc, port, size, v, ud):
        if 0x3B0 <= port <= 0x3DF:
            return self.card.io_out(port, size, v)
        if port == 0xCF8 and size == 4:
            self.cf8 = v
            return
        if 0xCFC <= port <= 0xCFF:
            if self.cf8 & 0x80000000 and (self.cf8 >> 16) & 0xFF == BUS and (self.cf8 >> 8) & 0xFF == DEVFN:
                self.cfg_write((self.cf8 & 0xFC) | (port & 3), size, v)
            return
        if port == 0x80:
            self.post_codes.append(v & 0xFF)
            if self.verbose:
                print(f"  POST code {v & 0xFF:02X}")
            return
        if port in (0x43, 0x40, 0x41, 0x42, 0x61, 0x70, 0x20, 0x21, 0xA0, 0xA1, 0x60, 0x64):
            if port == 0x43 and (v & 0x30) == 0:           # counter latch command
                c = self.pit_count()
                self.pit_bytes = [c & 0xFF, c >> 8]
            return
        self.unknown_ports[port] = self.unknown_ports.get(port, 0) + 1

    def on_unmapped(self, uc, access, addr, size, value, ud):
        cs, ip = uc.reg_read(UC_X86_REG_CS), uc.reg_read(UC_X86_REG_EIP)
        print(f"  unmapped {'write' if access in (20, 21) else 'access'} at 0x{addr:08X} (size {size}) "
              f"from {cs:04X}:{ip:04X}")
        return False

    # ------------------------------------------------------------------ calls
    def far_call(self, seg, off, regs, timeout=None):
        uc = self.uc
        uc.reg_write(UC_X86_REG_SS, 0x0000)
        uc.reg_write(UC_X86_REG_SP, 0x7000)
        sp = 0x7000 - 4
        uc.mem_write(sp, struct.pack("<HH", RET_OFF, STUB_SEG))
        uc.reg_write(UC_X86_REG_SP, sp)
        for r, v in regs.items():
            uc.reg_write(r, v)
        uc.reg_write(UC_X86_REG_CS, seg)
        uc.reg_write(UC_X86_REG_EIP, off)
        uc.emu_start(seg * 16 + off, STUB_SEG * 16 + RET_OFF, timeout=int((timeout or 0) * 1e6))

    def int_call(self, n, regs):
        """Call int n through the vector, as software would (iret lands on the hlt stub)."""
        uc = self.uc
        off, seg = struct.unpack("<HH", bytes(uc.mem_read(n * 4, 4)))
        sp = 0x7000 - 6
        uc.mem_write(sp, struct.pack("<HHH", RET_OFF, STUB_SEG, 0x0002))
        uc.reg_write(UC_X86_REG_SS, 0)
        uc.reg_write(UC_X86_REG_SP, sp)
        for r, v in regs.items():
            uc.reg_write(r, v)
        uc.reg_write(UC_X86_REG_CS, seg)
        uc.reg_write(UC_X86_REG_EIP, off)
        uc.emu_start(seg * 16 + off, STUB_SEG * 16 + RET_OFF)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rom", default=str(HERE / "vbios/ms8816.rom"))
    ap.add_argument("--trace", default=str(HERE / "vbios/post.trace"))
    ap.add_argument("--hello", action="store_true")
    ap.add_argument("--resume", action="store_true",
                    help="skip the POST: reload the memory image saved after the last one (the card must still be POSTed)")
    ap.add_argument("--teensy", action="store_true",
                    help="run the card's accesses over the Teensy link (setup still goes over JTAG)")
    ap.add_argument("-v", "--verbose", action="store_true")
    a = ap.parse_args()
    rom = Path(a.rom).read_bytes()
    if rom[:2] != b"\x55\xaa" or sum(rom[:rom[2] * 512]) & 0xFF:
        sys.exit(f"{a.rom}: not a valid option ROM (signature/checksum)")
    link = agp.JtagLink()
    try:
        card = agp.Agp(link)
        print(agp.describe(card.probe()))
        if a.resume and card.cfg_read(0x10).rdata & ~0xF == agp.BAR0_BASE:
            print("BARs already mapped")
        else:
            agp.setup(card)
        if a.teensy:
            import teensy
            link.close()
            tl = teensy.TeensyLink()
            link = tl
            if not tl.enable(True) & 2:
                sys.exit("Teensy link would not enable (READY not up): teensy.py wiretest")
            card = teensy.TeensyAgp(tl)
            print("accesses go over the Teensy link")
        trace = open(a.trace, "a" if a.resume else "w")
        m = Machine(card, rom, trace, a.verbose)
        snap = HERE / "vbios/state_after_post.bin"
        if a.resume:
            s = snap.read_bytes()
            m.uc.mem_write(0, s[:0xA0000])
            m.uc.mem_write(0xC0000, s[0xA0000:])
            print(f"resumed from {snap.name} (no POST)")
        else:
            post(m, card)
            s = bytes(m.uc.mem_read(0, 0xA0000)) + bytes(m.uc.mem_read(0xC0000, 0x40000))
            snap.write_bytes(s)
        i10 = struct.unpack("<HH", bytes(m.uc.mem_read(0x40, 4)))
        print(f"int 10h vector: {i10[1]:04X}:{i10[0]:04X}")
        if a.hello:
            hello(m)
        card.flush()
        print(f"streamed {card.streamed} writes ({card.stream_errors} bus errors), {card.count} host transactions")
    finally:
        link.close()


def hello(m):
    t = time.time()
    m.int_call(0x10, {UC_X86_REG_AX: 0x0003})
    print(f"int 10h AX=0003: text mode 3 set ({time.time() - t:.0f} s)")
    text = "hello world"
    for i, ch in enumerate(text):
        m.card.mem_write(0xB8000 + 2 * i, 2, 0x0F00 | ord(ch))   # white on black
    m.a.flush()
    print(f'wrote "{text}" to 0xB8000')


def post(m, card):
    if True:  # noqa: SIM108 (kept as a block: the try/finally below reports on every exit)
        print(f"POST: far call C000:0003, AX={BUS << 8 | DEVFN:04X}")
        t = time.time()
        try:
            m.far_call(0xC000, 0x0003, {UC_X86_REG_AX: BUS << 8 | DEVFN, UC_X86_REG_DS: 0x40, UC_X86_REG_ES: 0})
            m.a.flush()
        except UcError as e:
            cs, ip = m.uc.reg_read(UC_X86_REG_CS), m.uc.reg_read(UC_X86_REG_EIP)
            print(f"emulation stopped: {e} at {cs:04X}:{ip:04X}")
            raise SystemExit(1)
        finally:
            if m.card.trace:
                m.card.trace.flush()
            print(f"  {m.card.n_io} IO + {m.card.n_mem} memory accesses to the card in {time.time() - t:.0f} s, "
                  f"{card.retries} host retries, {m.card.aborts} reads nobody claimed")
            if m.post_codes:
                print("  POST codes:", " ".join(f"{c:02X}" for c in m.post_codes[-20:]))
            if m.unknown_ports:
                print("  other ports touched:", {f"{p:X}": n for p, n in sorted(m.unknown_ports.items())})
        print("POST returned.")


if __name__ == "__main__":
    main()
