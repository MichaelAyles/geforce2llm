#!/usr/bin/env python3
"""Talk to the GeForce over the FPGA's PCI host (interface/fpga), through JTAG Sources and Probes.

  agp.py status              power / reset / ready state of the card
  agp.py id                  config read of register 0x00: vendor and device ID
  agp.py cfg [REG ...]       config reads (default: the first 0x40 bytes of the header)
  agp.py reset               pulse the card's RST# (200 ms low, then ~1 s before it is ready again)

One quartus_stp session (in the raetro/quartus container) stays open for the whole run; each transaction is
one JTAG scan (writes) or two (reads).

  agp.py cfgw REG VAL         config write
  agp.py setup               size and map BAR0 (registers) / BAR1 (framebuffer), enable IO + memory decode
  agp.py boot                read PMC_BOOT_0 (the GPU's chip ID register, BAR0 + 0)
  agp.py rd ADDR [N]         memory reads (32-bit)      agp.py wr ADDR VAL       memory write
  agp.py ior PORT [SIZE]     IO read                    agp.py iow PORT VAL [SIZE]
"""
import argparse
import os
import queue
import threading
import shutil
import subprocess
import sys
import time

IMAGE = os.environ.get("QUARTUS_IMAGE", "docker.io/raetro/quartus:21.1.1")
SRC_W, PROBE_W = 74, 256   # a 256-bit read of build 4's 200-bit probe still gives its 200 bits
REC_BITS = 72
STREAM_CHUNK = 8192            # records per scan
CMD = dict(io_read=0x2, io_write=0x3, mem_read=0x6, mem_write=0x7, cfg_read=0xA, cfg_write=0xB)
STATUS = {0: "ok", 1: "master abort (no DEVSEL#)", 2: "retry / disconnect without data", 3: "target abort",
          4: "timeout (no TRDY# in 64 clocks)"}
NV_DEVICES = {0x0110: "GeForce2 MX/MX 400", 0x0111: "GeForce2 MX 100/200", 0x0112: "GeForce2 Go",
              0x0113: "Quadro2 MXR/EX/Go"}


class JtagLink:
    """A persistent quartus_stp -s session in a container, holding the FPGA's virtual JTAG node (jtag_link.v).

    Tcl procs on the Quartus side keep each operation to one line: `w HEX` (source register), `r` (probe),
    `b NBITS HEX` (a block of 72-bit records into the stream FIFO). Nothing waits for an answer except reads;
    a reader thread drains Quartus's output.
    """

    def __init__(self, verbose=False):
        engine = shutil.which("docker") or shutil.which("podman")
        if not engine:
            sys.exit("need docker or podman for the Quartus container")
        self.verbose = verbose
        self.p = subprocess.Popen(
            [engine, "run", "-i", "--rm", "--privileged", "-v", "/dev/bus/usb:/dev/bus/usb", IMAGE, "quartus_stp", "-s"],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
        self.q = queue.Queue()
        threading.Thread(target=self._reader, daemon=True).start()
        out = self.tcl("""set hw [lindex [get_hardware_names] 0]
set dev [lindex [get_device_names -hardware_name $hw] 0]
puts "DEV=$dev"
open_device -hardware_name $hw -device_name $dev
device_lock -timeout 10000
set ::ir -1
proc ir {v} { if {$::ir != $v} { device_virtual_ir_shift -instance_index 0 -ir_value $v -no_captured_ir_value; set ::ir $v } }
proc w {v} { ir 3; device_virtual_dr_shift -instance_index 0 -length 74 -dr_value $v -value_in_hex -no_captured_dr_value }
proc r {} { ir 2; puts "P=[device_virtual_dr_shift -instance_index 0 -length 256 -dr_value [string repeat 0 64] -value_in_hex]" }
proc s {} { ir 0; puts "S=[device_virtual_dr_shift -instance_index 0 -length 74 -dr_value [string repeat 0 19] -value_in_hex]" }
proc b {n v} { ir 1; device_virtual_dr_shift -instance_index 0 -length $n -dr_value $v -value_in_hex -no_captured_dr_value }
puts "OPEN=ok"
""")
        if not any("OPEN=ok" in l for l in out):
            self.close()
            sys.exit("could not open the virtual JTAG link: is the interface build loaded? (make -C interface/fpga program)\n"
                     + "\n".join(out[-10:]))
        # start from whatever the source register holds, so opening a session never fires a transaction
        self.src = int(self.ask("s", "S="), 16)

    def _reader(self):
        for l in self.p.stdout:
            self.q.put(l)
        self.q.put(None)

    def _line(self, timeout=30):
        l = self.q.get(timeout=timeout)
        if l is None:
            raise RuntimeError("quartus_stp exited")
        if self.verbose:
            print("  stp:", l.rstrip())
        return l

    def send(self, line):
        self.p.stdin.write(line + "\n")
        self.p.stdin.flush()

    def tcl(self, script):
        for line in script.strip().splitlines():
            self.p.stdin.write(line + "\n")
        self.send('puts "@@DONE@@"')
        out = []
        while True:
            l = self._line()
            if "@@DONE@@" in l and "puts" not in l:
                return [x for x in out if x.strip()]
            out.append(l.rstrip())

    def ask(self, cmd, key):
        self.send(cmd)
        while True:
            l = self._line()
            if key in l:
                return l.split(key)[1].strip()

    def write_src(self, v):
        self.src = v
        self.send(f"w {v:0{(SRC_W + 3) // 4}X}")

    def read_probe(self):
        return int(self.ask("r", "P="), 16)

    def stream(self, nbits, hexval):
        self.send(f"b {nbits} {hexval}")

    def close(self):
        try:
            self.p.stdin.write("device_unlock\nclose_device\nexit\n")
            self.p.stdin.flush()
            self.p.wait(timeout=10)
        except Exception:
            self.p.kill()


def bits(v, lo, n):
    return (v >> lo) & ((1 << n) - 1)


class Probe:
    def __init__(self, v):
        self.raw = v
        self.rdata, self.status, self.devsel_at, self.waits = bits(v, 0, 32), bits(v, 32, 3), bits(v, 35, 4), bits(v, 39, 8)
        self.done_t, self.busy, self.pgood, self.rst_rel, self.ready = (bits(v, k, 1) for k in range(47, 52))
        self.inta, self.req, self.rpar_ok, self.locked, self.perr, self.serr = (bits(v, k, 1) for k in range(52, 58))
        self.build = bits(v, 58, 6)
        self.hw_retries = bits(v, 64, 16)
        self.ex_cnt, self.ex_err = bits(v, 80, 16), bits(v, 96, 16)
        self.fifo_empty, self.ex_idle, self.overflow = bits(v, 112, 1), bits(v, 113, 1), bits(v, 114, 1)
        # Teensy link on J3 (build 5)
        self.t_ok, self.t_bad, self.t_seq = bits(v, 200, 16), bits(v, 216, 16), bits(v, 232, 8)
        self.t_ovf, self.t_empty = bits(v, 240, 1), bits(v, 241, 1)
        self.t_pins = bits(v, 242, 8)     # build 6: {READY, DIR, VALID, CLK, D3..D0} at the FPGA


class Agp:
    def __init__(self, link):
        self.l = link
        p = self.probe()
        if p.build < 4:
            sys.exit(f"FPGA build {p.build} predates the aligned stream link: make -C interface/fpga program")
        self.done = p.done_t      # done toggles once per completed host transaction
        self.ex_cnt = p.ex_cnt    # streamed records executed (16-bit counter)
        self.ex_err = p.ex_err
        self.queue = []
        self.unconfirmed = False  # records sent that the FPGA has not been seen to finish
        self.streamed = self.stream_errors = 0
        self.count = 0
        self.retries = 0
        self.calibrate()

    def calibrate(self):
        """Stream one harmless record (a memory read of PMC_BOOT_0) and check the FPGA ran exactly that record.
        A misaligned stream turns every write into a different transaction, so nothing is streamed unless this
        passes."""
        rec = (CMD["mem_read"] << 68) | (0 << 64) | (BAR0_BASE << 32) | 0x5A5A5A5A
        self.l.stream(REC_BITS, f"{rec:0{REC_BITS // 4}X}")
        self.ex_cnt = (self.ex_cnt + 1) & 0xFFFF
        for _ in range(50):
            v = self.l.read_probe()
            p = Probe(v)
            if p.ex_cnt == self.ex_cnt and p.ex_idle:
                break
        got = (v >> 128) & ((1 << REC_BITS) - 1)
        if got != rec:
            raise RuntimeError(f"stream calibration failed: sent {rec:018X}, FPGA ran {got:018X}")
        self.ex_err = p.ex_err

    def probe(self):
        return Probe(self.l.read_probe())

    def queue_write(self, cmd, addr, wdata, be_n):
        self.queue.append((cmd << 68) | (be_n << 64) | (addr << 32) | wdata)
        if len(self.queue) >= STREAM_CHUNK:
            self.flush(wait=False)

    def flush(self, wait=True):
        """Send queued writes as one scan; with wait, block until the FPGA has run all of them."""
        if self.queue:
            q, self.queue = self.queue, []
            v = 0
            for i, r in enumerate(q):
                v |= r << (REC_BITS * i)
            self.l.stream(REC_BITS * len(q), f"{v:0{len(q) * REC_BITS // 4}X}")
            self.ex_cnt = (self.ex_cnt + len(q)) & 0xFFFF
            self.streamed += len(q)
            self.unconfirmed = True
        if not wait or not self.unconfirmed:
            return
        for _ in range(2000):
            p = self.probe()
            if p.overflow:
                raise RuntimeError("stream FIFO overflowed: records were lost")
            if p.ex_cnt == self.ex_cnt and p.fifo_empty and p.ex_idle:
                d = (p.ex_err - self.ex_err) & 0xFFFF
                self.ex_err = p.ex_err
                self.stream_errors += d
                self.unconfirmed = False
                return
        raise RuntimeError(f"stream never drained: executed {p.ex_cnt}, expected {self.ex_cnt}")

    def xfer(self, cmd, addr, wdata=0, be_n=0, check=True, retries=200):
        """One transaction, repeated while the target answers retry (PCI delayed transactions).
        Memory and IO writes are queued and streamed (returns None); anything else flushes the queue first,
        so the card sees every access in program order."""
        if cmd in (CMD["mem_write"], CMD["io_write"]):
            self.queue_write(cmd, addr, wdata, be_n)
            return None
        self.flush()
        for _ in range(retries):
            p = self._xfer1(cmd, addr, wdata, be_n)
            if p is None or p.status != 2:
                break
            self.retries += 1
        if p is not None and check and p.status != 0:
            raise BusError(f"{cmd:X} @ 0x{addr:08X}: {STATUS.get(p.status, p.status)}")
        return p

    def _xfer1(self, cmd, addr, wdata, be_n):
        go = bits(self.l.src, 72, 1)
        hold = self.l.src & (1 << 73)
        self.l.write_src(hold | ((go ^ 1) << 72) | (cmd << 68) | (be_n << 64) | (addr << 32) | wdata)
        self.done ^= 1
        self.count += 1
        for _ in range(20):
            p = self.probe()
            if p.done_t == self.done and not p.busy:
                return p
            if not p.ready:
                raise RuntimeError("card not ready: " + describe(p))
        raise RuntimeError("transaction never completed: " + describe(p))

    # type 0 configuration cycles; on AGP the card's IDSEL is AD16
    def cfg_read(self, reg, func=0):
        return self.xfer(CMD["cfg_read"], (1 << 16) | (func << 8) | (reg & 0xFC), check=False)

    def cfg_write(self, reg, val, func=0):
        return self.xfer(CMD["cfg_write"], (1 << 16) | (func << 8) | (reg & 0xFC), val)

    def rd32(self, addr):
        return self.xfer(CMD["mem_read"], addr & ~3).rdata

    def wr32(self, addr, val):
        self.xfer(CMD["mem_write"], addr & ~3, val)

    def mem8_write(self, addr, val):
        lane = addr & 3
        self.xfer(CMD["mem_write"], addr & ~3, (val & 0xFF) << (8 * lane), 0xF & ~(1 << lane))

    # IO cycles carry the full byte address; byte enables select the lane
    def io_read(self, port, size=1):
        lane = port & 3
        be = ((1 << size) - 1) << lane
        v = self.xfer(CMD["io_read"], port, 0, 0xF & ~be).rdata
        return (v >> (8 * lane)) & ((1 << (8 * size)) - 1)

    def io_write(self, port, val, size=1):
        lane = port & 3
        be = ((1 << size) - 1) << lane
        self.xfer(CMD["io_write"], port, (val << (8 * lane)) & 0xFFFFFFFF, 0xF & ~be)

    def bar_size(self, reg):
        old = self.cfg_read(reg).rdata
        self.cfg_write(reg, 0xFFFFFFFF)
        v = self.cfg_read(reg).rdata
        self.cfg_write(reg, old)
        mask = v & (~0x3 if v & 1 else ~0xF) & 0xFFFFFFFF
        return (old, v, ((~mask) & 0xFFFFFFFF) + 1 if mask else 0)

    def hold_reset(self, on):
        self.l.write_src((self.l.src & ~(1 << 73)) | (int(on) << 73))


class BusError(Exception):
    pass


BAR0_BASE, BAR1_BASE = 0xE0000000, 0xD0000000     # registers (16 MB), framebuffer (prefetchable)


def setup(agp):
    """Size and assign BAR0/BAR1, enable memory + IO decode (which also turns on legacy VGA decode)."""
    for reg, base, what in ((0x10, BAR0_BASE, "BAR0 registers"), (0x14, BAR1_BASE, "BAR1 framebuffer")):
        old, probe, size = agp.bar_size(reg)
        agp.cfg_write(reg, base)
        print(f"{what}: {size >> 20} MB ({'prefetchable ' if probe & 8 else ''}mem), at 0x{agp.cfg_read(reg).rdata:08X}")
    cmd = agp.cfg_read(0x04).rdata
    agp.cfg_write(0x04, (cmd & 0xFFFF0000) | (cmd & 0xFFFF) | 0x3)
    print(f"command: 0x{agp.cfg_read(0x04).rdata & 0xFFFF:04X} (IO + memory decode)")


def describe(p):
    s = [f"build {p.build}", "PLL locked" if p.locked else "PLL NOT locked",
         "CARD_PGOOD ok" if p.pgood else "CARD_PGOOD low (carrier 12 V off?)",
         "RST# released" if p.rst_rel else "RST# held low", "ready" if p.ready else "not ready yet"]
    if p.inta:
        s.append("INTA# asserted")
    if p.req:
        s.append("REQ# asserted")
    if p.perr or p.serr:
        s.append(f"PERR#={'low' if p.perr else 'high'} SERR#={'low' if p.serr else 'high'}")
    if p.build >= 5:
        s.append(f"Teensy link: {p.t_ok} frames in, {p.t_bad} rejected, {p.t_seq} responses"
                 + (", FIFO OVERFLOWED" if p.t_ovf else ""))
    return ", ".join(s)


def show(p, what):
    if p.status != 0:
        return f"{what}: {STATUS.get(p.status, p.status)} (DEVSEL# at clock {p.devsel_at or '-'})"
    return (f"{what}: 0x{p.rdata:08X}  (DEVSEL# clock {p.devsel_at}, {p.waits} wait, "
            f"parity {'ok' if p.rpar_ok else 'BAD'})")


def wait_ready(agp, timeout=5.0):
    t = time.time()
    while True:
        p = agp.probe()
        if p.ready or time.time() - t > timeout:
            return p
        time.sleep(0.2)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["status", "id", "cfg", "cfgw", "reset", "setup", "rd", "wr", "ior", "iow", "boot"])
    ap.add_argument("args", nargs="*")
    ap.add_argument("-v", "--verbose", action="store_true")
    a = ap.parse_args()
    n = [int(x, 0) for x in a.args]
    link = JtagLink(a.verbose)
    try:
        agp = Agp(link)
        p = agp.probe()
        print(describe(p))
        if a.cmd == "status":
            return
        if a.cmd == "reset":
            agp.hold_reset(True)
            time.sleep(0.1)
            agp.hold_reset(False)
            print("reset pulsed; " + describe(wait_ready(agp)))
            return
        if not p.ready:
            p = wait_ready(agp)
            if not p.ready:
                sys.exit("card not ready: " + describe(p))
        if a.cmd == "id":
            p = agp.cfg_read(0x00)
            print(show(p, "cfg 0x00"))
            if p.status == 0:
                ven, dev = p.rdata & 0xFFFF, p.rdata >> 16
                name = NV_DEVICES.get(dev, "unknown device") if ven == 0x10DE else "not NVIDIA"
                print(f"vendor 0x{ven:04X}, device 0x{dev:04X}: {name}")
        elif a.cmd == "cfg":
            for r in n or list(range(0, 0x40, 4)):
                print(show(agp.cfg_read(r), f"cfg 0x{r:02X}"))
        elif a.cmd == "cfgw":
            agp.cfg_write(n[0], n[1])
            print(show(agp.cfg_read(n[0]), f"cfg 0x{n[0]:02X}"))
        elif a.cmd == "setup":
            setup(agp)
        elif a.cmd == "rd":
            for i in range(n[1] if len(n) > 1 else 1):
                print(f"0x{n[0] + 4 * i:08X}: 0x{agp.rd32(n[0] + 4 * i):08X}")
        elif a.cmd == "wr":
            agp.wr32(n[0], n[1])
        elif a.cmd == "ior":
            size = n[1] if len(n) > 1 else 1
            print(f"port 0x{n[0]:04X}: 0x{agp.io_read(n[0], size):0{2 * size}X}")
        elif a.cmd == "iow":
            agp.io_write(n[0], n[1], n[2] if len(n) > 2 else 1)
        elif a.cmd == "boot":
            if agp.cfg_read(0x10).rdata & ~0xF != BAR0_BASE:
                setup(agp)
            b = agp.rd32(BAR0_BASE)
            print(f"PMC_BOOT_0: 0x{b:08X}  (chipset NV{(b >> 20) & 0xFF:X}, revision 0x{b & 0xFF:02X})")
        agp.flush()
    except BusError as e:
        sys.exit(f"bus error: {e}")
    finally:
        link.close()


if __name__ == "__main__":
    main()
