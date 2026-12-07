#!/usr/bin/env python3
"""Talk to the GeForce through the Teensy 4.1 on J3 (teensy/ firmware, fpga/teensy_link.v): the fast host link.

  teensy.py ident            firmware ident and pin check
  teensy.py enable|disable   drive the J3 link / let go of every pin (the firmware starts with the pins released)
  teensy.py ping             a no-op round trip through the FPGA's executor (returns its counters)
  teensy.py id               config read of the card's vendor/device ID through the link
  teensy.py bench [N]        N padding records (no bus cycles) then a ping: raw link throughput
  teensy.py bburst [N]       N framebuffer writes (0xD0000000) in burst frames (FPGA build 7): write throughput
  teensy.py stats            the firmware's counters
  teensy.py wiretest         walk each J3 line, compare the Teensy and FPGA ends (FPGA build 6)

The FPGA must run build 5 or later (make -C interface/fpga program). JTAG (agp.py) keeps working alongside.

TeensyAgp offers the same calls as agp.Agp (xfer, queue_write, flush, cfg_read, cfg_write, rd32, wr32, io_read,
io_write), so the POST harness can run over either link.
"""
import struct
import sys
import time
from collections import namedtuple
from pathlib import Path

import serial
from serial.tools import list_ports

sys.path.insert(0, str(Path(__file__).resolve().parent))
import agp  # noqa: E402

FLAG_RESPOND = 1
Result = namedtuple("Result", "rdata status")


def frame(cmd, addr, wdata=0, be_n=0, flags=0):
    v = (cmd << 68) | (be_n << 64) | (addr << 32) | wdata | (flags << 72) | (0xA << 76)
    b = v.to_bytes(10, "little")
    return b + bytes([sum(b) & 0xFF])


def find_port():
    for p in list_ports.comports():
        if p.vid == 0x16C0 and p.pid in (0x0483, 0x0489):
            return p.device
    return None


class TeensyLink:
    def __init__(self, port=None):
        port = port or find_port()
        if not port:
            sys.exit("Teensy not found (USB 16C0:0483): is it plugged in and running teensy/ firmware?")
        self.s = serial.Serial(port, timeout=2)
        self.sync()

    def sync(self):
        """Right after the Teensy (re)enumerates, the first command can be lost: ask for the ident until it answers."""
        self.s.timeout = 0.3
        for _ in range(10):
            self.s.reset_input_buffer()
            self.s.write(b"I")
            r = self.s.read(36)
            if len(r) == 36 and r[:1] == b"I":
                break
        else:
            sys.exit("Teensy: no answer to ident (wrong firmware?)")
        self.s.timeout = 2

    def _rx(self, n):
        b = self.s.read(n)
        if len(b) != n:
            raise IOError(f"Teensy: short reply ({len(b)} of {n} bytes)")
        return b

    def ident(self):
        self.s.write(b"I")
        r = self._rx(1 + 31 + 4)
        return r[1:32].rstrip(b"\0").decode(), struct.unpack("<I", r[32:])[0]

    def enable(self, on=True):
        self.s.write(b"E" + bytes([1 if on else 0]))
        return self._rx(2)[1]

    def set_delay(self, cycles):
        self.s.write(b"D" + struct.pack("<H", cycles))
        self._rx(1)

    def send(self, frames):
        for i in range(0, len(frames), 4096):
            chunk = frames[i:i + 4096]
            self.s.write(b"F" + struct.pack("<H", len(chunk)) + b"".join(chunk))

    def burst(self, addr, words):
        """Memory writes of 32-bit words to addr, addr+4, ... as burst frames (FPGA build 7+: 9 nibbles a word)."""
        for i in range(0, len(words), 16384):
            chunk = words[i:i + 16384]
            self.s.write(b"B" + struct.pack(f"<IH{len(chunk)}I", addr + 4 * i, len(chunk), *chunk))

    def read(self, n):
        """n responses -> [(rdata, status, seq)]; fewer if the FPGA stopped answering."""
        out = []
        while n:
            k = min(n, 256)
            self.s.write(b"R" + struct.pack("<H", k))
            r = self._rx(3)
            got = struct.unpack("<H", r[1:])[0]
            data = self._rx(6 * got)
            for i in range(got):
                v = int.from_bytes(data[6 * i:6 * i + 6], "little")
                if (v >> 36) & 0xF != 5:
                    raise IOError(f"Teensy: response without its marker: {v:012X}")
                out.append((v & 0xFFFFFFFF, (v >> 32) & 7, v >> 40))
            if got < k:
                break
            n -= k
        return out

    def drive(self, levels, mask):
        """Wiring test: drive pins directly (bits: 0-3 D, 4 DIR, 5 CLK, 6 VALID); returns GPIO6 bits 16-23
        {VALID, CLK, READY, DIR, D3..D0} as the Teensy reads them."""
        self.s.write(b"P" + bytes([levels, mask]))
        return self._rx(2)[1]

    def poll(self, mode, mask, want, maxn, fr):
        """Run a read frame on the Teensy until (rdata & mask) == want (mode 0) or != want (mode 1).
        -> (tries, done, (rdata, status, seq) of the last response)"""
        self.s.write(b"Q" + struct.pack("<BIII", mode, mask, want, maxn) + fr)
        r = self._rx(1 + 4 + 1 + 6)
        tries, done = struct.unpack("<I", r[1:5])[0], r[5]
        v = int.from_bytes(r[6:12], "little")
        return tries, done, (v & 0xFFFFFFFF, (v >> 32) & 7, v >> 40)

    def stats(self):
        self.s.write(b"S")
        r = self._rx(1 + 12 + 4)
        frames, rto, pto = struct.unpack("<III", r[1:13])
        return dict(frames=frames, ready_timeouts=rto, response_timeouts=pto, enabled=r[13], ready=r[14],
                    delay=struct.unpack("<H", r[15:17])[0])

    def close(self):
        self.s.close()


class TeensyAgp:
    """agp.Agp's transaction calls over the Teensy link. Writes are queued and sent in bulk; a read (or flush with
    wait) sends everything queued plus the read, then collects the answer, checking its sequence number."""

    def __init__(self, link, seq=None):
        self.t = link
        self.queue = []
        self.seq = seq
        self.streamed = self.count = 0
        self.stream_errors = 0
        self.retries = 0
        if self.seq is None:
            self.ping()

    def _expect(self, n):
        r = self.t.read(n)
        if len(r) != n:
            raise agp.BusError(f"Teensy link: {len(r)} of {n} responses (FPGA not answering: build 5 loaded?)")
        for rdata, status, seq in r:
            if self.seq is not None and seq != self.seq:
                raise agp.BusError(f"Teensy link: response {seq} where {self.seq} was expected (lost frames?)")
            self.seq = (seq + 1) & 0xFF
        return r

    def ping(self):
        """Fence: every frame sent so far has run. Returns the executor's (records run, records failed)."""
        self.queue.append(frame(0, 0, flags=FLAG_RESPOND))
        self.t.send(self.queue)
        self.queue = []
        rdata, _, _ = self._expect(1)[0]
        return rdata & 0xFFFF, rdata >> 16

    def queue_write(self, cmd, addr, wdata, be_n):
        self.queue.append(frame(cmd, addr, wdata, be_n))
        self.streamed += 1
        if len(self.queue) >= 4096:
            self.t.send(self.queue)
            self.queue = []

    def burst32(self, addr, words):
        """Consecutive 32-bit memory writes, posted, in order with everything queued before them."""
        if self.queue:
            self.t.send(self.queue)
            self.queue = []
        self.t.burst(addr, list(words))
        self.streamed += len(words)

    def flush(self, wait=True):
        if wait:
            before = getattr(self, "_err", None)
            _, err = self.ping()
            if before is not None and err != before:
                self.stream_errors += (err - before) & 0xFFFF
            self._err = err
        elif self.queue:
            self.t.send(self.queue)
            self.queue = []

    def xfer(self, cmd, addr, wdata=0, be_n=0, check=True, retries=200):
        if cmd in (agp.CMD["mem_write"], agp.CMD["io_write"]):
            self.queue_write(cmd, addr, wdata, be_n)
            return None
        self.queue.append(frame(cmd, addr, wdata, be_n, FLAG_RESPOND))
        self.t.send(self.queue)
        self.queue = []
        self.count += 1
        rdata, status, _ = self._expect(1)[0]
        if status == 1 and cmd != agp.CMD["cfg_read"] and not (cmd & 1):
            rdata = 0xFFFFFFFF                      # master abort reads all-ones, as on a PC
        r = Result(rdata, status)
        if check and status not in (0, 1):
            raise agp.BusError(f"cmd {cmd:X} at {addr:08X}: {agp.STATUS.get(status, status)}")
        return r

    def io_poll(self, port, imm, stop_nonzero, maxn=2_000_000):
        """Read an 8-bit port until (value & imm) != 0 (stop_nonzero) or == 0, looping on the Teensy.
        Returns (value, reads)."""
        if self.queue:
            self.t.send(self.queue)
            self.queue = []
        lane = port & 3
        fr = frame(agp.CMD["io_read"], port, 0, 0xF & ~(1 << lane), FLAG_RESPOND)
        tries, done, (rdata, status, seq) = self.t.poll(1 if stop_nonzero else 0, imm << (8 * lane), 0, maxn, fr)
        if tries == 0:
            raise agp.BusError("Teensy poll: no response from the FPGA")
        if self.seq is not None and seq != (self.seq + tries - 1) & 0xFF:
            raise agp.BusError(f"Teensy poll: response {seq} after {tries} tries, expected {(self.seq + tries - 1) & 0xFF}")
        self.seq = (seq + 1) & 0xFF
        self.count += tries
        if not done:
            print(f"  poll of port {port:03X} gave up after {tries} reads (value {(rdata >> 8 * lane) & 0xFF:02X})")
        return (rdata >> (8 * lane)) & 0xFF, tries

    # the same helpers as agp.Agp
    def cfg_read(self, reg, func=0):
        return self.xfer(agp.CMD["cfg_read"], (1 << 16) | (func << 8) | (reg & 0xFC), check=False)

    def cfg_write(self, reg, val, func=0):
        return self.xfer(agp.CMD["cfg_write"], (1 << 16) | (func << 8) | (reg & 0xFC), val)

    def rd32(self, addr):
        return self.xfer(agp.CMD["mem_read"], addr).rdata

    def wr32(self, addr, val):
        self.xfer(agp.CMD["mem_write"], addr, val)

    def io_read(self, port, size=1):
        lane = port & 3
        be = ((1 << size) - 1) << lane
        v = self.xfer(agp.CMD["io_read"], port, 0, 0xF & ~be).rdata
        return (v >> (8 * lane)) & ((1 << (8 * size)) - 1)

    def io_write(self, port, val, size=1):
        lane = port & 3
        be = ((1 << size) - 1) << lane
        self.xfer(agp.CMD["io_write"], port, (val << (8 * lane)) & 0xFFFFFFFF, 0xF & ~be)


def wiretest(t):
    """Drive each J3 line from the Teensy and read what the FPGA sees (JTAG probe, build 6), then the reverse for
    READY. D is only ever driven while DIR is high, when the FPGA keeps its D drivers off."""
    link = agp.JtagLink()
    try:
        p = agp.Probe(link.read_probe())
        if p.build < 6:
            sys.exit(f"FPGA build {p.build}: the wiring test needs build 6 (make -C interface/fpga program)")
        names = ["D0", "D1", "D2", "D3", "DIR", "CLK", "VALID"]
        # FPGA t_pins: {READY, DIR, VALID, CLK, D3..D0}; Teensy bits here: 0-3 D, 4 DIR, 5 CLK, 6 VALID
        def fpga_view():
            v = agp.Probe(link.read_probe()).t_pins
            return {"D0": v & 1, "D1": v >> 1 & 1, "D2": v >> 2 & 1, "D3": v >> 3 & 1, "CLK": v >> 4 & 1,
                    "VALID": v >> 5 & 1, "DIR": v >> 6 & 1, "READY": v >> 7 & 1}
        def teensy_view(r):
            return {"D0": r & 1, "D1": r >> 1 & 1, "D2": r >> 2 & 1, "D3": r >> 3 & 1, "DIR": r >> 4 & 1,
                    "READY": r >> 5 & 1, "CLK": r >> 6 & 1, "VALID": r >> 7 & 1}
        ok = True
        base = 0x10                                   # DIR high, everything else low, all driven
        for name in [None] + [n for n in names if n != "DIR"]:
            lv = base | (0 if name is None else 1 << names.index(name))
            tv = teensy_view(t.drive(lv, 0x7F))
            time.sleep(0.01)
            fv = fpga_view()
            want = {n: (lv >> i) & 1 for i, n in enumerate(names)}
            bad = [n for n in names if fv[n] != want[n]]
            label = "all low (DIR high)" if name is None else f"{name} high"
            print(f"  {label:20s} FPGA sees " + " ".join(f"{n}={fv[n]}" for n in names) +
                  f"  READY: FPGA drives {fv['READY']}, Teensy reads {tv['READY']}" +
                  ("" if not bad else f"   <- MISMATCH {', '.join(bad)}"))
            ok &= not bad
        # DIR low: the FPGA takes D (it drives the last nibble, 0 after reset) and READY becomes the handshake
        tv = teensy_view(t.drive(0x00, 0x70))
        time.sleep(0.01)
        fv = fpga_view()
        print(f"  {'DIR low':20s} FPGA sees DIR={fv['DIR']}, drives READY={fv['READY']}; Teensy reads READY={tv['READY']}"
              + ("" if fv["DIR"] == 0 else "   <- MISMATCH DIR"))
        ok &= fv["DIR"] == 0
        tv = teensy_view(t.drive(0x10, 0x70))
        time.sleep(0.01)
        fv = fpga_view()
        tv = teensy_view(t.drive(0x10, 0x70))
        print(f"  {'DIR high again':20s} FPGA READY={fv['READY']} (room for frames: expect 1), Teensy reads {tv['READY']}"
              + ("" if fv["READY"] == tv["READY"] == 1 else "   <- READY not getting through"))
        ok &= fv["READY"] == tv["READY"] == 1
        t.drive(0, 0)
        print("wiring OK" if ok else "wiring has faults (see above); pins released")
    finally:
        t.drive(0, 0)
        link.close()


def main():
    cmd = sys.argv[1] if len(sys.argv) > 1 else "ident"
    t = TeensyLink()
    try:
        if cmd == "ident":
            name, bad = t.ident()
            print(f"{name}; pins {'as expected' if not bad else f'MISMATCH mask 0x{bad:02X}'}")
        elif cmd in ("enable", "disable"):
            r = t.enable(cmd == "enable")
            if cmd == "enable" and not r & 2:
                sys.exit("not enabled: READY did not come up, so the pins were released again "
                         "(is the Nano powered and running build 5 or later? agp.py status)")
            print(f"link {'driven' if r & 2 else 'released'}; READY reads {r & 1}")
        elif cmd == "wiretest":
            wiretest(t)
        elif cmd == "stats":
            print(t.stats())
        elif cmd == "ping":
            a = TeensyAgp(t)                       # pings once to learn the response sequence
            t0 = time.perf_counter()
            ran, err = a.ping()
            dt = time.perf_counter() - t0
            print(f"ping ok, round trip {dt * 1000:.2f} ms: executor has run {ran} records, {err} failed "
                  f"(16-bit counters, shared with JTAG)")
        elif cmd == "id":
            a = TeensyAgp(t)
            r = a.cfg_read(0x00)
            print(f"cfg 0x00 = 0x{r.rdata:08X} (status {r.status}): "
                  f"{agp.NV_DEVICES.get(r.rdata >> 16, 'unknown device')}" if r.status == 0 else
                  f"cfg read: {agp.STATUS.get(r.status, r.status)}")
        elif cmd == "bench":
            n = int(sys.argv[2]) if len(sys.argv) > 2 else 100000
            a = TeensyAgp(t)
            ran0, _ = a.ping()
            t0 = time.perf_counter()
            for _ in range(n):
                a.queue.append(frame(0, 0))
                if len(a.queue) >= 4096:
                    t.send(a.queue)
                    a.queue = []
            ran, err = a.ping()
            dt = time.perf_counter() - t0
            got = (ran - ran0 - 1) & 0xFFFF
            print(f"{n} records in {dt:.3f} s: {n / dt:,.0f} records/s, {n * 11 / dt / 1e6:.2f} MB/s of frames; "
                  f"executor counted {got} (mod 65536: expected {n & 0xFFFF}); {t.stats()}")
        elif cmd == "bburst":
            n = int(sys.argv[2]) if len(sys.argv) > 2 else 100000
            a = TeensyAgp(t)
            ran0, _ = a.ping()
            t0 = time.perf_counter()
            for i in range(0, n, 16384):                 # writes to RAMIN-free scratch: the framebuffer's start
                a.burst32(0xD0000000, [0x00FF00FF] * min(16384, n - i))
            ran, err = a.ping()
            dt = time.perf_counter() - t0
            got = (ran - ran0 - 1) & 0xFFFF
            print(f"{n} burst words in {dt:.3f} s: {n / dt:,.0f} words/s; executor counted {got} "
                  f"(mod 65536: expected {n & 0xFFFF}), {err} failed; {t.stats()}")
        else:
            sys.exit(__doc__)
    finally:
        t.close()


if __name__ == "__main__":
    main()
