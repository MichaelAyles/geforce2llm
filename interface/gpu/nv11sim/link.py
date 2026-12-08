"""The simulator behind the host code's own interfaces.

  SimAgp          the calls of host/teensy.py TeensyAgp (and agp.Agp): rd32, wr32, burst32, io_read, io_write,
                  queue_write, flush, ping, xfer, cfg_read, cfg_write, io_poll. nv11.Nv11(SimAgp(...)) works as on
                  the card.
  FakeTeensyLink  the calls scripts make on teensy.TeensyLink (enable, stats, set_delay, close, ...).
  install()       puts a module named `teensy` into sys.modules whose TeensyLink / TeensyAgp are the two above,
                  all sharing one simulated card, so unmodified scripts (measure*.py, doom_probe.py, jump_trick.py,
                  exec/run.py, exec/run_mz.py, host/scanout.py ...) run against the simulator. See run.py.
"""
import sys
import types
from collections import namedtuple

from card import Nv11Sim

Result = namedtuple("Result", "rdata status")
CMD = dict(io_read=0x2, io_write=0x3, mem_read=0x6, mem_write=0x7, cfg_read=0xA, cfg_write=0xB)

PCI_CFG = {0x00: 0x011010DE, 0x04: 0x02B00007, 0x08: 0x030000B2, 0x10: 0xE0000000, 0x14: 0xD0000008}


class SimAgp:
    def __init__(self, card=None, link=None, seq=None, **kw):
        self.card = card if card is not None else Nv11Sim(**kw)
        self.t = link
        self.queue = []
        self.seq = 0
        self.streamed = self.count = self.stream_errors = self.retries = 0
        self.cfg = dict(PCI_CFG)

    # the data path
    def rd32(self, addr):
        self.count += 1
        return self.card.rd32(addr)

    def wr32(self, addr, val):
        self.streamed += 1
        self.card.wr32(addr, val)

    def burst32(self, addr, words):
        self.streamed += len(words)
        self.card.burst32(addr, words)

    def io_read(self, port, size=1):
        return self.card.io_read(port, size)

    def io_write(self, port, val, size=1):
        self.card.io_write(port, val, size)

    def queue_write(self, cmd, addr, wdata, be_n):
        """agp-style record: be_n are active-low byte enables"""
        lanes = [k for k in range(4) if not (be_n >> k) & 1]
        if cmd == CMD["io_write"]:
            for k in lanes:
                self.card.io_write((addr & ~3) + k, (wdata >> (8 * k)) & 0xFF, 1)
        elif cmd == CMD["mem_write"]:
            if len(lanes) == 4:
                self.card.wr32(addr & ~3, wdata)
            else:
                old = self.card.rd32(addr & ~3)
                m = sum(0xFF << (8 * k) for k in lanes)
                self.card.wr32(addr & ~3, (old & ~m) | (wdata & m))
        elif cmd == CMD["cfg_write"]:
            self.cfg_write(addr & 0xFC, wdata)
        self.streamed += 1

    def xfer(self, cmd, addr, wdata=0, be_n=0, check=True, retries=200):
        if cmd in (CMD["mem_write"], CMD["io_write"], CMD["cfg_write"]):
            self.queue_write(cmd, addr, wdata, be_n)
            return None
        if cmd == CMD["mem_read"]:
            return Result(self.rd32(addr & ~3), 0)
        if cmd == CMD["io_read"]:
            lanes = [k for k in range(4) if not (be_n >> k) & 1]
            v = 0
            for k in lanes:
                v |= self.card.io_read((addr & ~3) + k) << (8 * k)
            return Result(v, 0)
        if cmd == CMD["cfg_read"]:
            return self.cfg_read(addr & 0xFC)
        return Result(0, 0)

    def flush(self, wait=True):
        pass

    def ping(self):
        return 0, 0

    def cfg_read(self, reg, func=0):
        return Result(self.cfg.get(reg & 0xFC, 0), 0)

    def cfg_write(self, reg, val, func=0):
        self.cfg[reg & 0xFC] = val
        return None

    def io_poll(self, port, imm, stop_nonzero, maxn=2_000_000):
        for i in range(1, maxn + 1):
            v = self.card.io_read(port)
            if bool(v & imm) == bool(stop_nonzero):
                return v, i
        return v, maxn

    def note(self, text):
        self.card.note(text)


class FakeTeensyLink:
    def __init__(self, port=None, card=None):
        self.card = card
        self.delay = 16

    def sync(self):
        pass

    def ident(self):
        return "nv11sim (simulated card, no Teensy)", 0

    def enable(self, on=True):
        return 3 if on else 0

    def set_delay(self, cycles):
        self.delay = cycles

    def stats(self):
        return dict(frames=0, ready_timeouts=0, response_timeouts=0, enabled=1, ready=1, delay=self.delay)

    def close(self):
        pass

    def send(self, frames):
        raise NotImplementedError("raw link frames are not simulated: use TeensyAgp calls")

    def burst(self, addr, words):
        self.card.burst32(addr, words)


_CARD = None


def shared_card(**kw):
    global _CARD
    if _CARD is None:
        _CARD = Nv11Sim(**kw)
    return _CARD


def install(**kw):
    """make `import teensy` (and `import agp` for its constants) return simulator-backed stand-ins"""
    card = shared_card(**kw)
    m = types.ModuleType("teensy")
    m.__file__ = __file__
    m.SIMULATED = True
    m.Result = Result
    m.FLAG_RESPOND = 1
    m.find_port = lambda: "sim"
    m.frame = lambda *a, **k: b""

    def TeensyLink(port=None):
        return FakeTeensyLink(port, card)

    def TeensyAgp(link=None, seq=None):
        return SimAgp(card, link, seq)
    m.TeensyLink, m.TeensyAgp = TeensyLink, TeensyAgp
    m.card = card
    sys.modules["teensy"] = m
    a = types.ModuleType("agp")
    a.CMD = CMD
    a.BusError = IOError
    a.STATUS = {0: "ok", 1: "master abort"}
    a.NV_DEVICES = {0x0110: "GeForce2 MX (NV11)"}
    a.BAR0_BASE, a.BAR1_BASE = 0xE0000000, 0xD0000000
    sys.modules.setdefault("agp", a)
    return card
