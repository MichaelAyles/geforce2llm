"""Fewer link transactions per resident token (host side only; the command stream is unchanged).

PiecedNv11Card today, per token, over the Teensy link:
  * every changed slot dword: its own fb_write -> its own USB burst (Minueza: up to 141; stories260K: ~32-72)
  * the embedding row (plan D): one burst
  * sync(): fence + kick (burst, a flush read, the PUT write), then wait_idle: GET polls, REF polls, a
    PGRAPH_STATUS poll, check_errors (PMC, PFIFO, PGRAPH interrupt reads...), then read32 for the token id
Measured: a 2-pass resident run_all costs 1.5-2.0 ms end to end (passcost.log, n = 2), i.e. that fixed part.

FastPiecedCard:
  * patches and the chain JUMP patches go out as queued single-dword write frames (TeensyAgp.queue_write): one
    USB transfer for all of them, sent with the kick's burst
  * wait: REF only (the puller writes REF after the engine has gone idle: the same property the barrier relies
    on), polled on the Teensy itself (TeensyLink.poll with a memory-read frame: one USB round trip) when
    poll_on_teensy, else a Python loop of rd()
  * check_errors every `check_every` tokens instead of every token (errors latch, nothing is lost but timing)
FastResidentCard: the same for ResidentNv11Card (stories260K, one segment per Tp).

Untested on hardware; card_bench.py --host measures both against the stock classes.
"""
import time

import nv11
from nv11card import PiecedNv11Card, ResidentNv11Card


class _FastSync:
    poll_on_teensy = False
    check_every = 64

    def _setup_fast(self):
        self.ntok = 0
        self.qw = hasattr(self.gpu.card, "queue_write")

    def _wr(self, off, v):
        """one VRAM dword through BAR1: a queued write frame when the link has them"""
        if self.qw:
            self.gpu.card.wr32(self.gpu.bar1 + off, v)
        else:
            self.gpu.fb_write(off, [v])

    def _wait_ref(self, timeout=2.0):
        g = self.gpu
        addr = nv11.USER + 0x10000 * nv11.CHID + nv11.USER_REF
        want = g.ref
        if self.poll_on_teensy and hasattr(g.card, "t"):
            import teensy
            import agp
            fr = teensy.frame(agp.CMD["mem_read"], g.bar0 + addr, 0, 0, teensy.FLAG_RESPOND)
            card = g.card
            if card.queue:
                card.t.send(card.queue)
                card.queue = []
            tries, done, (rdata, status, seq) = card.t.poll(0, 0xFFFFFFFF, want, 2_000_000, fr)
            card.seq = (seq + 1) & 0xFF
            if not done:
                raise nv11.GpuError(f"REF stuck (want {want}, last {rdata:#x}); " + "; ".join(g.check_errors()))
            return
        t0 = time.time()
        while g.rd(addr) != want:
            if time.time() - t0 > timeout:
                raise nv11.GpuError(f"REF stuck (want {want}); " + "; ".join(g.check_errors()))

    def _fast_sync(self):
        g = self.gpu
        if not hasattr(g, "fence"):    # test_emit.FakeGpu: executes on sync()
            g.sync()
            return
        g.fence()                      # REF_CNT + kick (burst of the ring words, flush read, PUT write)
        self._wait_ref()
        self.ntok += 1
        if self.check_every and self.ntok % self.check_every == 0:
            errs = g.check_errors()
            if errs:
                raise nv11.GpuError("; ".join(errs))


class FastPiecedCard(_FastSync, PiecedNv11Card):
    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self._setup_fast()

    def run_pieces(self, pieces, env):
        g = self.gpu
        segs = [self.resident.get(k) or self.build(k, p, env, lead_barrier=True) for k, p in pieces]
        n = 0
        for seg in segs:
            for i, sw in seg["patches"]:
                v = sw.resolve(env)
                if seg["words"][i] != v:
                    self._wr(seg["start"] + 4 * i, v)
                    seg["words"][i] = v
                    n += 1
        for a, b in zip(segs, segs[1:]):
            want = 0x20000000 | (b["start"] - nv11.PUSH_VRAM)
            if a["words"][a["ret"]] != want:
                self._wr(a["start"] + 4 * a["ret"], want)
                a["words"][a["ret"]] = want
                n += 1
        if g.cur + 8 > nv11.PUSH_SIZE // 4:
            g._wrap()
        g.pending.append(0x20000000 | (segs[0]["start"] - nv11.PUSH_VRAM))
        g.cur += 1
        last = segs[-1]
        back = 0x20000000 | (4 * g.cur)
        if last["words"][last["ret"]] != back:
            self._wr(last["start"] + 4 * last["ret"], back)
            last["words"][last["ret"]] = back
        self._fast_sync()
        self.dwords = n + 2


class FastResidentCard(_FastSync, ResidentNv11Card):
    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self._setup_fast()

    def run_all(self, passes, env, key=None):
        g = self.gpu
        seg = self.resident.get(key) or self.build(key, passes, env)
        for i, sw in seg["patches"]:
            v = sw.resolve(env)
            if seg["words"][i] != v:
                self._wr(seg["start"] + 4 * i, v)
                seg["words"][i] = v
        if g.cur + 8 > nv11.PUSH_SIZE // 4:
            g._wrap()
        g.pending.append(0x20000000 | (seg["start"] - nv11.PUSH_VRAM))
        g.cur += 1
        back = 0x20000000 | (4 * g.cur)
        self._wr(seg["start"] + 4 * seg["ret"], back)
        self._fast_sync()
        self.dwords = len(seg["patches"]) + 2
