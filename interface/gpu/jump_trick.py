#!/usr/bin/env python3
"""The "jump trick": can the NV11 branch on a value it computed, with no host in the loop?

The 3D engine renders a pixel into the pushbuffer's own memory; the pixel's 32 bits are a pushbuffer command (an
old-style JUMP, 0x20000000 | offset), and the ring then JUMPs to that pixel, so the DMA pusher fetches and runs the
command the GPU just computed. Measured here, on the card (bridge or post firmware, POSTed card):

  visible     the host waits for idle between the render and the JUMP: does PFIFO see the rendered word?
  stale       the pusher has already fetched the word once; the GPU renders a new word there; JUMP again:
              new word or a stale prefetched copy?
  barrier     no host: [render word] [barrier] [JUMP word] back to back in one kick. Barriers tried: none,
              REF_CNT alone (the puller waits for the engine to go idle), NOP padding alone, REF_CNT + N NOPs.
              Each variant is run several times; a trap block tells a stale fetch from the computed one.
  chain       K resident blocks, each renders the JUMP to the next and jumps through it: branches per second.
  loop        a real data-dependent loop: a counter texel is incremented by a render pass each iteration, the
              branch word is an INDEX8 lookup of the counter into a palette that is a jump table (entry i =
              JUMP body for i < K, JUMP exit for i = K). The card runs K iterations and leaves the loop by itself.

  jump_trick.py [--only visible stale barrier chain loop] [--reps 8]
"""
import argparse
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "host"))
import nv11  # noqa: E402

S, M = nv11.SUBC_3D, nv11.C3D
PB = nv11.PUSH_VRAM                     # push ctxdma base (VRAM 0x800000)
PUSH_DMA = 0x400000                     # ctxdma made 4 MB long: 0x800000..0xBFFFFF
WORDS = PB + 0x100000                   # rendered command words live here (64-byte aligned slots)
BLOCKS = PB + 0x110000                  # resident blocks
SURF = 0x00C00000                       # counter surfaces, palette (outside the push area)
JUMP = 0x20000000


def jump(vram):
    return JUMP | (vram - PB)


def capture(gpu, fn):
    """run fn() (nv11 calls that emit methods) and return the words it emitted, leaving the ring untouched"""
    saved = gpu.pending, gpu.cur
    gpu.pending, gpu.cur = [], 0
    try:
        fn()
        return gpu.pending
    finally:
        gpu.pending, gpu.cur = saved


def hdr(mthd, n):
    return (n << 18) | (S << 13) | mthd


def comb_const(gpu, c):
    """out = const0 (RGB and alpha): const0 * 1 is exact in the combiners (round(x*255/255))"""
    gpu.set_combiners("const", const0=c)


def comb_tex0(gpu):
    A = nv11.USE_ALPHA
    gpu.mthd(S, M["RC_IN_ALPHA"], nv11.rc_inputs(nv11.rc_in(nv11.RC_TEX0, A), nv11.ONE_A), 0,
             nv11.rc_inputs(nv11.rc_in(nv11.RC_TEX0), nv11.ONE), 0, 0, 0)
    gpu.mthd(S, M["RC_OUT_ALPHA"], nv11.RC_OUT_AB_SPARE0, 0, nv11.RC_OUT_AB_SPARE0, nv11.RC_OUT_COUNT_1,
             nv11.FINAL0_SPARE0, nv11.FINAL1_SPARE0_ALPHA)


def comb_plus_one(gpu):
    """out = tex0 + 1/255 in every channel"""
    A = nv11.USE_ALPHA
    t0, k = nv11.rc_in(nv11.RC_TEX0), nv11.rc_in(nv11.RC_CONST0)
    gpu.mthd(S, M["RC_IN_ALPHA"],
             nv11.rc_inputs(nv11.rc_in(nv11.RC_TEX0, A), nv11.ONE_A, nv11.rc_in(nv11.RC_CONST0, A), nv11.ONE_A), 0,
             nv11.rc_inputs(t0, nv11.ONE, k, nv11.ONE), 0, 0x01010101, 0)
    gpu.mthd(S, M["RC_OUT_ALPHA"], nv11.RC_OUT_SUM_SPARE0, 0, nv11.RC_OUT_SUM_SPARE0, nv11.RC_OUT_COUNT_1,
             nv11.FINAL0_SPARE0, nv11.FINAL1_SPARE0_ALPHA)


def render_word(gpu, slot, value):
    """emit: a 1x1 A8R8G8B8 render of the constant `value` at VRAM `slot`"""
    gpu.set_render_target(slot, 64, 1, 1)
    gpu.disable_texture(0)
    gpu.disable_texture(1)
    comb_const(gpu, value)
    gpu.draw_quad(0, 0, 1, 1)


def barrier_words(gpu, kind, nops):
    w = []
    if kind in ("ref", "ref+nop", "ref+ni"):
        w += [hdr(nv11.M_REF_CNT, 1), gpu.ref]
    if kind == "ref+ni":                                 # one non-increasing NOP method with `nops` data words
        w += [0x40000000 | hdr(nv11.M_NOP, nops)] + [0] * nops
    if kind in ("nop", "ref+nop"):
        w += [hdr(nv11.M_NOP, 1), 0] * nops
    return w


class Probe:
    def __init__(self, gpu):
        self.gpu = gpu
        self.user = nv11.USER

    def rd_get(self):
        return self.gpu.rd(self.user + nv11.USER_DMA_GET)

    def rd_ref(self):
        return self.gpu.rd(self.user + nv11.USER_REF)

    def ring_jump(self, vram):
        """append a JUMP to vram in the ring; returns the ring byte offset just after it (where to come back)"""
        g = self.gpu
        if g.cur + 64 > nv11.PUSH_SIZE // 4:
            g._wrap()
        g.pending.append(jump(vram))
        g.cur += 1
        return 4 * g.cur

    def wait(self, timeout=2.0):
        """GET == PUT and the engine idle; -> (ok, seconds)"""
        g = self.gpu
        t0 = time.perf_counter()
        while True:
            if self.rd_get() == g.put * 4 and g.rd(nv11.PGRAPH_STATUS) == 0:
                return True, time.perf_counter() - t0
            if time.perf_counter() - t0 > timeout:
                return False, time.perf_counter() - t0

    def recover(self):
        g = self.gpu
        errs = g.check_errors()
        g.extend_push_dma(PUSH_DMA)
        g.bring_up()
        g.init_3d()
        return errs

    def set_ref(self, v):
        """REF_CNT = v through the ring (and make nv11's fence count agree)"""
        g = self.gpu
        g.mthd(S, nv11.M_REF_CNT, v)
        g.ref = v


def block(gpu, words, ret_vram):
    """resident words + a JUMP to ret_vram"""
    return list(words) + [jump(ret_vram)]


def t_visible(p):
    """host-synchronised: render the word, wait idle, check it in VRAM, then JUMP through it"""
    g = p.gpu
    slot = WORDS
    good, trap = BLOCKS, BLOCKS + 0x100
    p.set_ref(1)
    g.sync()
    g.fb_write(slot, [jump(trap)])                       # what the host put there: the trap
    ret_off = None
    # the two blocks set REF and jump back to the ring (patched below)
    render_word(g, slot, jump(good))                     # the GPU writes JUMP good over it
    g.sync()
    seen = g.fb_read(slot)[0]
    ret = p.ring_jump(slot)
    g.fb_write(good, [hdr(nv11.M_REF_CNT, 1), 0x600D, jump(PB + ret)])
    g.fb_write(trap, [hdr(nv11.M_REF_CNT, 1), 0xBAD, jump(PB + ret)])
    g.ref = 0
    g.kick()
    ok, dt = p.wait()
    ref = p.rd_ref()
    print(f"  rendered word in VRAM: {seen:08X} (want {jump(good):08X}); after JUMP through it REF = {ref:#x} "
          f"({'computed JUMP taken' if ref == 0x600D else 'TRAP: stale' if ref == 0xBAD else 'neither'})"
          + ("" if ok else "  [pusher did not come back]"), flush=True)
    if not ok:
        print("  errors: " + "; ".join(p.recover()))
    return ref == 0x600D


def t_stale(p, reps=4):
    """the pusher fetches slot (JUMP trap) once; then the GPU renders JUMP good there; JUMP to it again"""
    g = p.gpu
    slot = WORDS + 0x40
    good, trap = BLOCKS + 0x200, BLOCKS + 0x300
    res = []
    for r in range(reps):
        p.set_ref(1)
        g.sync()
        g.fb_write(slot, [jump(trap)])
        g.flush_vram()
        ret1 = p.ring_jump(slot)                         # 1st pass: runs the trap (expected)
        g.fb_write(trap, [hdr(nv11.M_REF_CNT, 1), 0xBAD, jump(PB + ret1)])
        g.kick()
        p.wait()
        first = p.rd_ref()
        render_word(g, slot, jump(good))
        g.sync()                                         # host waits: the word is in VRAM
        ret2 = p.ring_jump(slot)
        g.fb_write(good, [hdr(nv11.M_REF_CNT, 1), 0x600D, jump(PB + ret2)])
        g.fb_write(trap, [hdr(nv11.M_REF_CNT, 1), 0xBAD, jump(PB + ret2)])
        g.ref = 0
        g.kick()
        ok, _ = p.wait()
        res.append((first, p.rd_ref(), ok))
    fresh = sum(r[1] == 0x600D for r in res)
    print(f"  first pass ran the trap: {sum(r[0] == 0xBAD for r in res)}/{reps}; second pass (after the GPU "
          f"rewrote the word) ran the new word: {fresh}/{reps}" +
          ("" if fresh == reps else f"  {[hex(r[1]) for r in res]}"), flush=True)
    return fresh == reps


def t_barrier(p, reps=8, sweep=None):
    """[render word][barrier][JUMP word] in a single kick, no host in between"""
    g = p.gpu
    variants = [("none", 0), ("ref", 0), ("nop", 32), ("nop", 128), ("nop", 512),
                ("ref+nop", 8), ("ref+nop", 32), ("ref+nop", 64), ("ref+nop", 128), ("ref+nop", 256)]
    if sweep:
        variants = [("ref+nop", n) for n in sweep] + [("ref+ni", n) for n in sweep]
    out = {}
    for kind, nops in variants:
        stats = {"good": 0, "trap": 0, "other": 0, "stuck": 0}
        for r in range(reps):
            slot = WORDS + 0x100 + 0x40 * (r % 16)
            good, trap = BLOCKS + 0x400, BLOCKS + 0x500
            p.set_ref(1)
            g.sync()
            g.fb_write(slot, [jump(trap)])
            g.flush_vram()
            render_word(g, slot, jump(good))
            g.pending += barrier_words(g, kind, nops)
            g.cur += len(barrier_words(g, kind, nops))
            ret = p.ring_jump(slot)
            g.fb_write(good, [hdr(nv11.M_REF_CNT, 1), 0x600D, jump(PB + ret)])
            g.fb_write(trap, [hdr(nv11.M_REF_CNT, 1), 0xBAD, jump(PB + ret)])
            g.ref = 0
            g.kick()
            ok, _ = p.wait()
            ref = p.rd_ref()
            if not ok:
                stats["stuck"] += 1
                p.recover()
            elif ref == 0x600D:
                stats["good"] += 1
            elif ref == 0xBAD:
                stats["trap"] += 1
            else:
                stats["other"] += 1
        label = kind + (f" x{nops}" if nops else "")
        out[label] = stats
        print(f"  barrier {label:14s}: computed JUMP taken {stats['good']}/{reps}, stale (trap) {stats['trap']}, "
              f"other {stats['other']}, stuck {stats['stuck']}", flush=True)
    return out


def chain_block_words(g, slot, nxt, kind, nops):
    w = capture(g, lambda: render_word(g, slot, jump(nxt)))
    if kind:
        w += barrier_words(g, kind, nops)
    return w + [jump(slot)]


def t_chain(p, k=1000, kind="ref+ni", nops=None):
    """K resident blocks; block j renders 'JUMP block j+1' into its slot and jumps through it"""
    g = p.gpu
    nops = nops if nops is not None else p.best_nops
    base = BLOCKS + 0x10000
    blocks = []
    addr = base
    # block size is fixed for a given barrier, so lay out by building block 0 first
    size = len(chain_block_words(g, WORDS, base, kind, nops))
    stride = (4 * size + 63) & ~63
    p.set_ref(1)
    g.sync()
    end = base + stride * k
    for j in range(k):
        slot = WORDS + 0x1000 + 64 * (j % 512)
        nxt = base + stride * (j + 1) if j + 1 < k else end
        blocks += chain_block_words(g, slot, nxt, kind, nops)
        blocks += [0] * ((stride // 4) - size)
        g.fb_write(slot, [jump(end + 0x40)])            # trap: lands on the "stale" exit
    g.fb_write(base, blocks)
    ret = p.ring_jump(base)
    g.fb_write(end, [hdr(nv11.M_REF_CNT, 1), 0x600D, jump(PB + ret)] + [0] * 13 +
               [hdr(nv11.M_REF_CNT, 1), 0xBAD, jump(PB + ret)])
    g.flush_vram()
    g.ref = 0
    t0 = time.perf_counter()
    g.kick()
    ok, dt = p.wait(timeout=30)
    dt = time.perf_counter() - t0
    ref = p.rd_ref()
    # the host's share: an empty kick + wait
    p.set_ref(2)
    t1 = time.perf_counter()
    g.kick()
    p.wait()
    host = time.perf_counter() - t1
    res = "completed" if ref == 0x600D else "STALE word taken somewhere" if ref == 0xBAD else f"REF {ref:#x}"
    gpu_t = max(dt - host, 1e-9)
    print(f"  chain of {k} computed jumps ({kind} x{nops}, {size} dwords a block): {res} in {dt * 1e3:.1f} ms "
          f"(host poll overhead ~{host * 1e3:.1f} ms): {k / gpu_t:,.0f} branches/s, {gpu_t / k * 1e6:.1f} us each",
          flush=True)
    if not ok:
        print("  errors: " + "; ".join(p.recover()))
    return ref == 0x600D, k / gpu_t


def t_loop(p, k=200, nops=None):
    """data-dependent loop run by the card alone: counter += 1 (render to texture), word = jumptable[counter]"""
    g = p.gpu
    nops = nops if nops is not None else p.best_nops
    C, D = SURF, SURF + 0x1000                           # counter surfaces, 16x1 A8R8G8B8, pitch 64
    PAL = SURF + 0x2000
    slot = WORDS + 0x8000
    body = BLOCKS + 0x80000
    exit_ = BLOCKS + 0x90000
    p.set_ref(1)
    g.sync()
    g.fb_write(C, [0] * 16)
    g.fb_write(D, [0] * 16)
    pal = [jump(body) if i < k else jump(exit_) for i in range(256)]
    g.upload_palette(pal, PAL)

    def bar(n=nops):
        """REF_CNT (+ n NOP entries). Between the passes only the texture cache needs a barrier (rebind + REF,
        as in gpu/exec); the NOP padding is only needed in front of the JUMP"""
        return [hdr(nv11.M_REF_CNT, 1), 1] + ([0x40000000 | hdr(nv11.M_NOP, n)] + [0] * n if n else [])

    def body_fn():
        g.disable_texture(1)
        # D = C + 1
        g.set_render_target(D, 64, 16, 1)
        g.set_texture(0, C, 16, 1, pitch=64)
        comb_plus_one(g)
        g.draw_quad(0, 0, 16, 1, (0.0, 0.0, 16.0, 1.0))
    w = capture(g, body_fn) + bar(0)

    def copy_fn():
        g.set_render_target(C, 64, 16, 1)
        g.set_texture(0, D, 16, 1, pitch=64)             # re-sent texture state: the rebind half of the barrier
        comb_tex0(g)
        g.draw_quad(0, 0, 16, 1, (0.0, 0.0, 16.0, 1.0))
    w += capture(g, copy_fn) + bar(0)

    def branch_fn():
        g.set_render_target(slot, 64, 1, 1)
        g.set_texture(0, C, 4, 1, fmt="INDEX8", palette=PAL)    # byte 0 of the counter pixel (its B) = index
        comb_tex0(g)
        g.draw_quad(0, 0, 1, 1, (0.0, 0.0, 0.25, 1.0))
    w += capture(g, branch_fn) + bar() + [jump(slot)]
    g.fb_write(body, w)
    g.fb_write(slot, [jump(exit_ + 0x40)])               # trap if the very first fetch were stale
    ret = p.ring_jump(body)
    g.fb_write(exit_, [hdr(nv11.M_REF_CNT, 1), 0x600D, jump(PB + ret)] + [0] * 13 +
               [hdr(nv11.M_REF_CNT, 1), 0xBAD, jump(PB + ret)])
    g.flush_vram()
    g.ref = 0
    t0 = time.perf_counter()
    g.kick()
    ok, _ = p.wait(timeout=30)
    dt = time.perf_counter() - t0
    ref = p.rd_ref()
    cnt = g.fb_read(C)[0]
    print(f"  loop with K={k}: {'exited by itself' if ref == 0x600D else 'stale trap' if ref == 0xBAD else 'REF %#x' % ref}"
          f"{'' if ok else ' (did not finish: pusher stuck or looping)'}; counter = {cnt:08X} (want {k:02X} per byte); "
          f"{len(w)} dwords a loop body (3 passes, 3 barriers); {dt * 1e3:.1f} ms: "
          f"{k / dt:,.0f} iterations/s incl. host poll", flush=True)
    if not ok:
        print("  errors: " + "; ".join(p.recover()))
    return ref == 0x600D and (cnt & 0xFF) == k, k / dt


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--reps", type=int, default=8)
    ap.add_argument("--sweep", type=int, nargs="*", help="barrier test: only REF_CNT + these NOP counts")
    ap.add_argument("--nops", type=int, default=None, help="NOP padding for chain/loop (default: from barrier test)")
    a = ap.parse_args()
    import teensy
    link = teensy.TeensyLink()
    if not link.enable(True) & 2:
        sys.exit("Teensy link would not enable")
    try:
        gpu = nv11.Nv11(teensy.TeensyAgp(link), log=lambda s: None)
        gpu.extend_push_dma(PUSH_DMA)
        gpu.bring_up()
        gpu.init_3d()
        p = Probe(gpu)
        p.best_nops = a.nops if a.nops is not None else 128
        want = lambda n: not a.only or n in a.only        # noqa: E731
        if want("visible"):
            print("visible:", flush=True)
            t_visible(p)
        if want("stale"):
            print("stale:", flush=True)
            t_stale(p)
        if want("barrier"):
            print("barrier:", flush=True)
            res = t_barrier(p, a.reps, a.sweep)
            if a.nops is None:
                ok = [int(k.split("x")[1]) for k, v in res.items() if k.startswith("ref+ni") and v["good"] == a.reps]
                if ok:
                    p.best_nops = min(ok)
                    print(f"  -> smallest REF_CNT + NOP padding that always worked: {p.best_nops}", flush=True)
        if want("chain"):
            print("chain:", flush=True)
            t_chain(p, 100)
            t_chain(p, 1000)
        if want("loop"):
            print("loop:", flush=True)
            t_loop(p, 10)
            t_loop(p, 200)
        errs = gpu.check_errors()
        print("errors latched: " + ("; ".join(errs) if errs else "none"))
    finally:
        link.close()


if __name__ == "__main__":
    main()
