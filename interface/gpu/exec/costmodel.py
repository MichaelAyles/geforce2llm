#!/usr/bin/env python3
"""Where a token's time goes on the card: a cost model fitted to the card's measurements, applied pass by pass.

Measured (resident chains of 400 dependent copy passes, scratchpad/lastcall/passcost.log, 2026-12-07):
  8x8 copy pass                  2.5 us a pass, barrier included (a tiny pass: command processing)
  640x64 A8R8G8B8 copy pass      276 us = 148 Mpixel/s; one texture, no blend: 4 B read + 4 B written a pixel
  barrier (REF_CNT, rebind+REF)  about 1 us on top
  2 passes, whole run_all        1.5-2.0 ms (fixed host cost of a resident token: JUMP, kick, fence, wait, idle and
                                 error polls over the Teensy link)
Earlier (measure_more.py): 1024x1024, two textures + ADD blend, 32 bpp: 63 Mpixel/s.

Model, per pass:  t = c_cmd * dwords + bytes / BW (+ t_barrier per barrier)
  bytes  = unique texture bytes the pass reads (each texel fetched once: a perfect cache within a pass, cold at
           the start; palettes count their 1 KB) + target bytes written (4 a pixel, 1 for B8) + the same again
           read back when the ROP must read the destination (blending, or a partial colour mask on A8R8G8B8:
           assumed read-modify-write, `rmw_mask`)
  BW     = 8 B x 148 Mpixel/s = 1.18 GB/s from the copy chain. Check: the 2-texture ADD-blend draw moves 16 B a
           pixel -> 74 Mpixel/s predicted vs 63 measured (the model is ~15% optimistic for 2-texture draws)
  c_cmd  = 2.5 us / (dwords of one chain pass) -- the 8x8 pass is pure command overhead
Per token (resident, pieced): + t_host0 (1.5 ms measured) + one link round trip for the token id + one host
burst per patched dword (PiecedNv11Card writes each changed slot dword with its own fb_write) + the embedding row
upload (plan D). The per-burst cost is NOT measured; --observed solves it from an observed token time:
stories260K 12.5 ms -> 154 us, Minueza 100 ms -> 156 us with partial-mask RMW on. Without RMW the two fits
disagree (154 vs 391 us), so the defaults are 155 us and RMW on (card_bench.py --fill / --host measure both).

  python3 costmodel.py --model stories|mz|mz-planar|q12|q12-planar [--pos P] [--by name|kind] [--scheduled]
                       [--fast-host] [--observed MS] [--table] [--bw GB/s] [--t-burst us] [--no-rmw-mask]
"""
import argparse
import os
import re
import sys
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

MEAS = dict(pass_us_small=2.5, copy_px_per_s=148e6, barrier_us=1.0, host0_ms=1.5)


def chain_pass_dwords():
    """dwords one pass of the measured passcost chain emits (barrier rebind+ref included): the chain ping-pongs,
    so the render target and the texture offset change every pass"""
    import compiler as C
    from passes import Target, Tex, Quad, Map, Pass
    from nv11card import DryCard
    A, B_ = 0x200000, 0x280000

    def chain(n):
        ps = []
        for i in range(n):
            src, dst = (A, B_) if i % 2 == 0 else (B_, A)
            ps.append(Pass(f"p{i}", Target(dst, 4 * 640, 640, 64), C.prog_copy(),
                           [Quad(0, 0, 8, 8, Map(s0=0, t0=0))], (Tex(src, 4 * 640, 640, 64), None)))
        return ps
    return (DryCard("rebind+ref").count(chain(402), {})["dwords"] - DryCard("rebind+ref").count(chain(2), {})["dwords"]) / 400


class Model:
    def __init__(self, bw=None, c_cmd_us=None, barrier_us=1.0, rmw_mask=True, host0_ms=1.5, t_burst_us=155.0,
                 t_rt_us=170.0, t_frame_us=1.0):
        self.bw = bw or 8 * MEAS["copy_px_per_s"]
        self.c_cmd_us = c_cmd_us if c_cmd_us is not None else MEAS["pass_us_small"] / chain_pass_dwords()
        self.barrier_us, self.rmw_mask = barrier_us, rmw_mask
        self.host0_ms, self.t_burst_us, self.t_rt_us, self.t_frame_us = host0_ms, t_burst_us, t_rt_us, t_frame_us

    def pass_bytes(self, p, reads_n, env):
        from passes import val
        tg = p.target
        px = p.pixels(env)
        cpp = 1 if tg.fmt == "B8" else 4
        mask = val(p.mask, env)
        nch = 1 if tg.fmt == "B8" else bin(mask & 0xF).count("1")
        wr = px * cpp
        rmw = p.blend != "off" or (tg.fmt != "B8" and nch < 4 and self.rmw_mask)
        return reads_n, wr, (wr if rmw else 0)


def kind(name):
    n = name
    if re.search(r"product dot4", n):
        return "matvec products"
    if re.search(r"\.(q|k|v|wo|h1|h3|w2)(\.\d+)? (reduce|finish)|^cls\.\d+ reduce|^cls reduce|cls(\.\d+)? finish", n):
        return "matvec trees"
    if "rescale" in n and ("scores" not in n and "pv" not in n):
        return "matvec rescale"
    if "norm" in n:
        return "rmsnorm"
    if "scores" in n:
        return "attn scores"
    if "softmax" in n:
        return "attn softmax"
    if " pv" in n or n.startswith("L") and "pv " in n:
        return "attn p.V"
    if "cache write" in n:
        return "KV cache write"
    if "argmax" in n:
        return "argmax"
    if "rope" in n or "swizzle" in n:
        return "rope"
    if "swiglu" in n:
        return "swiglu"
    if "add" in n or "resid" in n:
        return "residual add"
    return "other"


def layer_of(name):
    if name.startswith("cls") or name.startswith("argmax") or name.startswith("final"):
        return "head"
    m = re.match(r"L(\d+)", name)
    return "layers" if m else "other"


def profile(passes, env, fp, model):
    """-> list of per-pass dicts (name, kind, px, dwords, bytes_rd, bytes_wr, bytes_rmw, t_us); barriers listed as
    kind 'barrier'"""
    import barrier_sched as B
    from nv11card import Emitter, count_words, UNKNOWN
    em = Emitter("none")          # one list = one resident piece: starts with every piece of state
    rows = []
    for p in passes:
        if B.is_barrier(p):
            rows.append(dict(name="barrier", kind="barrier", px=0, dwords=2, rd=0, wr=0, rmw=0,
                             rmw_mask_only=False, t_us=model.barrier_us))
            em.tex = [UNKNOWN, UNKNOWN]          # rebind: the next pass re-sends its texture state
            continue
        d = count_words(em.methods(p, env))
        r, w = fp(p)
        rd, wr, rmw = Model(bw=model.bw, c_cmd_us=model.c_cmd_us, rmw_mask=True).pass_bytes(p, len(r), env)
        rmo = p.blend == "off" and rmw > 0
        if rmo and not model.rmw_mask:
            rmw_eff = 0
        else:
            rmw_eff = rmw
        t = d * model.c_cmd_us + (rd + wr + rmw_eff) / model.bw * 1e6
        rows.append(dict(name=p.name, kind=kind(p.name), px=p.pixels(env), dwords=d, rd=rd, wr=wr, rmw=rmw,
                         rmw_mask_only=rmo, t_us=t))
    return rows


def summarize(rows, key="kind"):
    agg = defaultdict(lambda: dict(n=0, px=0, dwords=0, bytes=0, t_us=0.0))
    for r in rows:
        k = r[key] if key != "name" else re.sub(r"\d+", "#", r["name"])
        a = agg[k]
        a["n"] += 1
        a["px"] += r["px"]
        a["dwords"] += r["dwords"]
        a["bytes"] += r["rd"] + r["wr"] + r["rmw"]
        a["t_us"] += r["t_us"]
    return sorted(agg.items(), key=lambda kv: -kv[1]["t_us"])


def host_us(model, n_patch, n_upload_bursts=0, fast=False):
    """per-token host time. stock: the measured 2-pass run_all (fence, kick, GET/REF/idle polls, check_errors)
    + the token-id read + one burst per patched dword + the embedding burst. fast (fastcard.py): patches as queued
    write frames in one transfer, REF polled (on the Teensy), errors checked every 64 tokens: about 3 round trips
    (kick's flush read, the REF poll, the id read)."""
    if fast:
        return 3 * model.t_rt_us + n_patch * model.t_frame_us + n_upload_bursts * model.t_burst_us
    return model.host0_ms * 1e3 + model.t_rt_us + (n_patch + n_upload_bursts) * model.t_burst_us


def changed_patches(comp, Tp, pos, pieced):
    """slot dwords whose value differs between position pos-1 and pos (what a resident token writes), averaged
    over up to 4 positions (the K row and V column change every 4th)"""
    ps = range(max(pos - 3, Tp // 2), pos + 1)
    return sum(_changed(comp, Tp, p, pieced) for p in ps) / len(ps)


def _changed(comp, Tp, pos, pieced):
    import barrier_sched as B
    from nv11card import Emitter, SlotWord
    lists = [ps for _, ps in comp.pieces(Tp)] if pieced else [comp.compile(Tp)[0]]
    n = 0
    for ps in lists:
        em = Emitter("none")
        for p in ps:
            if B.is_barrier(p):
                continue
            for _, data in em.methods(p, {"token": 1, "pos": pos, "noise": 0}):
                for x in data:
                    if isinstance(x, SlotWord):
                        a = x.resolve({"token": 1, "pos": pos, "noise": 0})
                        b = x.resolve({"token": 2, "pos": max(pos - 1, 0), "noise": 0})
                        n += a != b
    return n


def load(model, wide=False):
    """stories | mz | mz-planar | q12 | q12-planar"""
    if model != "stories":
        import mz_calib  # noqa: F401
        from compiler_mz_planar import build
        cfg, w, tok, gm, comp = build("q12" if model.startswith("q12") else "minueza",
                                      planar=model.endswith("planar"), wide=wide)
    else:
        import calib
        from compiler import Compiler
        cfg, w, tok, gm = calib.calibrated()
        comp = Compiler(gm, cfg)
    comp.load_uploads()
    return comp


def token_cost(comp, pos, model, scheduled=False, pieced=None, by="kind", show=True):
    import barrier_sched as B
    from compiler import pow2
    Tp = pow2(pos + 1)
    pieced = hasattr(comp, "pieces") if pieced is None else pieced
    env = {"token": 1, "pos": pos, "noise": 0}
    fp = B.Footprints([env])
    if scheduled:
        sc = B.Scheduled(comp)
        lists = [ps for _, ps in sc.pieces(Tp)] if pieced else [sc.compile(Tp)[0]]
    else:
        passes, _ = comp.compile(Tp)
        lists = [ps for _, ps in comp.pieces(Tp)] if pieced else [passes]
        # today's barriers: the Emitter's own rule, per piece (+ the lead barrier of each piece)
        fpx = B.Footprints(B.bucket_envs(Tp))
        lists = [B.with_barriers_in_order(ps, fpx) for ps in lists]
    rows = []
    for ps in lists:
        rows += profile(ps, env, fp, model)
    gpu = sum(r["t_us"] for r in rows)
    npatch = changed_patches(comp, Tp, pos, pieced)
    return rows, gpu, npatch


def gpu_us(rows, model):
    """re-price profiled rows under another model (same pass lists)"""
    t = 0.0
    for r in rows:
        if r["kind"] == "barrier":
            t += model.barrier_us
            continue
        rmw = 0 if (r["rmw_mask_only"] and not model.rmw_mask) else r["rmw"]
        t += r["dwords"] * model.c_cmd_us + (r["rd"] + r["wr"] + rmw) / model.bw * 1e6
    return t


def report(name, rows, npatch, m, up, fast, by="kind", top=25, observed_ms=None):
    gpu = gpu_us(rows, m)
    host = host_us(m, npatch, up, fast)
    tot = gpu + host
    npass = sum(r["kind"] != "barrier" for r in rows)
    nb = sum(r["kind"] == "barrier" for r in rows)
    cmd = sum(r["dwords"] for r in rows) * m.c_cmd_us
    traffic = sum(r["rd"] + r["wr"] + (0 if (r["rmw_mask_only"] and not m.rmw_mask) else r["rmw"]) for r in rows)
    print(f"== {name}: c_cmd {m.c_cmd_us * 1e3:.1f} ns/dword, BW {m.bw / 1e9:.2f} GB/s, partial-mask RMW "
          f"{m.rmw_mask}, host {'fast' if fast else 'stock'}")
    print(f"passes {npass}, barriers {nb}, pixels {sum(r['px'] for r in rows) / 1e6:.2f} M, dwords "
          f"{sum(r['dwords'] for r in rows) / 1e3:.0f} k, memory traffic {traffic / 1e6:.1f} MB")
    print(f"GPU {gpu / 1e3:.1f} ms (commands {cmd / 1e3:.1f}, barriers {nb * m.barrier_us / 1e3:.1f}, memory "
          f"{(gpu - cmd - nb * m.barrier_us) / 1e3:.1f}); host {host / 1e3:.1f} ms ({npatch:.0f} patched dwords); "
          f"total {tot / 1e3:.1f} ms -> {1e6 / tot:.1f} tok/s")
    if observed_ms:
        nb_ = npatch + up
        tb = (observed_ms * 1e3 - gpu - m.host0_ms * 1e3 - m.t_rt_us) / max(nb_, 1)
        print(f"   fit: observed {observed_ms} ms -> {tb:.0f} us per host burst ({nb_:.0f} bursts)")
    if top:
        print(f"{'':34s} {'passes':>6s} {'Mpix':>7s} {'kdw':>6s} {'MB':>6s} {'ms':>7s} {'%':>5s}")
        for k, v in summarize(rows, by)[:top]:
            print(f"{k[:34]:34s} {v['n']:6d} {v['px'] / 1e6:7.3f} {v['dwords'] / 1e3:6.1f} {v['bytes'] / 1e6:6.2f} "
                  f"{v['t_us'] / 1e3:7.2f} {100 * v['t_us'] / tot:5.1f}")
        print(f"{'host':34s} {'':6s} {'':7s} {'':6s} {'':6s} {host / 1e3:7.2f} {100 * host / tot:5.1f}")
    return tot


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", choices=["stories", "mz", "mz-planar", "q12", "q12-planar"], default="mz")
    ap.add_argument("--wide", action="store_true", help="Minueza in the 1600 x 1200 layout")
    ap.add_argument("--pos", type=int, default=None)
    ap.add_argument("--by", default="kind", choices=["kind", "name"])
    ap.add_argument("--bw", type=float, default=None, help="GB/s (default: from the copy chain)")
    ap.add_argument("--t-burst", type=float, default=155.0, help="us per host burst (fitted, not measured)")
    ap.add_argument("--t-rt", type=float, default=170.0, help="us per link read round trip (unmeasured)")
    ap.add_argument("--no-rmw-mask", action="store_true")
    ap.add_argument("--scheduled", action="store_true")
    ap.add_argument("--fast-host", action="store_true")
    ap.add_argument("--observed", type=float, default=None, help="observed ms/token: fit the burst cost")
    ap.add_argument("--table", action="store_true", help="all scenarios, one line each")
    ap.add_argument("--top", type=int, default=25)
    a = ap.parse_args()
    if a.model != "stories":
        import mz_calib  # noqa: F401
    comp = load(a.model, a.wide)
    pos = a.pos if a.pos is not None else (40 if a.model != "stories" else 63)
    up = 1 if hasattr(comp, "token_uploads") else 0
    m = Model(bw=a.bw * 1e9 if a.bw else None, t_burst_us=a.t_burst, t_rt_us=a.t_rt, rmw_mask=not a.no_rmw_mask)
    rows, _, npatch = token_cost(comp, pos, m, a.scheduled)
    if not a.table:
        report(f"{a.model} pos {pos}{' scheduled' if a.scheduled else ''}", rows, npatch, m, up, a.fast_host,
               a.by, a.top, a.observed)
        return 0
    rows_s, _, _ = token_cost(comp, pos, m, True)
    for rmw in (True, False):
        for tb in (30.0, 60.0, 120.0):
            for sched, rr in (("today's barriers", rows), ("scheduled", rows_s)):
                for fast in (False, True):
                    mm = Model(bw=m.bw, t_burst_us=tb, t_rt_us=a.t_rt, rmw_mask=rmw)
                    g = gpu_us(rr, mm)
                    h = host_us(mm, npatch, up, fast)
                    print(f"{a.model:9s} pos {pos:3d} rmw {str(rmw):5s} burst {tb:5.0f} us  {sched:16s} host "
                          f"{'fast ' if fast else 'stock'}: GPU {g / 1e3:6.1f} ms + host {h / 1e3:5.1f} ms = "
                          f"{(g + h) / 1e3:6.1f} ms -> {1e6 / (g + h):6.1f} tok/s", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
