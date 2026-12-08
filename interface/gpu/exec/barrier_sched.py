"""Barriers from a dependency analysis, and a list schedule that needs as few of them as the buffers allow.

The card's texture cache goes stale when a pass reads bytes that an earlier pass wrote since the last barrier
(measured: bisect pos 0, pass 6). The one correct barrier is rebind+ref (re-send the texture state, then REF_CNT,
which drains the pipe). This module makes barriers explicit:

  footprint(p, envs)     the exact VRAM bytes a pass reads (texels and palettes, from its texcoord maps exactly as
                         SimCard samples them) and writes (target rect, colour mask, B8), unioned over every env a
                         token of that Tp can have (Slots: K/V row, mask row, cos/sin row ...)
  count_exact(passes)    barriers needed in the original order (before a pass that reads a byte written since the
                         last barrier)
  schedule(passes)       ASAP epochs: epoch(i) = max(epoch(writer of a byte i reads) + 1,       RAW: a barrier
                                                     epoch(writer of a byte i writes),          WAW: order only
                                                     epoch(any reader of a byte i writes))      WAR: order only
                         then the passes sorted by (epoch, original index) with one Barrier between epochs. The
                         number of epochs is the longest RAW chain, so no order of these passes with these buffers
                         needs fewer barriers. Within an epoch WAR/WAW pairs keep their original order (the 3D
                         pipe is in order: a pass's texture fetches precede a later pass's ROP writes; MAX/MIN
                         blend chains and overlapping painter quads already rely on in-order ROP writes).
  Barrier                the marker placed in pass lists; SimCard(cache_check=True) clears its dirty set there,
                         ExplicitEmitter emits rebind+REF_CNT for it.

granule G: treat every access as touching whole G-byte aligned blocks (G = 1: exact bytes). The cache line size is
unknown; G = 32 or 64 is the conservative choice if byte-exact tracking ever disagrees with the card.

Safety is proven offline by SimCard(cache_check=True): it marks every byte written (passes and host uploads) dirty
until the next Barrier and raises StaleRead if any texel or palette fetch touches a dirty byte (at the same
granule). The scheduler's analysis and the checker are independent: the checker uses the addresses SimCard
actually fetches.
"""
import numpy as np

from passes import Map, val
import nv11card


class Barrier:
    """marker between passes: rebind + REF_CNT on the card, 'clear the dirty set' in SimCard"""
    is_barrier = True
    name = "barrier"
    quads = ()

    def __repr__(self):
        return "Barrier()"

    def pixels(self, env=None):
        return 0


BARRIER = Barrier()


def is_barrier(p):
    return getattr(p, "is_barrier", False)


# ---------------------------------------------------------------------------------------------------------------
# footprints

def _texels(mp, x0, y0, x1, y1, tex):
    """(i, j) integer texel arrays (flattened, possibly a product) exactly as SimCard.fetch computes them"""
    xs = np.arange(x0, x1) - x0 + 0.5
    ys = np.arange(y0, y1) - y0 + 0.5
    w, h = tex.w, tex.h

    def flo(v, n):
        if tex.fmt == "INDEX8":
            v = (v / n) * n
        return np.clip(np.floor(v).astype(np.int64), 0, n - 1)
    if mp.sy == 0 and mp.tx == 0:
        i = flo(mp.s0 + mp.sx * xs, w)
        j = flo(mp.t0 + mp.ty * ys, h)
        return np.unique(i), np.unique(j), True
    if mp.sx == 0 and mp.ty == 0:
        i = flo(mp.s0 + mp.sy * ys, w)
        j = flo(mp.t0 + mp.tx * xs, h)
        return np.unique(i), np.unique(j), True
    X, Y = np.meshgrid(xs, ys)
    i = flo(mp.s0 + mp.sx * X + mp.sy * Y, w).ravel()
    j = flo(mp.t0 + mp.tx * X + mp.ty * Y, h).ravel()
    return i, j, False


def tex_bytes(tex, mp, quad, env):
    """byte addresses one texture unit reads for one quad (texels + whole palette for INDEX8)"""
    off = val(tex.offset, env)
    x0, y0, x1, y1 = (int(val(v, env)) for v in (quad.x0, quad.y0, quad.x1, quad.y1))
    i, j, prod = _texels(mp or Map(), x0, y0, x1, y1, tex)
    out = []
    if tex.fmt == "INDEX8":
        if tex.h > 1:
            out.append(np.arange(off, off + tex.w * tex.h))     # swizzled: the whole texture (conservative)
        else:
            out.append(off + (i if not prod else i))
        out.append(np.arange(tex.palette, tex.palette + 1024))
        return np.concatenate(out)
    cpp = 1 if tex.fmt == "I8_RECT" else 4
    if prod:
        base = (off + j[:, None] * tex.pitch + cpp * i[None, :]).ravel()
    else:
        base = off + j * tex.pitch + cpp * i
    return (base[:, None] + np.arange(cpp)[None, :]).ravel()


def target_bytes(p, env):
    tg = p.target
    off = val(tg.offset, env)
    mask = val(p.mask, env)
    out = []
    for q in p.quads:
        x0, y0, x1, y1 = (int(val(v, env)) for v in (q.x0, q.y0, q.x1, q.y1))
        xs, ys = np.arange(x0, x1), np.arange(y0, y1)
        if tg.fmt == "B8":
            if mask & 1:
                out.append((off + ys[:, None] * tg.pitch + xs[None, :]).ravel())
        else:
            ch = np.array([c for c in range(4) if mask >> c & 1])
            if len(ch):
                a = off + ys[:, None] * tg.pitch + 4 * xs[None, :]
                out.append((a.ravel()[:, None] + ch[None, :]).ravel())
    return np.concatenate(out) if out else np.zeros(0, np.int64)


def footprint(p, envs):
    """-> (reads, writes): unique byte address arrays, unioned over envs (only passes with Slots need >1 env)"""
    if not p.slots():
        envs = envs[:1]
    rd, wr = [], []
    for env in envs:
        for unit, t in enumerate(p.tex):
            if t is None:
                continue
            for q in p.quads:
                rd.append(tex_bytes(t, (q.m0, q.m1)[unit], q, env))
        wr.append(target_bytes(p, env))
    r = np.unique(np.concatenate(rd)) if rd else np.zeros(0, np.int64)
    w = np.unique(np.concatenate(wr)) if wr else np.zeros(0, np.int64)
    return r, w


def bucket_envs(Tp, token_range=(0, 1)):
    """every env of a token whose position has pow2(pos + 1) == Tp (and two tokens: the token only moves reads of
    constant tables)"""
    lo = Tp // 2 if Tp > 1 else 0
    return [{"token": t, "pos": pos, "noise": 0} for pos in range(lo, Tp) for t in token_range]


class Footprints:
    """footprints of a pass list, cached per pass object"""

    def __init__(self, envs):
        self.envs = envs
        self.cache = {}

    def __call__(self, p):
        k = id(p)
        if k not in self.cache:
            self.cache[k] = (p, footprint(p, self.envs))
        return self.cache[k][1]


def _limit(passes, fp):
    hi = 0
    for p in passes:
        if not is_barrier(p):
            w = fp(p)[1]
            if len(w):
                hi = max(hi, int(w.max()) + 1)
    return hi


def _g(a, granule, hi):
    a = a[a < hi]
    return np.unique(a // granule) if granule > 1 else a


# ---------------------------------------------------------------------------------------------------------------
# counting and scheduling

def count_exact(passes, fp, granule=1, lead=True):
    """barriers the original order needs: before a pass that reads a (granule of a) byte written since the last
    barrier. lead: count the barrier every token/piece starts with."""
    hi = _limit(passes, fp)
    dirty = np.zeros(hi // granule + 1, bool)
    touched = []
    n = 1 if lead else 0
    for p in passes:
        if is_barrier(p):
            continue
        r, w = fp(p)
        r, w = _g(r, granule, hi), _g(w, granule, hi)
        if len(r) and dirty[r].any():
            n += 1
            for t in touched:
                dirty[t] = False
            touched = []
        dirty[w] = True
        touched.append(w)
    return n


def epochs(passes, fp, granule=1, war_barrier=False):
    """ASAP epoch of every pass (see the module doc). war_barrier: also put a barrier between a read and a later
    overwrite of the same bytes (more conservative than needed)."""
    hi = _limit(passes, fp)
    n = hi // granule + 1
    w_ep = np.full(n, -1, np.int64)
    r_ep = np.full(n, -1, np.int64)
    out = []
    for p in passes:
        r, w = fp(p)
        r, w = _g(r, granule, hi), _g(w, granule, hi)
        e = 0
        if len(r):
            e = max(e, int(w_ep[r].max()) + 1)
        if len(w):
            e = max(e, int(w_ep[w].max()), int(r_ep[w].max()) + (1 if war_barrier else 0))
        if len(r):
            r_ep[r] = np.maximum(r_ep[r], e)
        if len(w):
            w_ep[w] = e
            r_ep[w] = -1
        out.append(e)
    return out


def schedule(passes, fp, granule=1, war_barrier=False, lead=True):
    """-> the passes reordered by (epoch, original index) with a Barrier between epochs (and one in front when
    lead: every token / resident piece starts with one)"""
    ps = [p for p in passes if not is_barrier(p)]
    ep = epochs(ps, fp, granule, war_barrier)
    order = sorted(range(len(ps)), key=lambda i: (ep[i], i))
    out = [BARRIER] if lead else []
    last = None
    for i in order:
        if last is not None and ep[i] != last:
            out.append(BARRIER)
        out.append(ps[i])
        last = ep[i]
    return out


def with_barriers_in_order(passes, fp, granule=1, lead=True):
    """the original order with a Barrier exactly where count_exact puts one"""
    hi = _limit(passes, fp)
    dirty = np.zeros(hi // granule + 1, bool)
    touched = []
    out = [BARRIER] if lead else []
    for p in passes:
        r, w = fp(p)
        r, w = _g(r, granule, hi), _g(w, granule, hi)
        if len(r) and dirty[r].any():
            out.append(BARRIER)
            for t in touched:
                dirty[t] = False
            touched = []
        dirty[w] = True
        touched.append(w)
        out.append(p)
    return out


def n_barriers(lst):
    return sum(1 for p in lst if is_barrier(p))


def emitter_count(passes, env, mode="rebind+ref"):
    """what today's Emitter inserts (rect spans [first byte, last byte] as intervals, RAW only)"""
    d = nv11card.DryCard(mode)
    d.count(passes, env)
    return d.em.stats["barriers"]


def barrier_counts(comp, Tp, granule=1):
    """-> dict for one Tp: passes; 'every gap' (a barrier between every two passes); 'today' (the Emitter's
    rule as run on the card, + each resident piece's lead barrier); 'exact' (byte-exact RAW, original order);
    'scheduled' (ASAP epochs, the minimum for these buffers); 'scheduled+war'"""
    lists = [ps for _, ps in comp.pieces(Tp)] if hasattr(comp, "pieces") else [comp.compile(Tp)[0]]
    env = {"token": 1, "pos": Tp - 1, "noise": 0}
    f = Footprints(bucket_envs(Tp))
    r = dict(passes=sum(len(ps) for ps in lists), every=sum(len(ps) for ps in lists) - 1 + len(lists))
    r["today"] = sum(emitter_count(ps, env) + 1 for ps in lists)
    r["exact"] = sum(count_exact(ps, f, granule) for ps in lists)
    r["scheduled"] = sum(n_barriers(schedule(ps, f, granule)) for ps in lists)
    r["scheduled+war"] = sum(n_barriers(schedule(ps, f, granule, war_barrier=True)) for ps in lists)
    return r


# ---------------------------------------------------------------------------------------------------------------
# compiler wrapper

class Scheduled:
    """Wraps a compiler: compile(Tp) / pieces(Tp) return the scheduled lists (Barrier markers included); everything
    else (load_uploads, reset_uploads, token_uploads, result_addr, cfg, ...) is the wrapped compiler's."""

    def __init__(self, comp, granule=1, war_barrier=False, reorder=True):
        self.comp, self.granule, self.war_barrier, self.reorder = comp, granule, war_barrier, reorder
        self.memo = {}
        self.fps = {}

    def __getattr__(self, k):
        return getattr(self.comp, k)

    def fp(self, Tp):
        if Tp not in self.fps:
            self.fps[Tp] = Footprints(bucket_envs(Tp))
        return self.fps[Tp]

    def _sched(self, passes, Tp):
        f = self.fp(Tp)
        if self.reorder:
            return schedule(passes, f, self.granule, self.war_barrier)
        return with_barriers_in_order(passes, f, self.granule)

    def compile(self, Tp):
        if ("all", Tp) not in self.memo:
            passes, sites = self.comp.compile(Tp)
            if hasattr(self.comp, "pieces"):
                lst = [p for _, ps in self.pieces(Tp) for p in ps]
            else:
                lst = self._sched(passes, Tp)
            self.memo[("all", Tp)] = (lst, None)
        return self.memo[("all", Tp)]

    def pieces(self, Tp):
        """each resident piece scheduled on its own (a piece is a separate segment; common pieces stay identical
        for every Tp because their passes are)"""
        if ("pieces", Tp) not in self.memo:
            out = []
            for k, ps in self.comp.pieces(Tp):
                if isinstance(k, tuple) and k[0] == "C":
                    # a common piece is built once and replayed at every position: schedule it against the
                    # footprints of every position, not just this Tp's
                    if ("common", k) not in self.memo:
                        if "all" not in self.fps:
                            S = self.comp.cfg.seq_len
                            self.fps["all"] = Footprints([{"token": t, "pos": p, "noise": 0}
                                                          for p in range(S) for t in (0, 1)])
                        f = self.fps["all"]
                        self.memo[("common", k)] = schedule(ps, f, self.granule, self.war_barrier) \
                            if self.reorder else with_barriers_in_order(ps, f, self.granule)
                    out.append((k, self.memo[("common", k)]))
                else:
                    out.append((k, self._sched(ps, Tp)))
            self.memo[("pieces", Tp)] = out
        return self.memo[("pieces", Tp)]


class ExplicitEmitter(nv11card.Emitter):
    """Emitter for scheduled lists: a Barrier marker emits rebind + REF_CNT, nothing is inserted automatically"""

    def __init__(self):
        super().__init__("none")

    def methods(self, p, env=None, resident=False):
        if is_barrier(p):
            self.stats["barriers"] += 1
            self.tex = [nv11card.UNKNOWN, nv11card.UNKNOWN]
            return [(nv11card.nv11.M_REF_CNT, [self.ref_value()])]
        return super().methods(p, env, resident)


def explicit(card):
    """switch an Nv11Card / ResidentNv11Card / PiecedNv11Card / DryCard to explicit barriers"""
    old = card.em
    card.em = ExplicitEmitter()
    card.em.ref_value = old.ref_value
    return card
