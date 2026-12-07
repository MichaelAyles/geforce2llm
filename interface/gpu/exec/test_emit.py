#!/usr/bin/env python3
"""Check Nv11Card's method stream without hardware: a fake nv11.Nv11 decodes every celsius method Nv11Card sends
(render target, texture offset/format/pitch/size/palette/enable, the 12 combiner words, blend, colour mask,
alpha test, BEGIN_END + TX0/TX1/POS vertices with float32 coordinates) back into draws, and runs them on a
SimCard. The generated tokens and the result dword must equal those of running the Passes on SimCard directly.
This exercises the state-change elision, the texture-format encoding, INDEX8 coordinate normalisation, vertex
order and float32 texcoord precision; the resident mode's slot patching is checked the same way.

  python3 test_emit.py [--tokens 40] [--resident]
"""
import argparse
import os
import struct
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import calib  # noqa: E402
import passes  # noqa: E402,F401  (puts interface/gpu on the path)
import nv11  # noqa: E402
from compiler import Compiler, pow2  # noqa: E402
from passes import Pass, Target, Tex, Quad, Map, Programme  # noqa: E402
from simcard import SimCard  # noqa: E402
from nv11card import Nv11Card, ResidentNv11Card  # noqa: E402

M = nv11.C3D
FMT_OF = {v[0]: k for k, v in nv11.TEX_FMT.items()}
RTFMT_OF = {v: k for k, v in nv11.RT_COLOR.items()}
EQ_OF = {0x8006: "add", 0x8007: "min", 0x8008: "max", 0x800B: "rsub"}


def u2f(v):
    return struct.unpack("<f", struct.pack("<I", v))[0]


class Raw(Programme):
    def __new__(cls, words):
        o = object.__new__(cls)
        object.__setattr__(o, "_w", tuple(words))
        return o

    def __init__(self, words):
        pass

    def words(self):
        return self._w


class FakeGpu:
    """Enough of nv11.Nv11 for Nv11Card: mthd / sync / fb_write / fb_read, plus a pushbuffer ring and JUMPs for
    the resident mode. Methods are executed on a SimCard."""

    def __init__(self, card):
        self.card = card
        self.rc = [0] * 12
        self.tex = [dict(enable=0), dict(enable=0)]
        self.rt = None
        self.blend_en, self.eq, self.mask, self.aen, self.afunc = 0, 0x8006, 0x01010101, 0, (0x207, 0)
        self.verts, self.vtx, self.prim = [], {}, None
        self.draws = 0
        # ring emulation (resident mode)
        self.pending, self.cur = [], nv11.SKIPS
        self.ring = {}
        self.ref = 0

    # -- Nv11 API used by Nv11Card
    def fb_write(self, off, words):
        self.card.write_bytes(off, struct.pack(f"<{len(words)}I", *words))

    def fb_read(self, off, n=1):
        return [int(x) for x in self.card.read_bytes(off, 4 * n).view("<u4")]

    def mthd(self, subc, m, *data):
        hdr = (len(data) << 18) | (subc << 13) | m
        self.pending += [hdr] + list(data)
        self.cur += 1 + len(data)

    def _wrap(self):
        raise RuntimeError("ring wrap not emulated")

    def sync(self):
        # execute the pending words as the DMA pusher would (ring words; JUMPs into VRAM segments)
        words = list(self.pending)
        self.pending = []
        i = 0
        stream = words
        base = None
        while i < len(stream):
            w = stream[i]
            if (w & 0xE0000003) == 0x20000000:          # JUMP
                tgt = (w & 0x1FFFFFFC) + nv11.PUSH_VRAM
                if base is None:                         # ring -> segment
                    ret_i = i + 1
                    seg = self.card.read_bytes(tgt, 4 * 300000).view("<u4")
                    stream, base, i = seg, tgt, 0
                    self._ret = (words, ret_i)
                elif tgt - nv11.PUSH_VRAM >= nv11.PUSH_SIZE:     # segment -> segment (resident pieces)
                    stream, base, i = self.card.read_bytes(tgt, 4 * 300000).view("<u4"), tgt, 0
                else:                                    # segment -> back to the ring
                    stream, i = self._ret[0], self._ret[1]
                    base = None
                continue
            n, m = (w >> 18) & 0x7FF, w & 0x1FFC
            data = [int(x) for x in stream[i + 1:i + 1 + n]]
            i += 1 + n
            for k, d in enumerate(data):
                self.method(m + 4 * k, d)

    # -- method semantics
    def method(self, m, d):
        if m in (nv11.M_NOP, nv11.M_REF_CNT):
            return
        rc0 = M["RC_IN_ALPHA"]
        if rc0 <= m < rc0 + 24:
            self.rc[(m - rc0) // 4] = d
            return
        if M["RC_OUT_ALPHA"] <= m < M["RC_OUT_ALPHA"] + 24:
            self.rc[6 + (m - M["RC_OUT_ALPHA"]) // 4] = d
            return
        if m == M["RT_FORMAT"]:
            self.rt_fmt = RTFMT_OF[d & 0xFF]
        elif m == M["RT_FORMAT"] + 4:
            self.rt_pitch = d & 0xFFFF
        elif m == M["RT_FORMAT"] + 8:
            self.rt_off = d
        elif m == M["RT_HORIZ"]:
            self.rt_w = d >> 16
        elif m == M["RT_VERT"]:
            self.rt_h = d >> 16
        elif m in (M["TEX_OFFSET"], M["TEX_OFFSET"] + 4):
            self.tex[(m - M["TEX_OFFSET"]) // 4]["offset"] = d
        elif m in (M["TEX_FORMAT"], M["TEX_FORMAT"] + 4):
            t = self.tex[(m - M["TEX_FORMAT"]) // 4]
            t["fmt"] = FMT_OF[d & 0xF80]
            t["lw"], t["lh"] = 1 << ((d >> 16) & 0xF), 1 << ((d >> 20) & 0xF)
        elif m in (M["TEX_NPOT_PITCH"], M["TEX_NPOT_PITCH"] + 4):
            self.tex[(m - M["TEX_NPOT_PITCH"]) // 4]["pitch"] = d >> 16
        elif m in (M["TEX_NPOT_SIZE"], M["TEX_NPOT_SIZE"] + 4):
            t = self.tex[(m - M["TEX_NPOT_SIZE"]) // 4]
            t["w"], t["h"] = d >> 16, d & 0xFFFF
        elif m in (M["TEX_PALETTE_OFFSET"], M["TEX_PALETTE_OFFSET"] + 4):
            self.tex[(m - M["TEX_PALETTE_OFFSET"]) // 4]["palette"] = d
        elif m in (M["TEX_ENABLE"], M["TEX_ENABLE"] + 4):
            self.tex[(m - M["TEX_ENABLE"]) // 4]["enable"] = d
        elif m == M["BLEND_FUNC_ENABLE"]:
            self.blend_en = d
        elif m == M["BLEND_EQUATION"]:
            self.eq = d
        elif m == M["COLOR_MASK"]:
            self.mask = d
        elif m == M["ALPHA_FUNC_ENABLE"]:
            self.aen = d
        elif m == M["ALPHA_FUNC_FUNC"]:
            self.afunc = (d, self.afunc[1])
        elif m == M["ALPHA_FUNC_REF"]:
            self.afunc = (self.afunc[0], d)
        elif m == M["VERTEX_BEGIN_END"]:
            if d:
                self.verts = []
            else:
                self.draw()
        elif m in (M["VERTEX_TX0_2F"], M["VERTEX_TX0_2F"] + 4, M["VERTEX_TX1_2F"], M["VERTEX_TX1_2F"] + 4):
            u = 0 if m < M["VERTEX_TX1_2F"] else 1
            k = (m - (M["VERTEX_TX0_2F"] if u == 0 else M["VERTEX_TX1_2F"])) // 4
            self.vtx[(u, k)] = u2f(d)
        elif m in (M["VERTEX_POS_3F"], M["VERTEX_POS_3F"] + 4, M["VERTEX_POS_3F"] + 8):
            k = (m - M["VERTEX_POS_3F"]) // 4
            self.vtx[("p", k)] = u2f(d)
            if k == 2:
                self.verts.append(dict(self.vtx))
        # other methods: not used by the program

    def _texdesc(self, u):
        t = self.tex[u]
        if not t.get("enable"):
            return None
        if t["fmt"] == "INDEX8":
            return Tex(t["offset"], t["lw"], t["lw"], t["lh"], "INDEX8", t["palette"])
        return Tex(t["offset"], t["pitch"], t["w"], t["h"], t["fmt"])

    def draw(self):
        texs = (self._texdesc(0), self._texdesc(1))
        quads = []
        for q in range(0, len(self.verts), 4):
            v0, v1, v2, v3 = self.verts[q:q + 4]
            x0, y0, x1, y1 = v0[("p", 0)], v0[("p", 1)], v2[("p", 0)], v2[("p", 1)]
            assert v1[("p", 0)] == x1 and v3[("p", 1)] == y1
            maps = []
            for u in (0, 1):
                if texs[u] is None:
                    maps.append(None)
                    continue
                sc = (texs[u].w, texs[u].h) if texs[u].fmt == "INDEX8" else (1, 1)
                s0, t0 = v0[(u, 0)] * sc[0], v0[(u, 1)] * sc[1]
                s1, t1 = v1[(u, 0)] * sc[0], v1[(u, 1)] * sc[1]
                s3, t3 = v3[(u, 0)] * sc[0], v3[(u, 1)] * sc[1]
                maps.append(Map(s0=s0, sx=(s1 - s0) / (x1 - x0), sy=(s3 - s0) / (y1 - y0),
                                t0=t0, tx=(t1 - t0) / (x1 - x0), ty=(t3 - t0) / (y1 - y0)))
            quads.append(Quad(int(x0), int(y0), int(x1), int(y1), maps[0], maps[1]))
        mask = sum(1 << c for c, b in enumerate((0x1, 0x100, 0x10000, 0x1000000)) if self.mask & b)
        p = Pass("decoded", Target(self.rt_off, self.rt_pitch, self.rt_w, self.rt_h, self.rt_fmt), Raw(self.rc),
                 quads, texs, EQ_OF[self.eq] if self.blend_en else "off", mask,
                 self.afunc if self.aen else None)
        self.card.run(p)
        self.draws += 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokens", type=int, default=40)
    ap.add_argument("--resident", action="store_true")
    ap.add_argument("--prompt", default="Once upon a time")
    a = ap.parse_args()
    cfg, w, tok, gm = calib.calibrated()
    comp = Compiler(gm, cfg)
    ups = comp.load_uploads()
    ref = SimCard()
    ref.upload(ups)
    via = SimCard()
    via.upload(ups)
    fake = FakeGpu(via)
    card = ResidentNv11Card(fake) if a.resident else Nv11Card(fake)
    ids = tok.encode(a.prompt)
    out_r, out_v = list(ids), list(ids)
    ok = True
    for pos in range(a.tokens):
        Tp = pow2(pos + 1)
        passes, _ = comp.compile(Tp)
        ref.run_all(passes, {"token": out_r[pos], "pos": pos})
        env = {"token": out_v[pos], "pos": pos}
        if a.resident:
            card.run_all(passes, env, key=Tp)
        else:
            card.run_all(passes, env)
        tr = ref.read32(comp.result_addr)
        tv = via.read32(comp.result_addr)
        same_ws = np.array_equal(ref.read_bytes(0xC00000, 640 * 480), via.read_bytes(0xC00000, 640 * 480))
        if tr != tv or not same_ws:
            ok = False
            print(f"pos {pos}: result {tr:08X} vs {tv:08X}, working set identical: {same_ws}")
        if pos + 1 >= len(out_r):
            out_r.append(tr & 0xFFFF)
            out_v.append(tv & 0xFFFF)
    print(f"{a.tokens} positions, {'resident' if a.resident else 'stream'} mode: decoded method stream "
          f"{'reproduces' if ok else 'DIFFERS FROM'} the direct SimCard run (whole working set compared each token)")
    print("text:", repr(tok.decode(out_v[1:])))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
