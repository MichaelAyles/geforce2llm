#!/usr/bin/env python3
"""Minueza-32M-Chat weight pack: the exact bytes every static texture in VRAM holds.

  LLM_MODEL_DIR=... python3 export_pack.py --out DIR [--w4 emb] [--ctx 256] [--cal-len 80]

Writes
  DIR/vram_static.bin   the static part of VRAM (weights, rescale bytes, tables, palettes)
                        as one image starting at STATIC_BASE (gaps zero)
  DIR/manifest.json     every region: VRAM offset, size, format, layout (pitch, rects), and
                        every pass constant the command stream needs (gain, reduction
                        schedule, rescale gain, re-bias, units)
and prints the VRAM map.  The model is calibrated exactly as chat_eval.py does, so the pack
is the one the simulator's numbers are for.  `--check` re-reads every matrix back out of the
image and compares it with the simulator's arrays.

Layout rules (see LLM_ON_NV11.md section 5)
- one pitch, PITCH = 640 bytes (160 RGBA texels), for every linear surface, so the
  scanout (640x480, 8 bpp, pitch 640) shows each tensor as a rectangle of its real shape
- a matrix of n inputs is a rectangle of n bytes x rows (4 E8 weights per A8R8G8B8 texel).
  Rows longer than PITCH are cut into ceil(n / PITCH) column segments (w2: 2 x 546);
  narrow rows are put side by side, floor(PITCH / n) row blocks per line (q, k, v, o, w1,
  w3, lm_head: 2 x 312 bytes); a texture is at most 2048 lines (RECT limit), so tall
  matrices are cut into tiles of whole row blocks
- 4-bit codebook matrices (INDEX8) and the 4-bit embedding are swizzled power-of-two
  textures (INDEX8 is swizzled-only), with a 1 KB palette each
- every texture offset is 256-byte aligned, palettes 64-byte aligned
"""
import argparse
import json
import os
import sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "sim"))
sys.path.insert(0, HERE)
import gpusim as G                                     # noqa: E402
import codebook as CB                                  # noqa: E402
from model import load_net, FloatModel                 # noqa: E402
from compare import site_stats                         # noqa: E402
from gpu_model import GPUModel, const_for              # noqa: E402
from chat_eval import CAL_QUESTIONS, ASK, answer_stream, chat   # noqa: E402

MB = 1 << 20
VRAM = 32 * MB
PITCH = 640
TEX_MAX = 2048
RAMIN_RESERVED = 1 * MB            # top of VRAM: PRAMIN (nv11.py keeps 1 MB clear)
PUSH_SIZE = 256 * 1024             # DMA pushbuffer ring (nv11.py PUSH_SIZE)
NOTIFY_SIZE = 4096


def swizzle_index(w, h):
    """byte offset of texel (x, y) in an NV swizzled texture of w x h (powers of two):
    x and y bits interleaved from bit 0 (x first) while both have bits left, then the rest
    of the longer one (nouveau nv04 swizzle; unmeasured on this card)"""
    xs, ys = np.meshgrid(np.arange(w), np.arange(h))
    off = np.zeros_like(xs)
    bx, by = int(np.log2(w)), int(np.log2(h))
    o = 0
    for i in range(max(bx, by)):
        if i < bx:
            off |= ((xs >> i) & 1) << o; o += 1
        if i < by:
            off |= ((ys >> i) & 1) << o; o += 1
    return off                       # [h, w]


def swizzle(img):
    h, w = img.shape
    out = np.zeros(h * w, np.uint8)
    out[swizzle_index(w, h).ravel()] = img.ravel()
    return out


def scanout_palette():
    """VGA DAC palette (256 x R, G, B, 6 bits each) for watching raw S8 bytes: byte 128 (zero)
    is black, u > 128 runs dark red -> orange -> yellow -> white, u < 128 dark blue -> cyan ->
    white; brightness ~ sqrt(|u - 128| / 128) so small values are still visible.  E8 weights
    (no zero: 127 / 128 = -1 / +1) read the same way; U8 tensors (p, exp, x^2) show warm for
    the upper half only."""
    u = np.arange(256)
    m = np.sqrt(np.abs(u - 128) / 128.0)                        # 0 .. 1
    warm = np.stack([np.clip(1.6 * m, 0, 1), np.clip(1.6 * m - 0.45, 0, 1), np.clip(2.2 * m - 1.2, 0, 1)], 1)
    cool = warm[:, ::-1]
    rgb = np.where((u >= 128)[:, None], warm, cool)
    return np.round(rgb * 63).astype(np.uint8)


class Allocator:
    def __init__(self, base):
        self.p, self.regions = base, []

    def take(self, name, size, align=256, **info):
        self.p = (self.p + align - 1) // align * align
        r = dict(name=name, offset=self.p, size=int(size), **info)
        self.regions.append(r)
        self.p += int(size)
        return r


def matrix_layout(rows, nbytes):
    """-> (segments [(col0, col1)], row blocks per line, lines per block)"""
    nseg = -(-nbytes // PITCH)
    seg = -(-nbytes // nseg // 4) * 4                    # whole texels
    segs = [(s * seg, min(nbytes, (s + 1) * seg)) for s in range(nseg)]
    rpl = max(1, PITCH // seg)
    return segs, rpl, seg


def place_matrix(alloc, img, name, fmt, data):
    """img [rows, nbytes] -> regions (tiles), image bytes written into data (dict off->bytes)"""
    rows, nb = img.shape
    segs, rpl, seg = matrix_layout(rows, nb)
    tiles = []
    rows_per_tile = TEX_MAX * rpl
    for s, (c0, c1) in enumerate(segs):
        for t0 in range(0, rows, rows_per_tile):
            part = img[t0:t0 + rows_per_tile, c0:c1]
            n = part.shape[0]
            H = -(-n // rpl)
            surf = np.zeros((H, PITCH), np.uint8)
            blocks = []
            for b in range(rpl):
                blk = part[b * H:(b + 1) * H]
                if len(blk) == 0:
                    break
                surf[:len(blk), b * seg:b * seg + (c1 - c0)] = blk
                blocks.append(dict(rows=[t0 + b * H, t0 + b * H + len(blk)], x_bytes=b * seg))
            r = alloc.take(f"{name}[seg{s},rows{t0}]", H * PITCH, fmt=fmt, pitch=PITCH, lines=H,
                           cols=[c0, c1], blocks=blocks)
            data[r["offset"]] = surf.ravel()
            tiles.append(r)
    return tiles


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--w4", default="emb")
    ap.add_argument("--ctx", type=int, default=256)
    ap.add_argument("--cal-len", type=int, default=80)
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--alpha", type=float, default=0.5)
    ap.add_argument("--clip", type=float, default=1e-3)
    a = ap.parse_args()
    w4 = tuple(x for x in a.w4.split(",") if x)
    os.makedirs(a.out, exist_ok=True)

    cfg, w, tok = load_net("minueza", seq_len=a.ctx)
    fm = FloatModel(cfg, w)
    rng = np.random.default_rng(1)
    cal = [answer_stream(fm, tok, q, a.cal_len, 0, rng) for q in CAL_QUESTIONS]
    cal += [answer_stream(fm, tok, q, a.cal_len, 0.8, rng) for q in CAL_QUESTIONS[:4]]
    gm = GPUModel(cfg, w, site_stats(fm, cal, cfg), G.HW(), dict(w4=w4, alpha=a.alpha, clip=a.clip))
    gm.calibrate(cal)
    chat(gm, tok, ASK[0], 12, True)          # one run fills every palette and pass constant

    # ---------------------------------------------------------------- VRAM map
    L, d, kvd, T = cfg.n_layers, cfg.dim, cfg.kv_dim, a.ctx
    alloc = Allocator(0)
    win = []
    # live window (scanout start = 0, 640 x 480 at 8 bpp, pitch 640): the working set, each
    # surface a rectangle of its real shape (A8R8G8B8 = 4 one-byte pixels per texel)
    lines = lambda nbytes: -(-nbytes // PITCH)
    win.append(alloc.take("window.activations", 48 * PITCH, align=PITCH, x=0, lines=48,
                          note="one vector per line: x, xs, h, q, q_sw, k, k_sw, v, att_out, wo, h1, h3, "
                               "swiglu, w2 ... (312 B; the 1092-B FFN vectors take 2 lines)"))
    prod_h = -(-cfg.hidden_dim // 4)                         # h1/h3 product image: 273 x 78 texels
    prod_w = -(-d // 4) * 4                                   # 312 bytes
    win.append(alloc.take("window.scratch_A|B", prod_h * PITCH, align=PITCH, lines=prod_h,
                          note=f"ping-pong pair side by side: A at x 0, B at x 320; each {prod_w} B x {prod_h} lines "
                               "= the largest layer product image (h1/h3: 1092 rows = 273 RGBA pixel rows x 78 "
                               "texels); w2's 78 x 273-texel image is stored as two 137-texel halves stacked; "
                               "lm_head runs in tiles of 1092 rows into the same surfaces"))
    att_lines = lines(cfg.n_heads * T) * 4
    win.append(alloc.take("window.attention", att_lines * PITCH, align=PITCH, lines=att_lines,
                          note=f"scores, d, e, p: {cfg.n_heads} heads x {T} bytes each, 2 heads per line"))
    lg_lines = lines(cfg.vocab_size)
    win.append(alloc.take("window.logits", lg_lines * PITCH, align=PITCH, lines=lg_lines,
                          note=f"{cfg.vocab_size} logit bytes = 160 x {lg_lines} RGBA texels, + the argmax tree in the spare lines"))
    used = alloc.p // PITCH
    win.append(alloc.take("window.spare", (480 - used) * PITCH, align=PITCH, lines=480 - used,
                          note="argmax / norm / softmax small surfaces"))
    win_end = alloc.p
    assert win_end == 480 * PITCH
    kv_lines_per_band, strips = T, 2 * L
    per_line = PITCH // kvd                                    # 6 strips of 104 B
    bands = -(-strips // per_line)
    kv = alloc.take("kv_cache", bands * T * PITCH + L * cfg.n_kv_heads * T, align=PITCH,
                    fmt="S8", pitch=PITCH, lines=bands * T,
                    note=f"K and V of each layer = a strip of {kvd} B x {T} positions (row = position); "
                         f"{per_line} strips side by side per band, {bands} bands of {T} lines "
                         f"(K0 V0 K1 V1 ...); then the per-key correction bytes. Pan the scanout to line 480 to watch it fill")
    data = {}
    weights = {}
    for l in range(L):
        for m in ("q", "k", "v", "wo", "h1", "h3", "w2"):
            name = f"L{l}.{m}"
            if name in gm.cb:
                lev = gm.cb[name]
                idx = CB.assign((2.0 * gm.Wu[name] - 255), lev)
                packed = CB.pack_nibbles(idx)
                hh, ww = 1 << int(np.ceil(np.log2(packed.shape[0]))), 1 << int(np.ceil(np.log2(packed.shape[1])))
                img = np.zeros((hh, ww), np.uint8); img[:packed.shape[0], :packed.shape[1]] = packed
                r = alloc.take(name, hh * ww, fmt="INDEX8 swizzled (nibble pairs)", w=ww, h=hh)
                data[r["offset"]] = swizzle(img)
                p = alloc.take(name + ".palette", 1024, align=64, fmt="A8R8G8B8 palette")
                data[p["offset"]] = CB.palette_rgba(lev)[:, [2, 1, 0, 3]].ravel()     # B,G,R,A in memory
                weights[name] = [r, p]
            else:
                weights[name] = place_matrix(alloc, gm.Wu[name], name, "E8 A8R8G8B8_RECT", data)
    if "cls" in gm.cb:
        raise SystemExit("4-bit lm_head export: not wired up (use --w4 emb)")
    weights["cls"] = place_matrix(alloc, gm.Wu["cls"], "lm_head", "E8 A8R8G8B8_RECT", data)
    # embedding
    if gm.emb_u is None:
        lev = gm.emb_lev
        idx = CB.assign(2.0 * gm.emb_cb - 255, lev)
        packed = CB.pack_nibbles(idx)                     # [32002, 156]
        rb = packed.shape[1]
        per_line = TEX_MAX // rb
        per_tex = per_line * TEX_MAX
        emb_regions = []
        for t0 in range(0, len(packed), per_tex):
            part = packed[t0:t0 + per_tex]
            hl = -(-len(part) // per_line)
            hh = 1 << int(np.ceil(np.log2(hl)))
            img = np.zeros((hh, TEX_MAX), np.uint8)
            for i, row in enumerate(part):
                img[i // per_line, (i % per_line) * rb:(i % per_line + 1) * rb] = row
            r = alloc.take(f"embedding[{t0}:]", hh * TEX_MAX, fmt="INDEX8 swizzled (nibble pairs)",
                           w=TEX_MAX, h=hh, rows_per_line=per_line, row_bytes=rb)
            data[r["offset"]] = swizzle(img)
            emb_regions.append(r)
        c = ((np.asarray(lev) + 255) // 2).astype(np.uint8)
        c = np.concatenate([c, np.full(16 - len(c), c[-1], np.uint8)])
        i = np.arange(256)
        for u, (ch_hi, ch_lo) in enumerate(((0, 1), (2, 3))):          # unit 0 -> R,G; unit 1 -> B,A
            ent = np.full((256, 4), 128, np.uint8)
            ent[:, ch_hi], ent[:, ch_lo] = c[i >> 4], c[i & 15]
            p = alloc.take(f"embedding.palette{u}", 1024, align=64, fmt="A8R8G8B8 palette")
            data[p["offset"]] = ent[:, [2, 1, 0, 3]].ravel()
        ue = gm.unit("emb")
        cb, Gn = gm.emb_rowbyte, gm.emb_gain
        r = alloc.take("embedding.rowscale", len(cb), fmt="U8 (constant colour per token, also in the Teensy's table)")
        data[r["offset"]] = cb
        emb_info = dict(rowscale_gain=float(Gn), unit=float(ue))
    else:
        weights["emb"] = place_matrix(alloc, gm.emb_u, "embedding", "S8", data)
        emb_info = dict(unit=float(gm.unit("emb")))
    # per-matrix rescale bytes (4 rows per RGBA texel, read transposed by texcoords)
    consts = {}
    for name, cst in gm.consts.items():
        cb = np.asarray(cst["rescale"], np.uint8)
        cb = np.broadcast_to(cb, (gm.Wu[name].shape[0],)) if cb.size == 1 else cb
        r = alloc.take(name + ".rescale", len(cb), fmt="U8")
        data[r["offset"]] = cb
        consts[name] = dict(k=cst["k"], gain=cst["gain"], reduce=cst["ops"],
                            rescale_gain=cst["rescale_gain"], rebias=cst["rebias"],
                            rescale_offset=r["offset"],
                            out_unit=np.asarray(gm.unit({"cls": "logits"}.get(name, name)
                                                        if not name.endswith((".q", ".k")) else
                                                        name + "_both")).tolist())
    # tables
    cs = alloc.take("rope.cos", T * d, fmt="E8", pitch=d); data[cs["offset"]] = gm.cos_u[:T].ravel()
    sn = alloc.take("rope.sin", T * d, fmt="E8", pitch=d); data[sn["offset"]] = gm.sin_u[:T].ravel()
    pal = {}
    for key, v in gm.luts.items():
        if isinstance(key, str) and key.endswith(".msmin"):
            continue
        lut = v[0] if isinstance(v, tuple) else v
        lut = np.asarray(lut, np.uint8)
        if lut.size != 256:
            continue
        nm = "palette." + ("_".join(str(x) for x in key) if isinstance(key, tuple) else key)
        r = alloc.take(nm, 1024, align=64, fmt="A8R8G8B8 palette (value in all four bytes)")
        data[r["offset"]] = np.repeat(lut, 4)
        pal[nm] = dict(offset=r["offset"], gain=float(v[1]) if isinstance(v, tuple) else None)
    static_end = alloc.p
    push = alloc.take("pushbuffer", PUSH_SIZE, align=4096)
    alloc.take("notifier", NOTIFY_SIZE, align=4096)
    free = VRAM - RAMIN_RESERVED - alloc.p
    alloc.regions.append(dict(name="RAMIN (reserved)", offset=VRAM - RAMIN_RESERVED, size=RAMIN_RESERVED))

    # ---------------------------------------------------------------- write
    base = win_end
    img = np.zeros(static_end - base, np.uint8)
    for off, b in data.items():
        img[off - base:off - base + len(b)] = b
    img.tofile(os.path.join(a.out, "vram_static.bin"))
    scanout_palette().tofile(os.path.join(a.out, "scanout_palette_dac.bin"))
    man = dict(model="Felladrin/Minueza-32M-Chat", config=repr(cfg), w4=list(w4), ctx=T, pitch=PITCH,
               static_base=base, static_end=static_end, free_bytes=free, embedding=emb_info,
               regions=alloc.regions, matvec=consts, palettes=pal,
               units={k: (np.asarray(v).tolist() if np.ndim(v) else float(v)) for k, v in gm.U.items()},
               half_range=sorted(gm.half_range))
    json.dump(man, open(os.path.join(a.out, "manifest.json"), "w"), indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))

    # ---------------------------------------------------------------- summary
    groups = {}
    for r in alloc.regions:
        g = r["name"].split("[")[0].split(".")[0]
        g = "layers" if g.startswith("L") and g[1:].isdigit() else g
        if r["name"].endswith(".rescale"):
            g = "rescale bytes"
        if r["name"].startswith("palette") or r["name"].endswith((".palette", "palette0", "palette1")):
            g = "palettes"
        lo, hi = groups.get(g, (r["offset"], 0))[0], r["offset"] + r["size"]
        o0, s0 = groups.get(g, (r["offset"], 0))
        groups[g] = (min(o0, r["offset"]), s0 + r["size"])
    print(f"VRAM map (pitch {PITCH}), w4={w4 or '-'}, ctx {T}:")
    for g, (o, sz) in sorted(groups.items(), key=lambda t: t[1][0]):
        print(f"  0x{o:07X}  {sz / MB:7.3f} MB  {g}")
    print(f"  free: {free / MB:.3f} MB   window: 0x0 .. 0x{win_end:X} ({win_end // PITCH} lines)")

    if a.check:
        ok = True
        for name, regs in weights.items():
            if name in gm.cb or name == "emb":
                continue
            M = gm.Wu[name]
            got = np.zeros_like(M)
            for r in regs:
                surf = img[r["offset"] - base:r["offset"] - base + r["size"]].reshape(r["lines"], PITCH)
                c0, c1 = r["cols"]
                for b in r["blocks"]:
                    r0, r1 = b["rows"]
                    got[r0:r1, c0:c1] = surf[:r1 - r0, b["x_bytes"]:b["x_bytes"] + c1 - c0]
            ok &= bool((got == M).all())
        print("check: every 8-bit matrix reads back bit-exactly" if ok else "check: MISMATCH")


if __name__ == "__main__":
    main()
