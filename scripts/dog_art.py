#!/usr/bin/env python3
"""Three-tone dog illustration -> PCB layer bitmaps. Venv python (PIL, numpy, scipy).

  .venv/bin/python scripts/dog_art.py       writes art/dogs/gold.png, art/dogs/silk.png, renders/dogs_preview.png

art/dogs/illustration.jpeg is drawn in the three colours a green board can show:
  gold  -> F.Cu + F.Mask opening (ENIG)
  white -> F.SilkS on top of the mask
  green -> bare soldermask
Each colour is cut out, scaled to HEIGHT_MM, and cleaned to the fab minimums: copper features and gaps
>= CU_MIN, silk features >= SILK_MIN, silk kept SILK_GAP clear of every mask opening (JLC clips silk
that lands on a pad opening, and a gap stops ragged edges).
"""
import pathlib

import numpy as np
from PIL import Image
from scipy import ndimage as ndi

ROOT = pathlib.Path(__file__).resolve().parents[1]
OUT = ROOT / "art/dogs"
SRC = OUT / "illustration.jpeg"
PX_PER_MM = 20
HEIGHT_MM = 35.0
CU_MIN = 0.2          # mm, copper feature and gap
SILK_MIN = 0.15       # mm, silk feature
SILK_GAP = 0.1        # mm, silk to mask opening
MARGIN = 12           # source px around the art


def classify(a):
    a = a.astype(int)
    r, b = a[..., 0], a[..., 2]
    gold = (r - b > 45) & (r > 95)
    white = (a.min(-1) > 185) & (a.max(-1) - a.min(-1) < 45)
    return gold, white & ~gold


def scaled(mask, size):
    """Area-average down to size, then threshold: a fair vote of the source pixels."""
    im = Image.fromarray((mask * 255).astype(np.uint8)).resize(size, Image.BOX)
    return np.asarray(im).astype(float) / 255


def clean(m, feat_px, gap_px=None, speck=3):
    st = ndi.generate_binary_structure(2, 1)
    if feat_px:
        m = ndi.binary_opening(m, structure=st, iterations=max(1, feat_px // 2))
    if gap_px:
        m = ndi.binary_closing(m, structure=st, iterations=max(1, gap_px // 2))
    lab, n = ndi.label(m)
    if n:
        sizes = ndi.sum(m, lab, range(1, n + 1))
        m = np.isin(lab, np.nonzero(sizes >= (feat_px * speck) ** 2)[0] + 1)
    return m


def main():
    src = np.asarray(Image.open(SRC).convert("RGB"))
    gold, white = classify(src)
    ys, xs = np.nonzero(gold | white)
    x0, x1 = int(np.quantile(xs, 0.0005)) - MARGIN, int(np.quantile(xs, 0.9995)) + MARGIN
    y0, y1 = int(np.quantile(ys, 0.0005)) - MARGIN, int(np.quantile(ys, 0.9995)) + MARGIN
    gold, white = gold[y0:y1, x0:x1], white[y0:y1, x0:x1]
    h = int(HEIGHT_MM * PX_PER_MM)
    size = (int(h * gold.shape[1] / gold.shape[0]), h)
    g, w = scaled(gold, size), scaled(white, size)
    cu = clean(g > 0.4, round(CU_MIN * PX_PER_MM), round(CU_MIN * PX_PER_MM))
    keepout = ndi.binary_dilation(cu, iterations=round(SILK_GAP * PX_PER_MM))
    silk = clean((w > 0.5) & ~keepout, round(SILK_MIN * PX_PER_MM))
    for name, m in (("gold", cu), ("silk", silk)):
        Image.fromarray((m * 255).astype(np.uint8)).save(OUT / f"{name}.png")
    print(f"{size[0] / PX_PER_MM:.1f} x {size[1] / PX_PER_MM:.1f} mm; gold {cu.mean() * 100:.0f}%, "
          f"silk {silk.mean() * 100:.0f}%")

    look = np.zeros(cu.shape + (3,), np.uint8)
    look[...] = (30, 80, 45)
    look[cu] = (222, 186, 90)
    look[silk] = (245, 245, 240)
    src_small = Image.fromarray(src[y0:y1, x0:x1]).resize(size, Image.LANCZOS)
    sheet = Image.new("RGB", (size[0], size[1] * 2 + 10), "white")
    sheet.paste(src_small, (0, 0))
    sheet.paste(Image.fromarray(look), (0, size[1] + 10))
    sheet.save(ROOT / "renders/dogs_preview.png")
    print("wrote renders/dogs_preview.png (source above, fab-clean board look below)")


if __name__ == "__main__":
    main()
