#!/usr/bin/env python3
# Makes font8x16.h: python3 mkfont.py font8x16.h preview.png (needs Pillow and Noto Sans Mono Bold)
import sys
from PIL import Image, ImageDraw, ImageFont
f = ImageFont.truetype("/usr/share/fonts/google-noto/NotoSansMono-Bold.ttf", 13)
rows = []
sheet = Image.new("L", (8 * 95, 16), 0)
for c in range(32, 127):
    im = Image.new("L", (8, 16), 0)
    ImageDraw.Draw(im).text((4, 8), chr(c), font=f, fill=255, anchor="mm")
    px = im.load()
    g = [sum(1 << (7 - x) for x in range(8) if px[x, y] >= 110) for y in range(16)]
    rows.append(g)
    for y in range(16):
        for x in range(8):
            if g[y] >> (7 - x) & 1: sheet.putpixel((8 * (c - 32) + x, y), 255)
sheet.resize((8 * 95 * 3, 48), Image.NEAREST).save(sys.argv[2])
with open(sys.argv[1], "w") as o:
    o.write("// 8x16 bitmap font, ASCII 32-126, one byte a row (bit 7 = leftmost pixel). Rendered from Noto Sans Mono Bold\n"
            "// (SIL Open Font License 1.1) at 13 px and thresholded; generated, not hand-edited.\n#pragma once\n#include <stdint.h>\n"
            "static const uint8_t font8x16[95][16] = {\n")
    for c, g in zip(range(32, 127), rows):
        o.write("    {" + ", ".join(f"0x{b:02X}" for b in g) + "},  // " + repr(chr(c)) + "\n")
    o.write("};\n")
