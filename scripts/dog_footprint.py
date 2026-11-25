#!/usr/bin/env python3
"""Turn the dog layer bitmaps (dog_art.py) into one KiCad footprint and place it.
gold.png -> F.Cu + F.Mask (ENIG), silk.png -> F.SilkS.

  .venv/bin/python scripts/dog_footprint.py contours      # bitmaps -> art/dogs/contours.json (contourpy)
  python3 scripts/dog_footprint.py footprint [board]      # contours -> footprint, placed on the board (pcbnew)

Footprint geforce2llm:Dogs, board-only (not in the schematic / BOM / position file). Polygons with holes
are fractured (keyholed) because footprint polygons cannot carry holes.
"""
import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
ART = ROOT / "art/dogs"
PX_PER_MM = 20                                    # must match dog_art.py
LAYERS = {"gold": ("F_Cu", "F_Mask"), "silk": ("F_SilkS",)}
PLACE_AT = (186.0, 138.0)                         # footprint centre, bottom-right corner Mike cleared


def contours():
    import contourpy
    import numpy as np
    from PIL import Image
    out = {}
    for name in LAYERS:
        m = np.asarray(Image.open(ART / f"{name}.png").convert("L")) > 127
        h, w = m.shape
        z = np.pad(m.astype(float), 1)
        gen = contourpy.contour_generator(z=z, fill_type=contourpy.FillType.OuterOffset)
        polys, offsets = gen.filled(0.5, 1.5)
        out[name] = [[[[round((x - 1 - w / 2) / PX_PER_MM, 3), round((y - 1 - h / 2) / PX_PER_MM, 3)]
                       for x, y in pts[offs[i]:offs[i + 1]]] for i in range(len(offs) - 1)]
                     for pts, offs in zip(polys, offsets)]                  # [outer, hole, hole, ...]
        print(f"{name}: {len(out[name])} polygons, {sum(len(r) for p in out[name] for r in p)} points, "
              f"{w / PX_PER_MM:.1f} x {h / PX_PER_MM:.1f} mm")
    json.dump(out, open(ART / "contours.json", "w"))


def footprint(board_path):
    import pcbnew
    data = json.load(open(ART / "contours.json"))
    def chain(ring):
        c = pcbnew.SHAPE_LINE_CHAIN()
        for x, y in ring:
            c.Append(pcbnew.FromMM(x), pcbnew.FromMM(y))
        c.SetClosed(True)
        return c

    sets = {}
    for name, polys in data.items():
        sps = pcbnew.SHAPE_POLY_SET()
        for poly in polys:
            oi = sps.AddOutline(chain(poly[0]))
            for hole in poly[1:]:
                sps.AddHole(chain(hole), oi)
        sps.Fracture()
        sets[name] = sps
    b = pcbnew.LoadBoard(board_path)
    fp = pcbnew.FOOTPRINT(b)
    fp.SetFPID(pcbnew.LIB_ID("geforce2llm", "Dogs"))
    fp.SetReference("LOGO1")
    fp.SetValue("Dogs")
    fp.Reference().SetVisible(False)
    fp.Value().SetVisible(False)
    fp.Reference().SetLayer(pcbnew.F_Fab)
    fp.Value().SetLayer(pcbnew.F_Fab)
    fp.SetAttributes(pcbnew.FP_BOARD_ONLY | pcbnew.FP_EXCLUDE_FROM_BOM | pcbnew.FP_EXCLUDE_FROM_POS_FILES)
    n = 0
    for name, layer in [(n, l) for n, ls in LAYERS.items() for l in [getattr(pcbnew, x) for x in ls]]:
        sps = sets[name]
        for i in range(sps.OutlineCount()):
            s = pcbnew.PCB_SHAPE(fp, pcbnew.SHAPE_T_POLY)
            one = pcbnew.SHAPE_POLY_SET()
            one.AddOutline(sps.Outline(i))
            s.SetPolyShape(one)
            s.SetFilled(True)
            s.SetWidth(0)
            s.SetLayer(layer)
            fp.Add(s)
            n += 1
    bb = sets["gold"].BBox()
    bb.Merge(sets["silk"].BBox())
    w, h = pcbnew.ToMM(bb.GetWidth()), pcbnew.ToMM(bb.GetHeight())
    crt = pcbnew.PCB_SHAPE(fp, pcbnew.SHAPE_T_RECT)
    crt.SetStart(pcbnew.VECTOR2I(bb.GetLeft() - pcbnew.FromMM(0.5), bb.GetTop() - pcbnew.FromMM(0.5)))
    crt.SetEnd(pcbnew.VECTOR2I(bb.GetRight() + pcbnew.FromMM(0.5), bb.GetBottom() + pcbnew.FromMM(0.5)))
    crt.SetLayer(pcbnew.F_CrtYd)
    crt.SetWidth(pcbnew.FromMM(0.05))
    fp.Add(crt)
    lib = ROOT / "kicad/lib/geforce2llm.pretty"
    pcbnew.FootprintSave(str(lib), fp)
    for old in [f for f in b.GetFootprints() if f.GetReference() == "LOGO1"]:
        b.Remove(old)
    placed = pcbnew.FootprintLoad(str(lib), "Dogs")
    placed.SetReference("LOGO1")
    placed.SetPosition(pcbnew.VECTOR2I_MM(*PLACE_AT))
    b.Add(placed)
    pcbnew.SaveBoard(board_path, b)
    print(f"footprint Dogs: {w:.1f} x {h:.1f} mm, {n} shapes (gold: F.Cu + F.Mask, white: F.SilkS); placed at {PLACE_AT}")


if __name__ == "__main__":
    if sys.argv[1:2] == ["contours"]:
        contours()
    elif sys.argv[1:2] == ["footprint"]:
        footprint(sys.argv[2] if len(sys.argv) > 2 else str(ROOT / "kicad/geforce2llm.kicad_pcb"))
    else:
        sys.exit(__doc__)
