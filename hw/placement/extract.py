import json, csv, sys, re
import pcbnew

PCB = sys.argv[1]
FAB = sys.argv[2]
OUT = sys.argv[3]

b = pcbnew.LoadBoard(PCB)
mm = pcbnew.ToMM

def poly_paths(ps):
    paths = []
    for i in range(ps.OutlineCount()):
        for ring in [ps.Outline(i)] + [ps.Hole(i, h) for h in range(ps.HoleCount(i))]:
            pts = [(round(mm(ring.CPoint(k).x), 2), round(mm(ring.CPoint(k).y), 2)) for k in range(ring.PointCount())]
            if pts:
                paths.append("M" + "L".join(f"{x},{y}" for x, y in pts) + "Z")
    return paths

def shape_paths(item, width_override=None):
    ps = pcbnew.SHAPE_POLY_SET()
    item.TransformShapeToPolygon(ps, item.GetLayer(), 0, pcbnew.FromMM(0.005), pcbnew.ERROR_INSIDE)
    return poly_paths(ps)

# board outline
outline = pcbnew.SHAPE_POLY_SET()
b.GetBoardPolygonOutlines(outline, True)
board_paths = poly_paths(outline)
bb = b.GetBoardEdgesBoundingBox()
bbox = [mm(bb.GetLeft()), mm(bb.GetTop()), mm(bb.GetWidth()), mm(bb.GetHeight())]

# board-level graphics (silk + exposed copper art) for context
silk, art = [], []
for d in b.GetDrawings():
    L = d.GetLayer()
    try:
        if L == pcbnew.F_SilkS:
            silk += shape_paths(d)
        elif L in (pcbnew.F_Cu, pcbnew.F_Mask):
            art += shape_paths(d)
    except Exception as e:
        pass
for z in b.Zones():
    if z.GetLayerSet().Contains(pcbnew.F_Mask) and not z.IsOnCopperLayer():
        try:
            art += poly_paths(z.Outline())
        except Exception:
            pass

# BOM info
bom = {}
def expand(refs):
    out = []
    for r in refs.split(","):
        r = r.strip()
        m = re.match(r"([A-Z]+)(\d+)-([A-Z]+)(\d+)$", r)
        if m:
            out += [f"{m.group(1)}{n}" for n in range(int(m.group(2)), int(m.group(4)) + 1)]
        elif r:
            out.append(r)
    return out
with open(f"{FAB}/bom/bom_full.csv") as f:
    for row in csv.DictReader(f):
        for r in expand(row["Refs"]):
            bom[r] = row
cpl = set()
with open(f"{FAB}/jlc/cpl_jlc.csv") as f:
    for row in csv.DictReader(f):
        cpl.add(row["Designator"])
hand_notes = {}
with open(f"{FAB}/jlc/handsolder.csv") as f:
    for row in csv.DictReader(f):
        for r in expand(row["Designators"]):
            hand_notes[r] = row.get("Note", "")

parts = []
for fp in b.GetFootprints():
    ref = fp.GetReference()
    if len(fp.Pads()) == 0:
        for g in fp.GraphicalItems():
            if isinstance(g, pcbnew.PCB_SHAPE) and g.GetLayer() in (pcbnew.F_Cu, pcbnew.F_Mask):
                try: art.extend(shape_paths(g))
                except Exception: pass
            elif isinstance(g, pcbnew.PCB_SHAPE) and g.GetLayer() == pcbnew.F_SilkS:
                try: silk.extend(shape_paths(g))
                except Exception: pass
        continue
    side = "bottom" if fp.IsFlipped() else "top"
    pads = []
    for p in fp.Pads():
        ps = pcbnew.SHAPE_POLY_SET()
        lyr = pcbnew.B_Cu if fp.IsFlipped() else pcbnew.F_Cu
        if not p.IsOnLayer(lyr):
            lyr = p.GetLayerSet().Seq()[0] if p.GetLayerSet().Seq() else lyr
        p.TransformShapeToPolygon(ps, lyr, 0, pcbnew.FromMM(0.005), pcbnew.ERROR_INSIDE)
        hole = None
        if p.GetDrillSize().x > 0:
            hole = [round(mm(p.GetPosition().x), 3), round(mm(p.GetPosition().y), 3),
                    round(mm(min(p.GetDrillSize().x, p.GetDrillSize().y)) / 2, 3)]
        pads.append({"d": "".join(poly_paths(ps)), "n": p.GetNumber(), "h": hole,
                     "pin1": p.GetNumber() in ("1", "A1")})
    fab, silkfp = [], []
    for g in fp.GraphicalItems():
        if not isinstance(g, pcbnew.PCB_SHAPE):
            continue
        L = g.GetLayer()
        try:
            if L in (pcbnew.F_Fab, pcbnew.B_Fab):
                fab += shape_paths(g)
            elif L in (pcbnew.F_SilkS, pcbnew.B_SilkS):
                silkfp += shape_paths(g)
        except Exception:
            pass
    crt = fp.GetCourtyard(pcbnew.B_CrtYd if fp.IsFlipped() else pcbnew.F_CrtYd)
    crt_paths = poly_paths(crt) if crt.OutlineCount() else []
    fbb = fp.GetBoundingBox(False)
    info = bom.get(ref, {})
    jlc = info.get("JLC", "")
    if ref in cpl:
        how = "jlc"
    elif ref in hand_notes or jlc == "hand":
        how = "hand"
    else:
        how = "none"
    parts.append({
        "ref": ref, "value": fp.GetValue(), "fp": fp.GetFPIDAsString(),
        "x": round(mm(fp.GetPosition().x), 3), "y": round(mm(fp.GetPosition().y), 3),
        "rot": fp.GetOrientationDegrees(), "side": side,
        "bbox": [round(mm(fbb.GetLeft()), 3), round(mm(fbb.GetTop()), 3), round(mm(fbb.GetWidth()), 3), round(mm(fbb.GetHeight()), 3)],
        "pads": pads, "fab": fab, "silk": silkfp, "crt": crt_paths,
        "lcsc": info.get("LCSC", ""), "mfr": info.get("Manufacturer", ""), "mpn": info.get("MPN", ""),
        "jlc": jlc, "how": how, "note": hand_notes.get(ref, ""),
        "dnp": bool(fp.IsDNP()), "board_only": bool(fp.IsBoardOnly()) or (fp.GetAttributes() & pcbnew.FP_BOARD_ONLY) != 0,
        "desc": fp.GetLibDescription() if hasattr(fp, "GetLibDescription") else "",
    })

# DE0-Nano and AGP card drawn from mech/measurements.yaml, checked against the pads (overlays.py)
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))
import overlays  # noqa: E402
outline_pts = [(mm(outline.Outline(i).CPoint(k).x), mm(outline.Outline(i).CPoint(k).y))
               for i in range(outline.OutlineCount()) for k in range(outline.Outline(i).PointCount())]
ov = overlays.build(b, outline_pts)

json.dump({"bbox": bbox, "board": board_paths, "silk": silk, "art": art, "parts": parts, **ov}, open(OUT, "w"))
print(len(parts), "footprints;", sum(p["how"] == "jlc" for p in parts), "jlc,",
      sum(p["how"] == "hand" for p in parts), "hand,", sum(p["how"] == "none" for p in parts), "no-bom")
print("no-bom:", sorted(p["ref"] for p in parts if p["how"] == "none"))
print("bbox", bbox, "silk", len(silk), "art", len(art))
for c in ov["checks"]:
    print(" ", "OK  " if c["ok"] else ("WARN" if c.get("warn") else "FAIL"), c["text"], c["refs"][:8] if c["refs"] else "")
