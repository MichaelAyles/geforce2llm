#!/usr/bin/env python3
"""Generate the starting PCB, kicad/geforce2llm.kicad_pcb: outline, fixed parts placed, everything else staged.

Run with the system python3 (pcbnew module). Reads the schematic through a kicad-cli netlist export, so every
footprint carries its schematic link (path), value and nets: Update PCB from Schematic (F8) has nothing to do,
and `kicad-cli pcb drc --schematic-parity` checks that.

Placed (spec 2, 6, 7.5):
  * NANO1 and J4 (slot) exactly as the pin plan assumes (preview_board.place_core). LOCKED.
  * Outline: 180 x 100 mm (spec 2 target), 3 mm corner radius. The slot line runs along x; the Nano end is
    at -x, the power end at +x past the end of a short AGP card. Final size comes from M9.
  * H1..H4 M3 leg holes in the corners. LOCKED. H5 (card support, M9) is staged, position unknown.
  * J1 barrel jack and J2 switch header on the +x edge, card back-face side (-y).
  * J3 debug header on the -y side next to the GPIO-1 (JA) header, clear of the card.
Everything else is staged to the right of the board, grouped by schematic block, for hand placement.
Dwgs.User carries the card's footprint and the spec 7.5 height keep-outs.

Also writes net classes (spec 7.2) and fab minimums (spec 7.6) into kicad/geforce2llm.kicad_pro.
Refuses to overwrite an existing board unless --force (it would destroy routing).

Usage: python3 scripts/gen_pcb.py [--force]
"""
import json
import math
import re
import pathlib
import subprocess
import sys
import tempfile

import pcbnew

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from sexpr import load, children, child  # noqa: E402
from preview_board import place_core  # noqa: E402
import gen_schematic  # noqa: E402

KDIR = ROOT / "kicad"
PCB = KDIR / "geforce2llm.kicad_pcb"
PRO = KDIR / "geforce2llm.kicad_pro"
SYSFP = pathlib.Path("/usr/share/kicad/footprints")
OX, OY = 110.0, 110.0          # Nano centre on the sheet; board + staging area fit an A3 page

# Outline relative to the Nano centre (x) and the slot line (y)
X_MIN, X_MAX = -58.0, 122.0    # 180 mm; slot ends at -49, card (short) ends at +60
Y_HALF = 50.0                  # 100 mm
CORNER_R = 3.0
HOLE_INSET = 4.5

# AGP card, from measurements.yaml M6 frame (datum W) and AGP 1.0 Fig 5-1 / 2.0 Fig 5-1
CARD_BRACKET_FROM_W = -89.69   # bracket face
CARD_SHORT_END_FROM_W = 84.94  # short card far end
KEEPOUT_COMPONENT_SIDE = 25.0  # spec 7.5: nothing taller than 3 mm within 25 mm, component face side (side B)
KEEPOUT_BACK_SIDE = 6.0        # spec 7.5: back face side (side A)

NET_CLASSES = [  # spec 7.2. name, track, clearance, via dia, via drill, patterns
    ("CLK", 0.25, 0.5, 0.6, 0.3, ["AGP_CLK", "AGP_CLK_CARD"]),
    ("PWR_3V3", 2.0, 0.25, 0.8, 0.4, ["+3V3_CARD", "+3V3_REG"]),
    ("PWR_12V", 1.5, 0.3, 0.8, 0.4, ["+12V_*"]),
    ("PWR_5V", 1.0, 0.25, 0.8, 0.4, ["+5V", "+5V_CARD", "NANO_VSYS*"]),
    ("BUS", 0.2, 0.2, 0.6, 0.3, ["AGP_*"]),
]
FAB_RULES = dict(min_clearance=0.15, min_track_width=0.15, min_through_hole_diameter=0.3,
                 min_via_diameter=0.5, min_hole_to_hole=0.25,
                 min_copper_edge_clearance=0.2)  # = slot_pullback; confirm the fab's figure (spec 7.1)


def mm(v):
    return pcbnew.FromMM(v)


def V(x, y):
    return pcbnew.VECTOR2I(mm(x), mm(y))


def netlist():
    with tempfile.TemporaryDirectory() as t:
        path = pathlib.Path(t) / "n.net"
        subprocess.run(["kicad-cli", "sch", "export", "netlist", "--format", "kicadsexpr", "-o", str(path),
                        str(KDIR / "geforce2llm.kicad_sch")], check=True, capture_output=True)
        tree = load(str(path))
    comps = []
    for c in children(child(tree, "components"), "comp"):
        props = {child(p, "name")[1]: (child(p, "value") or [None, ""])[1] for p in children(c, "property")}
        fields = {}
        for f in children(child(c, "fields") or ["fields"], "field"):
            name = child(f, "name")[1]
            if name not in ("Footprint", "Datasheet", "Description", "Value", "Reference"):
                fields[name] = f[2] if len(f) > 2 and isinstance(f[2], str) else ""
        comps.append(dict(ref=child(c, "ref")[1], value=child(c, "value")[1], fp=child(c, "footprint")[1],
                          tstamps=child(c, "tstamps")[1:], props=props, fields=fields))
    nets = {}
    for n in children(child(tree, "nets"), "net"):
        name = child(n, "name")[1]
        for x in children(n, "node"):
            nets[(child(x, "ref")[1], child(x, "pin")[1])] = name
    return comps, nets


def load_fp(fpid):
    lib, name = fpid.split(":", 1)
    path = KDIR / "lib" / "geforce2llm.pretty" if lib == "geforce2llm" else SYSFP / f"{lib}.pretty"
    fp = pcbnew.FootprintLoad(str(path), name)
    if fp is None:
        sys.exit(f"gen_pcb: footprint {fpid} not found in {path}")
    fp.SetFPID(pcbnew.LIB_ID(lib, name))
    return fp


def add_line(b, x1, y1, x2, y2, layer, w=0.1):
    s = pcbnew.PCB_SHAPE(b)
    s.SetShape(pcbnew.SHAPE_T_SEGMENT)
    s.SetStart(V(x1, y1))
    s.SetEnd(V(x2, y2))
    s.SetLayer(layer)
    s.SetWidth(mm(w))
    b.Add(s)


def add_arc(b, cx, cy, r, a0, layer, w=0.1):
    """90-degree arc centred (cx, cy), starting at angle a0 (degrees, KiCad screen axes)."""
    s = pcbnew.PCB_SHAPE(b)
    s.SetShape(pcbnew.SHAPE_T_ARC)
    a = math.radians(a0)
    am = math.radians(a0 + 45)
    ae = math.radians(a0 + 90)
    s.SetArcGeometry(V(cx + r * math.cos(a), cy + r * math.sin(a)), V(cx + r * math.cos(am), cy + r * math.sin(am)),
                     V(cx + r * math.cos(ae), cy + r * math.sin(ae)))
    s.SetLayer(layer)
    s.SetWidth(mm(w))
    b.Add(s)


def add_text(b, txt, x, y, layer, size=1.5, angle=0):
    t = pcbnew.PCB_TEXT(b)
    t.SetText(txt)
    t.SetPosition(V(x, y))
    t.SetLayer(layer)
    t.SetTextSize(pcbnew.VECTOR2I(mm(size), mm(size)))
    t.SetTextThickness(mm(size * 0.15))
    t.SetTextAngleDegrees(angle)
    t.SetHorizJustify(pcbnew.GR_TEXT_H_ALIGN_LEFT)
    b.Add(t)


def outline(b, x0, y0, x1, y1, r):
    E = pcbnew.Edge_Cuts
    add_line(b, x0 + r, y0, x1 - r, y0, E, 0.1)
    add_line(b, x1, y0 + r, x1, y1 - r, E, 0.1)
    add_line(b, x1 - r, y1, x0 + r, y1, E, 0.1)
    add_line(b, x0, y1 - r, x0, y0 + r, E, 0.1)
    add_arc(b, x1 - r, y0 + r, r, 270, E)
    add_arc(b, x1 - r, y1 - r, r, 0, E)
    add_arc(b, x0 + r, y1 - r, r, 90, E)
    add_arc(b, x0 + r, y0 + r, r, 180, E)


def write_project_rules():
    pro = json.loads(PRO.read_text()) if PRO.exists() else {}
    classes = [dict(name="Default", priority=2147483647, track_width=0.25, clearance=0.2, via_diameter=0.6,
                    via_drill=0.3, microvia_diameter=0.3, microvia_drill=0.1, diff_pair_width=0.2,
                    diff_pair_gap=0.25, diff_pair_via_gap=0.25, wire_width=6, bus_width=12, line_style=0,
                    pcb_color="rgba(0, 0, 0, 0.000)", schematic_color="rgba(0, 0, 0, 0.000)")]
    patterns = []
    for prio, (name, tw, cl, vd, vdr, pats) in enumerate(NET_CLASSES):
        c = dict(classes[0])
        c.update(name=name, priority=prio, track_width=tw, clearance=cl, via_diameter=vd, via_drill=vdr)
        classes.append(c)
        # schematic label nets are named with their sheet path, "/+3V3_CARD" on the root sheet
        patterns += [dict(netclass=name, pattern="/" + p) for p in pats]
    pro["net_settings"] = dict(classes=classes, meta=dict(version=4), net_colors=None,
                               netclass_assignments=None, netclass_patterns=patterns)
    ds = pro.setdefault("board", {}).setdefault("design_settings", {})
    ds.setdefault("rules", {}).update(FAB_RULES)
    pro["boards"] = [PCB.name]
    PRO.write_text(json.dumps(pro, indent=2) + "\n")


def main():
    if PCB.exists() and "--force" not in sys.argv:
        sys.exit(f"gen_pcb: {PCB.relative_to(ROOT)} exists; it may hold your placement and routing. "
                 "Pass --force to regenerate it from scratch.")
    scen = gen_schematic.SCENARIO
    plan = json.load(open(ROOT / "fpga/scenarios" / scen / "plan.json"))
    if not plan.get("physically_possible", False):
        sys.exit(f"gen_pcb: scenario {scen} is not physically possible")
    comps, pin_net = netlist()
    blocks = {}
    for p in gen_schematic.circuit():
        blocks.setdefault(p.ref, p.block)

    b = pcbnew.BOARD()
    tb = b.GetTitleBlock()
    tb.SetTitle("DE0-Nano AGP carrier")
    tb.SetRevision("A-draft")
    tb.SetCompany("geforce2llm")
    tb.SetComment(0, f"Generated start by scripts/gen_pcb.py. Pin plan {scen}.")
    tb.SetComment(1, "Nano and slot geometry PROVISIONAL (M1-M3, M5-M7). Outline size from M9.")

    nets = {}
    for name in sorted(set(pin_net.values())):
        ni = pcbnew.NETINFO_ITEM(b, name)
        b.Add(ni)
        nets[name] = ni

    fps = {}
    for c in comps:
        fp = load_fp(c["fp"])
        fp.SetReference(c["ref"])
        fp.SetValue(c["value"])
        fp.SetPath(pcbnew.KIID_PATH("/" + c["tstamps"][0]))
        if hasattr(fp, "SetSheetname"):
            fp.SetSheetname(c["props"].get("Sheetname", "Root"))
            fp.SetSheetfile(c["props"].get("Sheetfile", "geforce2llm.kicad_sch"))
        if "dnp" in c["props"]:
            fp.SetDNP(True)
        fp.SetExcludedFromBOM("exclude_from_bom" in c["props"])   # the symbol decides, not the library footprint
        for k, v in c["fields"].items():
            fp.SetField(k, v)
            fp.GetField(k).SetVisible(False)
        for pad in fp.Pads():
            n = pin_net.get((c["ref"], pad.GetNumber()))
            if n:
                pad.SetNet(nets[n])
        b.Add(fp)
        fps[c["ref"]] = fp

    # ---- fixed parts
    rot, hcx, cy, wx = place_core(fps["NANO1"], fps["J4"], plan, OX, OY)
    x0, x1 = OX + X_MIN, OX + X_MAX
    y0, y1 = cy - Y_HALF, cy + Y_HALF
    outline(b, x0, y0, x1, y1, CORNER_R)
    holes = [("H1", x0 + HOLE_INSET, y0 + HOLE_INSET), ("H2", x1 - HOLE_INSET, y0 + HOLE_INSET),
             ("H3", x1 - HOLE_INSET, y1 - HOLE_INSET), ("H4", x0 + HOLE_INSET, y1 - HOLE_INSET)]
    for ref, x, y in holes:
        fps[ref].SetPosition(V(x, y))
        fps[ref].Reference().SetPosition(V(x, y + (3.5 if y < cy else -3.5)))   # keep the label on the board
    for ref in ("NANO1", "J4", "H1", "H2", "H3", "H4"):
        fps[ref].SetLocked(True)
    # the card's back face (side A) is the -y side when pin 1 is at -x (rot 0), +y otherwise
    back = -1 if rot == 0 else 1
    # J1: opening (footprint -x) faces the +x board edge; body spans origin-0.8..origin+13.7 after 180 deg
    fps["J1"].SetOrientationDegrees(180)
    fps["J1"].SetPosition(V(x1 - 14.5, cy + back * 32))   # plug face 0.8 mm in from the edge, silk on board
    fps["J2"].SetOrientationDegrees(90)
    fps["J2"].SetPosition(V(x1 - 6.0, cy + back * 18))
    # J3: 2x05 runs along x, beside the JA (GPIO-1 when ja1) header on its outer side
    fps["J3"].SetOrientationDegrees(90)
    fps["J3"].SetPosition(V(hcx - 5.08, cy + back * 36))
    placed = {"NANO1", "J4", "H1", "H2", "H3", "H4", "J1", "J2", "J3"}

    # ---- keep-outs and card footprint on Dwgs.User
    D = pcbnew.Dwgs_User
    cx0, cx1 = wx + CARD_BRACKET_FROM_W, wx + CARD_SHORT_END_FROM_W
    add_line(b, max(cx0, x0), cy, min(cx1, x1), cy, D, 0.3)
    add_text(b, "AGP card plane (short card ends here)", min(cx1, x1) + 1, cy - 1, D, 1.2)
    comp = -back
    for dist, label in ((KEEPOUT_COMPONENT_SIDE, "component side B: nothing > 3 mm tall"),
                        (KEEPOUT_BACK_SIDE, "back side A: nothing > 3 mm tall")):
        side = comp if "B" in label else back
        yy = cy + side * dist
        add_line(b, max(cx0, x0), yy, min(cx1, x1), yy, D, 0.15)
        add_line(b, min(cx1, x1), cy, min(cx1, x1), yy, D, 0.15)
        add_text(b, f"keep-out {dist:g} mm, {label} (spec 7.5)", x0 + 6, yy - (1.5 if side < 0 else -1.5) * 1, D, 1.0)
    add_text(b, "Power section here: U1/U2 bucks, jack, fuse, card switch, bulk caps (spec 7.5)", hcx + 66, cy + comp * 40, D, 1.2)

    # ---- staging area: everything else, grouped by schematic block, right of the board
    sx, sy = x1 + 15, y0
    row_w = 130.0
    order = []
    for c in comps:
        if c["ref"] not in placed:
            order.append(c["ref"])
    byblock = {}
    for ref in order:
        byblock.setdefault(blocks.get(ref, "Other"), []).append(ref)
    for blk, refs in byblock.items():
        add_text(b, blk, sx, sy, D, 1.5)
        sy += 4
        xx, rh = sx, 0.0
        for ref in sorted(refs, key=lambda r: (r.rstrip("0123456789"), int("0" + r[len(r.rstrip("0123456789")):]))):
            fp = fps[ref]
            fp.SetPosition(V(0, 0))
            bb = fp.GetBoundingBox(False)
            w, h = pcbnew.ToMM(bb.GetWidth()), pcbnew.ToMM(bb.GetHeight())
            if xx + w > sx + row_w and xx > sx:
                xx, sy, rh = sx, sy + rh + 3, 0.0
            fp.SetPosition(V(xx - pcbnew.ToMM(bb.GetLeft()), sy - pcbnew.ToMM(bb.GetTop())))
            xx += w + 3
            rh = max(rh, h)
        sy += rh + 8

    pcbnew.SaveBoard(str(PCB), b)
    # PAGE_INFO is not in the Python API: set the sheet size in the file
    txt = PCB.read_text()
    PCB.write_text(re.sub(r'\(paper "[^"]*"\)', '(paper "A3")', txt, count=1))
    write_project_rules()
    print(f"wrote {PCB.relative_to(ROOT)}: {len(comps)} footprints, {len(nets)} nets; outline "
          f"{X_MAX - X_MIN:.0f} x {2 * Y_HALF:.0f} mm; placed {sorted(placed)}; {len(order)} staged")
    print(f"wrote {PRO.relative_to(ROOT)}: net classes {[c[0] for c in NET_CLASSES]}, fab rules {FAB_RULES}")


if __name__ == "__main__":
    main()
