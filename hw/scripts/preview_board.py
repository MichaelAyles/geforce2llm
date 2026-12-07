#!/usr/bin/env python3
"""Build the preview carrier board: Nano footprint + AGP slot placed per the pin-plan scenario.

Run with the system python3 (needs the pcbnew module). Used by render_pngs.py (3D views) and
gen_testfit_stl.py (printable test-fit plate). This is NOT the PCB: no other parts, no routing, and
the outline is the bounding box of the two footprints plus a margin.

Usage: python3 scripts/preview_board.py <scenario> <out.kicad_pcb> [--json geometry.json]

Placement: Nano centre at (OX, OY). The slot runs along x on the line midway between the two headers,
with pins 26..65 centred on the headers (their midpoint, pin 45.5, is 22 mm from datum W). Rotation 0
puts pin 1 at -x; 180 puts it at +x. The footprint is never mirrored (card handedness, see gen_agp_slot.py).

--json writes geometry in mm relative to the Nano centre, KiCad axes (+y down): outline, every pad
(position, size, shape, drill, layers), non-plated holes, the slot's Edge.Cuts bounding box, and
pin-1 positions for the markers.
"""
import json
import pathlib
import sys

import pcbnew

ROOT = pathlib.Path(__file__).resolve().parents[1]
OX, OY = 150.0, 100.0
MARGIN = 4.0


def place_core(nano, slot, plan, ox, oy):
    """Place the Nano (centre at ox, oy) and the slot per the scenario. Shared with gen_pcb.py.

    Returns (slot rotation, header-field centre x, slot line y, datum W x), all in mm on the sheet.
    """
    nano.SetOrientationDegrees(0)
    nano.SetPosition(pcbnew.VECTOR2I_MM(ox, oy))
    mm = pcbnew.ToMM
    pads = {p.GetNumber(): p.GetPosition() for p in nano.Pads()}
    hx = [mm(pads[f"{h}_{n}"].x) for h in (0, 1) for n in range(1, 41)]
    hy = [mm(pads[f"{h}_{n}"].y) for h in (0, 1) for n in range(1, 41)]
    cx, cy = (min(hx) + max(hx)) / 2, (min(hy) + max(hy)) / 2
    rot = 0 if plan["slot_pin1"] == "-x" else 180
    wx = cx + (-22.0 if rot == 0 else 22.0)
    slot.SetOrientationDegrees(rot)
    slot.SetPosition(pcbnew.VECTOR2I_MM(wx, cy))
    return rot, cx, cy, wx


def build(scen, out):
    plan = json.load(open(ROOT.parent / "fpga/scenarios" / scen / "plan.json"))
    if not plan.get("physically_possible", False):
        sys.exit(f"preview_board: scenario {scen} is not physically possible")
    lib = str(ROOT / "kicad/lib/geforce2llm.pretty")
    names = [p.stem for p in pathlib.Path(lib).glob("*.kicad_mod")]
    pick = lambda base: base if base in names else base + "_PROVISIONAL"  # noqa: E731
    b = pcbnew.BOARD()
    nano = pcbnew.FootprintLoad(lib, pick("DE0-Nano_Carrier"))
    nano.SetReference("NANO1")
    b.Add(nano)
    slot = pcbnew.FootprintLoad(lib, pick("AGP_Slot"))
    slot.SetReference("J4")
    b.Add(slot)
    rot, cx, cy, wx = place_core(nano, slot, plan, OX, OY)
    bb = nano.GetBoundingBox(False)
    bb.Merge(slot.GetBoundingBox(False))
    m = pcbnew.FromMM(MARGIN)
    r = pcbnew.PCB_SHAPE(b)
    r.SetShape(pcbnew.SHAPE_T_RECT)
    r.SetStart(pcbnew.VECTOR2I(bb.GetLeft() - m, bb.GetTop() - m))
    r.SetEnd(pcbnew.VECTOR2I(bb.GetRight() + m, bb.GetBottom() + m))
    r.SetLayer(pcbnew.Edge_Cuts)
    r.SetWidth(pcbnew.FromMM(0.1))
    b.Add(r)
    t = pcbnew.PCB_TEXT(b)
    t.SetText(f"3D PREVIEW ONLY - scenario {scen} - not the PCB")
    t.SetPosition(pcbnew.VECTOR2I(bb.GetCenter().x, bb.GetTop() - m // 2))
    t.SetLayer(pcbnew.F_SilkS)
    t.SetTextSize(pcbnew.VECTOR2I_MM(1.5, 1.5))
    b.Add(t)
    pcbnew.SaveBoard(out, b)
    print(f"scenario {scen}: slot rot {rot}, W at ({wx - OX:.2f}, {cy - OY:.2f}) mm from the Nano centre")
    return b, nano, slot, r, rot


def geometry(scen, b, nano, slot, outline, rot):
    mm = pcbnew.ToMM

    def P(v):
        return [round(mm(v.x) - OX, 4), round(mm(v.y) - OY, 4)]

    g = dict(scenario=scen, slot_rot=rot, frame="mm from Nano centre, KiCad axes (+y down), top view",
             outline=[P(outline.GetStart()), P(outline.GetEnd())], pads=[], npth=[])
    for fp in (nano, slot):
        for p in fp.Pads():
            ls = p.GetLayerSet()
            if p.GetAttribute() == pcbnew.PAD_ATTRIB_NPTH:
                g["npth"].append(dict(at=P(p.GetPosition()), d=mm(p.GetDrillSize().x)))
                continue
            layer = "TH" if p.GetAttribute() == pcbnew.PAD_ATTRIB_PTH else ("F" if ls.Contains(pcbnew.F_Cu) else "B")
            sz = p.GetSize(pcbnew.F_Cu if layer != "B" else pcbnew.B_Cu)
            w, h = mm(sz.x), mm(sz.y)
            if round(p.GetOrientation().AsDegrees()) % 180 == 90:
                w, h = h, w
            g["pads"].append(dict(fp=fp.GetReference(), num=p.GetNumber(), at=P(p.GetPosition()), w=w, h=h,
                                  shape="rect" if p.GetShape() == pcbnew.PAD_SHAPE_RECT else "round",
                                  drill=mm(p.GetDrillSize().x) if layer == "TH" else 0.0, layer=layer))
    xs, ys = [], []
    for it in slot.GraphicalItems():
        if it.GetLayer() == pcbnew.Edge_Cuts:
            bbx = it.GetBoundingBox()
            xs += [mm(bbx.GetLeft()) - OX, mm(bbx.GetRight()) - OX]
            ys += [mm(bbx.GetTop()) - OY, mm(bbx.GetBottom()) - OY]
    g["slot"] = dict(x=[min(xs), max(xs)], y=[min(ys), max(ys)])
    pad = {(q["fp"], q["num"]): q for q in g["pads"]}
    g["pin1"] = {"GPIO-0": pad[("NANO1", "0_1")]["at"], "GPIO-1": pad[("NANO1", "1_1")]["at"],
                 "slot_A1": pad[("J4", "A1")]["at"], "slot_B1": pad[("J4", "B1")]["at"]}
    return g


def main():
    if len(sys.argv) < 3:
        sys.exit(__doc__)
    scen, out = sys.argv[1], sys.argv[2]
    b, nano, slot, outline, rot = build(scen, out)
    if "--json" in sys.argv:
        path = sys.argv[sys.argv.index("--json") + 1]
        json.dump(geometry(scen, b, nano, slot, outline, rot), open(path, "w"), indent=1)
        print("wrote", path)


if __name__ == "__main__":
    main()
