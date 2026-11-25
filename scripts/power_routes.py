#!/usr/bin/env python3

SUPERSEDED on the routed board (2026-11-25): Mike rerouted +5V along the south edge and ungrouped this
script's output, so rerunning it would add a second copy. Kept for the record; do not run on
kicad/geforce2llm.kicad_pcb.
"""Hand-planned power copper, drawn by script so it can be redrawn after placement moves. Idempotent: everything
lives in PCB group "auto_power" (emptied and redrawn each run). Unlocked: autoroute.py fixes the
auto_* groups for freerouting in the export only.
System python3 (pcbnew).

  python3 scripts/power_routes.py [board]

- +12V_IN, F.Cu, along the north edge: TP1 -> west -> down to JP1. Only the card's 12 V (JP1, <= 1 A, default
  open) flows west; the bucks take their 12 V at the input end. 1.0 mm.
- +5V, B.Cu: from U1's output caps north, west along the edge (outside the 12 V run, clear of TP4),
  down the west margin past the slot's end, onto C16 at B2/B3. Card 5 V (2 A slot limit). 1.0 mm.
  Keeps both power runs out of the strip between the card edge and the Nano headers.
- In2 +3V3_CARD plane: extended east as a tongue under the U2 output to R8 (the shunt), so U2 feeds the card's
  3.3 V plane directly. In2 GND (lower priority) fills around it; In1 stays solid GND.
"""
import sys

import pcbnew

MM = pcbnew.FromMM
V = pcbnew.VECTOR2I_MM
GROUP = "auto_power"
VIA = (0.8, 0.4)

ROUTES = [
    # net, layer, width, points (mm); "V" marks a via at that point (layer change to the next segment's layer)
    ("+12V_IN", "F_Cu", 1.0, [("pad", "TP1", "1"), (196.0, 63.0), (67.5, 63.0), (67.5, 84.0), (65.0, 85.8)]),
    ("+12V_IN", "F_Cu", 0.6, [(65.0, 85.8), ("pad", "JP1", "1")]),
    ("+5V", "F_Cu", 1.0, [("pad", "C8", "1"), (165.1, 110.0)]),
    ("+5V", "B_Cu", 1.0, [(165.1, 110.0), (163.5, 108.4), (163.5, 61.4), (59.5, 61.4), (59.5, 116.1)]),
    ("+5V", "F_Cu", 1.0, [(59.5, 116.1), ("pad", "C16", "1")]),
]
VIAS = [("+5V", (165.1, 110.0)), ("+5V", (59.5, 116.1))]
# In2 +3V3_CARD outline: the left half (x < 152) plus a tongue to R8
P3V3_OUTLINE = [(51.95, 59.95), (152.0, 59.95), (152.0, 108.0), (190.5, 108.0), (190.5, 116.0), (152.0, 116.0),
                (152.0, 160.05), (51.95, 160.05)]


def main():
    path = sys.argv[1] if len(sys.argv) > 1 else "kicad/geforce2llm.kicad_pcb"
    b = pcbnew.LoadBoard(path)
    grp = None
    for g in b.Groups():
        if g.GetName() == GROUP:
            grp = g
            items = list(g.GetItems())
            for it in items:
                g.RemoveItem(it)
            for it in items:
                b.Delete(it)
    if grp is None:
        grp = pcbnew.PCB_GROUP(b)
        grp.SetName(GROUP)
        b.Add(grp)
    F = {f.GetReference(): f for f in b.GetFootprints()}

    def pt(p):
        if p[0] == "pad":
            return next(x for x in F[p[1]].Pads() if x.GetNumber() == p[2]).GetPosition()
        return V(*p)

    length = {}
    for net, layer, w, pts in ROUTES:
        ni = b.FindNet("/" + net)
        for a, c in zip(pts, pts[1:]):
            t = pcbnew.PCB_TRACK(b)
            t.SetStart(pt(a))
            t.SetEnd(pt(c))
            t.SetWidth(MM(w))
            t.SetLayer(getattr(pcbnew, layer))
            t.SetNet(ni)
            b.Add(t)
            grp.AddItem(t)
            length[net] = length.get(net, 0) + pcbnew.ToMM(t.GetLength())
    for net, p in VIAS:
        v = pcbnew.PCB_VIA(b)
        v.SetPosition(V(*p))
        v.SetWidth(MM(VIA[0]))
        v.SetDrill(MM(VIA[1]))
        v.SetNet(b.FindNet("/" + net))
        b.Add(v)
        grp.AddItem(v)

    z = next(z for z in b.Zones() if z.GetNetname() == "/+3V3_CARD" and z.GetLayer() == pcbnew.In2_Cu)
    ol = z.Outline()
    ol.RemoveAllContours()
    ol.NewOutline()
    for x, y in P3V3_OUTLINE:
        ol.Append(MM(x), MM(y))
    gnd2 = next(z for z in b.Zones() if z.GetNetname() == "/GND" and z.GetLayer() == pcbnew.In2_Cu)
    assert z.GetAssignedPriority() > gnd2.GetAssignedPriority(), "In2 +3V3_CARD must out-rank In2 GND"
    pcbnew.ZONE_FILLER(b).Fill(b.Zones())
    pcbnew.SaveBoard(path, b)
    print("power routes: " + ", ".join(f"{n} {l:.0f} mm" for n, l in length.items()) + "; In2 +3V3_CARD tongue to R8")


if __name__ == "__main__":
    main()
