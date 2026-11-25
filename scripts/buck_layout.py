#!/usr/bin/env python3
"""Hand layout for the two TPS565208 bucks, stamped identically on U1 and U2 (U2 = U1 + DX). Idempotent:
everything drawn lives in PCB group "auto_buck" (emptied and redrawn each run). System python3 (pcbnew).

  python3 scripts/buck_layout.py [board]

Per buck (coordinates for U1; IC at (175, 97.8) rot 90: pins 1 GND, 2 SW, 3 VIN on the y=98.94 row,
6 BST, 5 EN, 4 FB on the y=96.66 row):
- SW: F.Cu pour from pin 2 down onto L pad 1, kept small (spec 4.3), plus the bootstrap cap's SW pad.
- VIN: F.Cu pour along pin 3 and the three input caps' VIN pads (100 nF first, nearest the pins).
- VOUT: F.Cu pour across L pad 2 and the three output caps (U2's also takes R8's input pad).
- GND: F.Cu pours on the input caps' and output caps' GND pads, stitched to In1 with vias; a via at pin 1
  and at the feedback bottom resistor. The input loop closes through In1, 0.2 mm below.
- Bootstrap cap moved beside pin 6, rotated so its SW pad faces the SW pour (BST loop ~3 mm).
- 0.25 mm tracks: pin 6 -> Cboot, pin 5 -> R EN, pin 4 -> R top / R bottom.
Before drawing, every track/via on the buck's own nets (Ux_SW, Ux_BST, Ux_EN, Ux_FB) is deleted, and so is
any +12V_IN / VOUT / GND track or via lying wholly inside the buck's box.
"""
import sys

import pcbnew

MM, mm = pcbnew.FromMM, pcbnew.ToMM
V = pcbnew.VECTOR2I_MM
GROUP = "auto_buck"
DX = 24.5
BOX = (163.5, 92.0, 183.4, 109.2)          # U1 cluster incl. output caps; U2 = +DX
BUCKS = [  # IC, boot cap, vout net, VOUT pour replacing the template one (U2's reaches R8 pad 1)
    ("U1", "C5", "+5V", None),
    ("U2", "C12", "+3V3_REG", [(188.5, 106.9), (203.9, 106.9), (203.9, 108.7), (196.0, 108.7), (196.0, 110.2),
                               (193.9, 110.2), (193.9, 108.7), (188.5, 108.7)]),
]
CBOOT_AT, CBOOT_ROT = (172.0, 97.4), -90.0
# pours, U1 coordinates: (net key, priority, polygon)
POURS = [
    ("SW", 5, [(171.55, 99.9), (176.75, 99.9), (176.75, 102.65), (171.55, 102.65)]),
    ("VIN", 4, [(175.65, 98.25), (182.85, 98.25), (182.85, 99.7), (175.65, 99.7)]),
    ("VOUT", 4, [(164.0, 106.9), (179.4, 106.9), (179.4, 108.7), (164.0, 108.7)]),
    ("GND", 3, [(176.95, 95.5), (182.85, 95.5), (182.85, 97.4), (176.95, 97.4)]),
    ("GND", 3, [(164.0, 102.9), (171.25, 102.9), (171.25, 105.2), (164.0, 105.2)]),
]
GND_VIAS = [(173.25, 99.0), (177.85, 95.85), (179.95, 95.85), (182.05, 95.85),
            (165.1, 103.3), (167.6, 103.3), (170.1, 103.3), (179.1, 93.22)]
VIA = (0.6, 0.3)
W_SIG = 0.25
# tracks, U1 coordinates: (net key, width, points); ("pad", ref key, pad) resolves to a pad centre
TRACKS = [
    ("BST", W_SIG, [("pad", "U", "6"), (173.3, 96.66), ("pad", "CB", "1")]),
    ("SW", 0.6, [("pad", "CB", "2"), (172.0, 100.3)]),
    ("SW", 0.6, [("pad", "U", "2"), (175.0, 100.3)]),
    ("VIN", 0.6, [("pad", "U", "3"), (175.95, 98.75), (177.85, 98.75)]),
    ("GND", 0.5, [("pad", "U", "1"), (173.25, 99.0)]),
    ("EN", W_SIG, [("pad", "U", "5"), (175.0, 95.6), ("pad", "REN", "2")]),
    ("FB", W_SIG, [("pad", "U", "4"), (175.95, 95.75), (176.45, 95.25), ("pad", "RT", "2")]),
    ("FB", W_SIG, [("pad", "RT", "2"), ("pad", "RB", "1")]),
    ("GND", W_SIG, [("pad", "RB", "2"), (179.1, 93.22)]),
]


def main():
    path = sys.argv[1] if len(sys.argv) > 1 else "kicad/geforce2llm.kicad_pcb"
    b = pcbnew.LoadBoard(path)
    grp = next((g for g in b.Groups() if g.GetName() == GROUP), None)
    if grp:
        items = list(grp.GetItems())
        for it in items:
            grp.RemoveItem(it)
        for it in items:
            b.Delete(it)
    else:
        grp = pcbnew.PCB_GROUP(b)
        grp.SetName(GROUP)
        b.Add(grp)
    F = {f.GetReference(): f for f in b.GetFootprints()}

    def resistor(u, net, other):
        for f in F.values():
            if f.GetReference().startswith("R"):
                nets = {p.GetNetname().lstrip("/") for p in f.Pads()}
                if net in nets and (other is None or other in nets):
                    return f
        raise LookupError(f"{u}: no resistor {net}/{other}")

    removed = 0
    for k, (u, cb, vout, extra) in enumerate(BUCKS):
        dx = DX * k
        own = {f"/{u}_{s}" for s in ("SW", "BST", "EN", "FB")}
        x0, y0, x1, y1 = BOX[0] + dx, BOX[1], BOX[2] + dx, BOX[3]
        shared = {"/+12V_IN", "/" + vout, "/GND"}

        def inside(t):
            bb = t.GetBoundingBox()
            return x0 <= mm(bb.GetLeft()) and mm(bb.GetRight()) <= x1 and y0 <= mm(bb.GetTop()) and mm(bb.GetBottom()) <= y1
        for t in [t for t in b.GetTracks()]:
            if t.GetNetname() in own or (t.GetNetname() in shared and inside(t)):
                g = t.GetParentGroup()
                if g:
                    g.RemoveItem(t)
                b.Delete(t)
                removed += 1

        F[cb].SetOrientationDegrees(CBOOT_ROT)
        F[cb].SetPosition(V(CBOOT_AT[0] + dx, CBOOT_AT[1]))
        refs = {"U": F[u], "CB": F[cb], "REN": resistor(u, f"{u}_EN", None),
                "RT": resistor(u, f"{u}_FB", vout), "RB": resistor(u, f"{u}_FB", "GND")}
        nets = {"SW": f"/{u}_SW", "BST": f"/{u}_BST", "EN": f"/{u}_EN", "FB": f"/{u}_FB",
                "VIN": "/+12V_IN", "VOUT": "/" + vout, "GND": "/GND"}

        def pt(p):
            if p[0] == "pad":
                return next(x for x in refs[p[1]].Pads() if x.GetNumber() == p[2]).GetPosition()
            return V(p[0] + dx, p[1])

        for key, w, pts in TRACKS:
            for a, c in zip(pts, pts[1:]):
                t = pcbnew.PCB_TRACK(b)
                t.SetStart(pt(a))
                t.SetEnd(pt(c))
                t.SetWidth(MM(w))
                t.SetLayer(pcbnew.F_Cu)
                t.SetNet(b.FindNet(nets[key]))
                b.Add(t)
                grp.AddItem(t)
        for x, y in GND_VIAS:
            v = pcbnew.PCB_VIA(b)
            v.SetPosition(V(x + dx, y))
            v.SetWidth(MM(VIA[0]))
            v.SetDrill(MM(VIA[1]))
            v.SetNet(b.FindNet("/GND"))
            b.Add(v)
            grp.AddItem(v)
        pours = [(key, pr, [(x + dx, y) for x, y in poly]) for key, pr, poly in POURS]
        if extra:
            pours = [x for x in pours if x[0] != "VOUT"] + [("VOUT", 4, extra)]
        for key, pr, poly in pours:
            z = pcbnew.ZONE(b)
            z.SetLayer(pcbnew.F_Cu)
            z.SetNetCode(b.FindNet(nets[key]).GetNetCode())
            z.SetAssignedPriority(pr)
            z.SetPadConnection(pcbnew.ZONE_CONNECTION_FULL)
            z.SetMinThickness(MM(0.2))
            z.SetLocalClearance(MM(0.25))
            z.SetZoneName(f"{u} {key}")
            ol = z.Outline()
            ol.NewOutline()
            for x, y in poly:
                ol.Append(MM(x), MM(y))
            b.Add(z)
            grp.AddItem(z)
    pcbnew.ZONE_FILLER(b).Fill(b.Zones())
    pcbnew.SaveBoard(path, b)
    print(f"buck layout: U1 and U2 drawn, {removed} old tracks/vias removed")


if __name__ == "__main__":
    main()
