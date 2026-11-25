#!/usr/bin/env python3

SUPERSEDED on the routed board (2026-11-25): Mike rerouted +5V along the south edge and ungrouped this
script's output, so rerunning it would add a second copy. Kept for the record; do not run on
kicad/geforce2llm.kicad_pcb.
"""Drop a via (plus a short stub) next to every SMD pad on a plane net, so the pad reaches its plane.
Freerouting does not reliably make plane connections itself. System python3 (pcbnew). Idempotent: vias and
stubs this script made carry the PCB group "auto_plane_vias" and are replaced on every run.

  python3 scripts/plane_vias.py [board]

Plane nets: GND (In1 everywhere, In2 right of the split) and +3V3_CARD (In2 left of the split plus the
tongue to R8): a pad qualifies when an inner-layer zone of its net covers it. For each pad the candidate spots are
tried in order (away from the part centre first, at increasing distance); the first spot that clears
every other-net pad, track, via, zone keepout and the board edge by CLEAR wins. Pads with no free spot
are reported for hand routing.
"""
import math
import sys

import pcbnew

MM, mm = pcbnew.FromMM, pcbnew.ToMM
GROUP = "auto_plane_vias"
VIA_D, VIA_DRILL = 0.6, 0.3
STUB_W = 0.4
CLEAR = 0.3                           # >= the widest net-class clearance (PWR 0.25-0.3)
VIA_GAP = 0.35                        # via edge to same-net via edge (hole-to-hole)
PLANE_NETS = ("/GND", "/+3V3_CARD")      # a pad gets a via when it sits inside an inner-layer zone of its net


def main():
    path = sys.argv[1] if len(sys.argv) > 1 else "kicad/geforce2llm.kicad_pcb"
    b = pcbnew.LoadBoard(path)
    for g in list(b.Groups()):
        if g.GetName() == GROUP:
            items = list(g.GetItems())
            for it in items:
                g.RemoveItem(it)
            b.Remove(g)
            for it in items:
                b.Delete(it)
    grp = pcbnew.PCB_GROUP(b)
    grp.SetName(GROUP)
    b.Add(grp)

    inner = [z for z in b.Zones() if z.GetNetname() in PLANE_NETS and z.GetLayer() in (pcbnew.In1_Cu, pcbnew.In2_Cu)]

    def on_plane(net, pos):
        return any(z.GetNetname() == net and z.Outline().Contains(pos) for z in inner)

    edge = b.GetBoardEdgesBoundingBox()
    ex0, ey0, ex1, ey1 = (mm(v) for v in (edge.GetLeft(), edge.GetTop(), edge.GetRight(), edge.GetBottom()))
    obstacles = []                    # (x0, y0, x1, y1, net, outer layers) in mm, axis-aligned
    ALL = frozenset((pcbnew.F_Cu, pcbnew.B_Cu))

    def box(bb, net, item=None):
        on = ALL if item is None else frozenset(l for l in ALL if item.IsOnLayer(l))
        obstacles.append((mm(bb.GetLeft()), mm(bb.GetTop()), mm(bb.GetRight()), mm(bb.GetBottom()), net, on))

    for f in b.GetFootprints():
        for p in f.Pads():
            box(p.GetBoundingBox(), p.GetNetname(), p)
        for s in f.GraphicalItems():                         # art copper (dogs) is netless copper
            if s.IsOnLayer(pcbnew.F_Cu) or s.IsOnLayer(pcbnew.B_Cu):
                box(s.GetBoundingBox(), "", s)
            elif s.IsOnLayer(pcbnew.Edge_Cuts):                # the slot cut-out in J4
                bb = s.GetBoundingBox()
                bb.Inflate(pcbnew.FromMM(0.2))
                box(bb, "")
    for t in b.GetTracks():
        if t.GetParentGroup() is None or t.GetParentGroup().GetName() != GROUP:
            box(t.GetBoundingBox(), t.GetNetname(), None if t.Type() == pcbnew.PCB_VIA_T else t)

    def free(x, y, r, net, stub, layer):
        for x0, y0, x1, y1, n, on in obstacles:
            if n == net and n:
                if on is ALL and math.hypot(max(x0 - x, 0, x - x1), max(y0 - y, 0, y - y1)) < r + VIA_GAP:
                    return False                             # same-net via / PTH too close: hole-to-hole
                continue
            gx = max(x0 - x, 0, x - x1)
            gy = max(y0 - y, 0, y - y1)
            if math.hypot(gx, gy) < r + CLEAR:
                return False
            if stub and n != net and layer in on:                            # stub from pad to via: sample along it
                (sx, sy), (tx, ty) = stub
                for k in range(1, 8):
                    px, py = sx + (tx - sx) * k / 8, sy + (ty - sy) * k / 8
                    if math.hypot(max(x0 - px, 0, px - x1), max(y0 - py, 0, py - y1)) < STUB_W / 2 + CLEAR:
                        return False
        return ex0 + 0.5 < x < ex1 - 0.5 and ey0 + 0.5 < y < ey1 - 0.5

    made, failed = 0, []
    for f in b.GetFootprints():
        cx, cy = mm(f.GetPosition().x), mm(f.GetPosition().y)
        if f.GetReference().startswith("J4"):
            cy = 110.0                                       # AGP slot: away from the slot centreline
        for p in f.Pads():
            net = p.GetNetname()
            if net not in PLANE_NETS or p.GetAttribute() != pcbnew.PAD_ATTRIB_SMD:
                continue
            if not on_plane(net, p.GetPosition()):
                continue
            px, py = mm(p.GetPosition().x), mm(p.GetPosition().y)
            layer = pcbnew.F_Cu if p.IsOnLayer(pcbnew.F_Cu) else pcbnew.B_Cu
            sx, sy = mm(p.GetBoundingBox().GetWidth()) / 2, mm(p.GetBoundingBox().GetHeight()) / 2
            ax, ay = px - cx, py - cy
            if f.GetReference().startswith("J4"):
                ax = 0
            n = math.hypot(ax, ay) or 1
            ax, ay = ax / n, ay / n
            dirs = [(ax, ay)] if (ax or ay) else []
            if not f.GetReference().startswith("J4"):         # slot pins only go outward
                dirs += [(0, -1), (0, 1), (-1, 0), (1, 0), (0.7, 0.7), (-0.7, 0.7), (0.7, -0.7), (-0.7, -0.7)]
            spot = None
            for extra in (0.15, 0.4, 0.7, 1.0, 1.4):
                for dx, dy in dirs:
                    reach = abs(dx) * sx + abs(dy) * sy + VIA_D / 2 + extra
                    vx, vy = px + dx * reach, py + dy * reach
                    if free(vx, vy, VIA_D / 2, net, ((px + dx * min(sx, abs(dx) * sx + 1e-3),
                                                      py + dy * min(sy, abs(dy) * sy + 1e-3)), (vx, vy)), layer):
                        spot = (vx, vy)
                        break
                if spot:
                    break
            if not spot:
                failed.append(f"{f.GetReference()}.{p.GetNumber()} {net}")
                continue
            vx, vy = spot
            v = pcbnew.PCB_VIA(b)
            v.SetPosition(pcbnew.VECTOR2I_MM(vx, vy))
            v.SetWidth(MM(VIA_D))
            v.SetDrill(MM(VIA_DRILL))
            v.SetNet(p.GetNet())
            b.Add(v)
            grp.AddItem(v)
            t = pcbnew.PCB_TRACK(b)
            t.SetStart(p.GetPosition())
            t.SetEnd(pcbnew.VECTOR2I_MM(vx, vy))
            t.SetWidth(MM(STUB_W))
            t.SetLayer(layer)
            t.SetNet(p.GetNet())
            b.Add(t)
            grp.AddItem(t)
            obstacles.append((vx - VIA_D / 2, vy - VIA_D / 2, vx + VIA_D / 2, vy + VIA_D / 2, net, ALL))
            ends = [(px, py), (vx, vy)]
            obstacles.append((min(e[0] for e in ends) - STUB_W / 2, min(e[1] for e in ends) - STUB_W / 2,
                              max(e[0] for e in ends) + STUB_W / 2, max(e[1] for e in ends) + STUB_W / 2,
                              net, frozenset((layer,))))
            made += 1
    pcbnew.ZONE_FILLER(b).Fill(b.Zones())
    pcbnew.SaveBoard(path, b)
    print(f"{made} plane vias placed; no room for {len(failed)}: {', '.join(failed) or '-'}")


if __name__ == "__main__":
    main()
