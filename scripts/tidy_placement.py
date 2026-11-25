#!/usr/bin/env python3
"""Tidy Mike's hand placement: buck template, LED rows, slot rows, decoupling check, 4-layer planes.

  python3 scripts/tidy_placement.py kicad/geforce2llm.kicad_pcb [--no-planes]

System python3 (pcbnew). Edits the board in place; keep a copy first. Leaves every part not named
below where it is, and never moves locked parts.

1. Bucks (U1, U2): one template from TI SLVSE72B Fig 30, rotated +90 so the inductor sits below the
   IC, stamped identically on both. Template, IC rot 0 (pins 1 GND, 2 SW, 3 VIN left; 6 VBST, 5 EN,
   4 VFB right): input caps under the IC across VIN (left) / GND (right), inductor left of SW, output
   caps stacked above the inductor with VOUT at the far left and GND toward pin 1, boot cap top right,
   EN and feedback resistors right of pins 5 and 4.
2. Shunt R8 directly below U2's output, bleed R9 on its card side.
3. Rail LEDs (12 V, 5 V, 5V_CARD, 3V3) in one row, resistor 6 mm above each LED, like the debug row.
4. Debug LEDs and resistors snapped to one 6.0 mm pitch.
5. Slot rows: everything that serves a slot pin on one centre line per side, at the x of its pin(s),
   swept left to right so courtyards do not overlap. Signal / rail pad toward the slot.
6. Decoupling check: distance from every +3V3_CARD slot pin to the nearest decoupling cap.
7. 4 layers: In1 GND everywhere; In2 +3V3_CARD under slot + Nano, GND under the power section.
"""
import csv
import pathlib
import sys

import pcbnew

ROOT = pathlib.Path(__file__).resolve().parents[1]
MM = pcbnew.FromMM
mm = pcbnew.ToMM
V = pcbnew.VECTOR2I_MM
MOVED = set()

BUCK_AT = {"U1": (166.0, 121.0), "U2": (190.0, 121.0)}
LED_ROW = dict(x0=190.0, pitch=6.0, y_led=146.0, y_res=140.0)
DBG_ROW = dict(x0=91.25, pitch=6.0, y_res=66.0, y_led=72.0)
ROW_GAP = 0.25                    # courtyard gap
POWER_SPLIT_X = 152.0             # In2: +3V3_CARD left of this, GND right of it


def fps(b):
    return {f.GetReference(): f for f in b.GetFootprints()}


def pad_net(f, net):
    return [p for p in f.Pads() if p.GetNetname().lstrip("/") == net]


def note(f):
    return f.GetFieldText("Note") if f.HasField("Note") else ""


def crt(f):
    c = f.GetCourtyard(pcbnew.F_CrtYd)
    return c.BBox() if c.OutlineCount() else f.GetBoundingBox(False)


def place(f, x, y, rot, net=None, toward=None):
    """Place at (x, y). With net/toward: try rot and rot+180 and keep the one whose `net` pad is
    nearest the point `toward` (board mm)."""
    if f.IsLocked():
        sys.exit(f"tidy: refusing to move locked {f.GetReference()}")
    MOVED.add(f.GetReference())
    best = None
    for r in ((rot, rot + 180) if net else (rot,)):
        f.SetOrientationDegrees(r % 360)
        f.SetPosition(V(x, y))
        if not net:
            return
        p = pad_net(f, net)[0].GetPosition()
        d = (mm(p.x) - toward[0]) ** 2 + (mm(p.y) - toward[1]) ** 2
        if best is None or d < best[0]:
            best = (d, r)
    f.SetOrientationDegrees(best[1] % 360)
    f.SetPosition(V(x, y))


# ---------------------------------------------------------------- 1. bucks
TEMPLATE = dict(          # role: (tx, ty, base rot, net-role to orient, toward (tx, ty))
    L=(-6.7, 0.0, 0, "sw", (0, 0)),
    cin0=(0.0, 2.85, 0, "vin", (-3, 2.85)), cin1=(0.0, 4.95, 0, "vin", (-3, 4.95)),
    cin2=(0.0, 7.05, 0, "vin", (-3, 7.05)),
    cout0=(-8.25, -4.9, 0, "vout", (-12, -4.9)), cout1=(-8.25, -7.4, 0, "vout", (-12, -7.4)),
    cout2=(-8.25, -9.9, 0, "vout", (-12, -9.9)),
    boot=(3.0, -3.0, 0, "bst", (1.137, -0.95)),
    ren=(3.75, -0.2, 0, "en", (0, 0)), rtop=(3.75, 1.45, 0, "fb", (0, 0)), rbot=(3.75, 3.1, 0, "fb", (0, 0)),
)


def buck_parts(F, u):
    sw, bst, en, fb = f"{u}_SW", f"{u}_BST", f"{u}_EN", f"{u}_FB"
    nets = lambda f: {p.GetNetname().lstrip("/") for p in f.Pads()}  # noqa: E731
    vout = pad_net(F["L1" if u == "U1" else "L2"], "+5V" if u == "U1" else "+3V3_REG")[0].GetNetname().lstrip("/")
    parts = {"L": next(f for f in F.values() if f.GetReference().startswith("L") and sw in nets(f))}
    cin = sorted((f for f in F.values() if note(f).startswith(f"{u} input")),
                 key=lambda f: ("tight" not in note(f), f.GetReference()))
    cout = sorted((f for f in F.values() if note(f) == f"{u} output"), key=lambda f: f.GetReference())
    assert len(cin) == 3 and len(cout) == 3, (u, [c.GetReference() for c in cin], [c.GetReference() for c in cout])
    parts.update({f"cin{i}": c for i, c in enumerate(cin)})
    parts.update({f"cout{i}": c for i, c in enumerate(cout)})
    parts["boot"] = next(f for f in F.values() if nets(f) == {bst, sw})
    parts["ren"] = next(f for f in F.values() if f.GetReference().startswith("R") and en in nets(f))
    rfb = [f for f in F.values() if f.GetReference().startswith("R") and fb in nets(f)]
    parts["rtop"] = next(f for f in rfb if vout in nets(f))
    parts["rbot"] = next(f for f in rfb if "GND" in nets(f))
    return parts, dict(sw=sw, bst=bst, en=en, fb=fb, vin="+12V_IN", vout=vout)


def tidy_bucks(F):
    for u, (cx, cy) in BUCK_AT.items():
        place(F[u], cx, cy, 90)
        parts, roles = buck_parts(F, u)
        to_board = lambda tx, ty: (cx + ty, cy - tx)  # noqa: E731  template rotated +90 (KiCad CCW)
        for role, (tx, ty, rot, netrole, tw) in TEMPLATE.items():
            x, y = to_board(tx, ty)
            place(parts[role], x, y, rot + 90, roles[netrole], to_board(*tw))
        print(f"{u}: at ({cx}, {cy}) rot 90; " + ", ".join(f"{r}={p.GetReference()}" for r, p in parts.items()))


# ---------------------------------------------------------------- 2. shunt + bleed
def tidy_shunt(F):
    cx, cy = BUCK_AT["U2"]
    y = cy + 10.6 + 0.25 + 2.0                       # below U2's output-cap column (template x = -10.6)
    place(F["R8"], cx - 7.5, y, 0, "+3V3_REG", (cx, y))
    r9 = next(f for f in F.values() if "bleed" in note(f))
    place(r9, cx - 7.5 - 3.9 - 0.25 - 1.03 - 0.3, y, 90, "+3V3_CARD", (cx - 7.5, y - 10))
    print(f"shunt R8 at ({cx - 7.5:.2f}, {y:.2f}), bleed {r9.GetReference()} beside it")


# ---------------------------------------------------------------- 3/4. LED rows
RAIL_AND_DEBUG = set()


def led_pairs(F, nets):
    out = []
    for net in nets:
        r = next(f for f in F.values() if f.GetReference().startswith("R") and pad_net(f, net)
                 and any(p.GetNetname().lstrip("/").startswith("LED_") for p in f.Pads()))
        mid = next(p.GetNetname().lstrip("/") for p in r.Pads() if p.GetNetname().lstrip("/").startswith("LED_"))
        d = next(f for f in F.values() if f.GetReference().startswith("D") and pad_net(f, mid))
        out.append((net, r, d))
        RAIL_AND_DEBUG.update({r.GetReference(), d.GetReference()})
    return out


def tidy_leds(F):
    rails = ["+12V_IN", "+5V", "+5V_CARD", "+3V3_CARD"]
    for i, (net, r, d) in enumerate(led_pairs(F, rails)):
        x = LED_ROW["x0"] + i * LED_ROW["pitch"]
        place(r, x, LED_ROW["y_res"], 0)
        place(d, x, LED_ROW["y_led"], 0)
        print(f"rail LED {net}: {r.GetReference()} / {d.GetReference()} at x {x}")
    for i, (net, r, d) in enumerate(led_pairs(F, [f"DBG{k}" for k in range(8)])):
        x = DBG_ROW["x0"] + i * DBG_ROW["pitch"]
        place(r, x, DBG_ROW["y_res"], r.GetOrientationDegrees())
        place(d, x, DBG_ROW["y_led"], d.GetOrientationDegrees())
    print(f"debug LEDs: x {DBG_ROW['x0']} + 6.0 n")


# ---------------------------------------------------------------- 5. slot rows
def slot_geometry(F):
    j = F["J4"]
    pads = {p.GetNumber(): p for p in j.Pads()}
    pin_x = {k: mm(p.GetPosition().x) for k, p in pads.items()}
    ya = mm(pads["A5"].GetPosition().y)
    yb = mm(pads["B5"].GetPosition().y)
    c = crt(j)
    return pin_x, ya, yb, mm(c.GetTop()), mm(c.GetBottom()), mm(c.GetLeft()), mm(c.GetRight())


def slot_assignments(F, pin_x):
    """[(footprint, side, target x, net whose pad faces the slot)]"""
    agp = list(csv.DictReader(open(ROOT / "spec/agp_pins.csv")))
    by_net = {}
    for r in agp:
        if r["net"]:
            by_net.setdefault(r["net"], []).append(r["pad"])
    out = []
    flip = {"A": "B", "B": "A"}
    side_toggle = "A"
    for f in sorted(F.values(), key=lambda f: f.GetReference()):
        n = note(f)
        ref = f.GetReference()
        if n.startswith("at slot position"):
            pos = int(n.split()[-1])
            sides = [s for s in "AB" if f"{s}{pos}" in by_net.get("+3V3_CARD", [])]
            side = sides[0] if len(sides) == 1 else side_toggle
            if len(sides) == 2:
                side_toggle = flip[side_toggle]
            out.append((f, side, pin_x[f"{side}{pos}"], "+3V3_CARD"))
        elif n in ("at B2/B3", "card 5 V bulk"):
            out.append((f, "B", (pin_x["B2"] + pin_x["B3"]) / 2, "+5V_CARD"))
        elif n == "at A1":
            out.append((f, "A", pin_x["A1"], "+12V_CARD"))
        elif "bulk within 20 mm of the slot" in n:
            pins = by_net["+3V3_CARD"]
            out.append((f, "B", sum(pin_x[p] for p in pins) / len(pins), "+3V3_CARD"))
        elif ref.startswith("RN"):
            sigs = [p.GetNetname().lstrip("/") for p in f.Pads() if p.GetNetname().lstrip("/") != "+3V3_CARD"]
            spads = [pd for s in sigs for pd in by_net.get(s, [])]
            side = spads[0][0]
            out.append((f, side, sum(pin_x[p] for p in spads) / len(spads), sigs[0]))
        elif ref.startswith("R") and ("pull-down (spec 5.1)" in n or "fit per section 12.2" in n):
            pad = n.split()[0]
            sig = next(p.GetNetname().lstrip("/") for p in f.Pads() if p.GetNetname().lstrip("/") != "GND")
            out.append((f, pad[0], pin_x[pad], sig))
    # Vref divider + its cap, at the Vref pin
    vref = next(r for r in agp if r["treatment"] == "VREF")
    for f in F.values():
        nets = {p.GetNetname().lstrip("/") for p in f.Pads()}
        if vref["net"] in nets and f.GetReference()[0] in "RC" and f.GetReference() != "J4":
            out.append((f, vref["pad"][0], pin_x[vref["pad"]], vref["net"]))
    return out


def tidy_slot_rows(F):
    pin_x, ya, yb, ctop, cbot, cl, cr = slot_geometry(F)
    rows = {"A": [], "B": []}
    for f, side, tx, net in slot_assignments(F, pin_x):
        rows[side].append((f, tx, net))
    x_lo, x_hi = cl, cr
    for side, items in rows.items():
        pad_y = ya if side == "A" else yb
        # orient first (vertical, chosen pad toward the slot) to know each half-height
        dims = []
        for f, tx, net in items:
            rot = 90
            place(f, tx, pad_y + (-10 if side == "A" else 10), rot, net, (tx, pad_y))
            c = crt(f)
            dims.append((mm(c.GetWidth()) / 2, mm(c.GetHeight()) / 2))
        hmax = max(h for _, h in dims)
        y = (ctop - ROW_GAP - hmax) if side == "A" else (cbot + ROW_GAP + hmax)
        order = sorted(range(len(items)), key=lambda i: items[i][1])
        xs, right = {}, x_lo
        for i in order:
            w = dims[i][0]
            x = max(items[i][1], right + w)
            xs[i], right = x, x + w + ROW_GAP
        limit = x_hi                                  # pull back only the parts that run off the end
        for i in reversed(order):
            w = dims[i][0]
            xs[i] = min(xs[i], limit - w)
            limit = xs[i] - w - ROW_GAP
        for i, (f, tx, net) in enumerate(items):
            f.SetPosition(V(xs[i], y))
        print(f"side {side} row y {y:.2f}: " + ", ".join(
            f"{items[i][0].GetReference()}@{xs[i]:.1f}({xs[i] - items[i][1]:+.1f})" for i in order))


# ---------------------------------------------------------------- 6. decoupling check
def check_decoupling(F):
    pin_x, ya, yb, *_ = slot_geometry(F)
    j = F["J4"]
    pins = [(p.GetNumber(), mm(p.GetPosition().x), mm(p.GetPosition().y)) for p in pad_net(j, "+3V3_CARD")]
    caps = [f for f in F.values() if f.GetReference().startswith("C") and pad_net(f, "+3V3_CARD")
            and "GND" in {p.GetNetname().lstrip("/") for p in f.Pads()}]
    caps = [c for c in caps if abs(mm(c.GetPosition().y) - (ya + yb) / 2) < 15]
    worst = []
    for num, x, y in sorted(pins, key=lambda t: t[1]):
        d, c = min((((mm(c.GetPosition().x) - x) ** 2 + (mm(c.GetPosition().y) - y) ** 2) ** 0.5, c.GetReference())
                   for c in caps)
        worst.append((d, num, c))
    worst.sort(reverse=True)
    print(f"decoupling: {len(pins)} +3V3_CARD slot pins, {len(caps)} caps within 15 mm of the slot; "
          f"worst pin-to-nearest-cap {worst[0][0]:.1f} mm ({worst[0][1]} -> {worst[0][2]}), "
          f"median {sorted(w[0] for w in worst)[len(worst) // 2]:.1f} mm")
    bulk = [c for c in caps if c.GetValue().startswith("100uF")]
    for c in bulk:
        near = min(((mm(c.GetPosition().x) - x) ** 2 + (mm(c.GetPosition().y) - y) ** 2) ** 0.5 for _, x, y in pins)
        print(f"bulk {c.GetReference()}: {near:.1f} mm from the nearest +3V3_CARD slot pin (spec 7.4: within 20 mm)")
    per = []
    for c in caps:
        if note(c).startswith("at slot position"):
            pos = note(c).split()[-1]
            d = min(abs(mm(c.GetPosition().x) - pin_x[s + pos]) for s in "AB" if s + pos in pin_x)
            per.append((c.GetReference(), pos, d))
    print("caps vs their pin (x offset mm): " + ", ".join(f"{r}@{p}:{d:.1f}" for r, p, d in per))
    return worst


# ---------------------------------------------------------------- 7. planes
def add_planes(b):
    b.SetCopperLayerCount(4)
    ds = b.GetDesignSettings()
    edge = b.GetBoardEdgesBoundingBox()
    l, t, r, btm = mm(edge.GetLeft()), mm(edge.GetTop()), mm(edge.GetRight()), mm(edge.GetBottom())
    for z in list(b.Zones()):
        if z.GetLayer() in (pcbnew.In1_Cu, pcbnew.In2_Cu):
            b.Remove(z)
    nets = b.GetNetsByName()

    def zone(layer, net, x0, x1, prio):
        z = pcbnew.ZONE(b)
        z.SetLayer(layer)
        z.SetNet(b.FindNet(net))
        o = z.Outline()
        o.NewOutline()
        for x, y in ((x0, t), (x1, t), (x1, btm), (x0, btm)):
            o.Append(MM(x), MM(y))
        z.SetAssignedPriority(prio)
        z.SetMinThickness(MM(0.25))
        z.SetLocalClearance(MM(0.3))
        z.SetPadConnection(pcbnew.ZONE_CONNECTION_THERMAL)
        z.SetThermalReliefGap(MM(0.3))
        z.SetThermalReliefSpokeWidth(MM(0.5))
        b.Add(z)
        return z

    zs = [zone(pcbnew.In1_Cu, "/GND", l, r, 0),
          zone(pcbnew.In2_Cu, "/+3V3_CARD", l, POWER_SPLIT_X, 1),
          zone(pcbnew.In2_Cu, "/GND", POWER_SPLIT_X + 0.6, r, 0)]
    print(f"4 layers: In1.Cu GND; In2.Cu +3V3_CARD x < {POWER_SPLIT_X}, GND beyond; {len(zs)} zones (unfilled: press B)")
    _ = ds


# ---------------------------------------------------------------- overlap report
def overlaps(F):
    side = {}
    for f in F.values():
        for L in (pcbnew.F_CrtYd, pcbnew.B_CrtYd):
            c = f.GetCourtyard(L)
            if c.OutlineCount():
                side.setdefault(L, []).append((f.GetReference(), c))
    hits = []
    for L, items in side.items():
        for i in range(len(items)):
            for k in range(i + 1, len(items)):
                a, ca = items[i]
                bref, cb = items[k]
                if {a, bref} <= {"NANO1", "J4"}:
                    continue
                if ca.Collide(cb):
                    hits.append(f"{a}/{bref}")
    return hits


def main():
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    path = sys.argv[1]
    b = pcbnew.LoadBoard(path)
    F = fps(b)
    tidy_bucks(F)
    tidy_shunt(F)
    tidy_leds(F)
    tidy_slot_rows(F)
    check_decoupling(F)
    if "--no-planes" not in sys.argv:
        add_planes(b)
    dense = [r for r in MOVED if not r.startswith(("D", "R1", "R10", "R11", "R12")) or r.startswith(("R1", "RN"))]
    dense = [r for r in MOVED if not (r in RAIL_AND_DEBUG)]
    for r in dense:
        t = F[r].Reference()
        t.SetLayer(pcbnew.F_Fab)
        t.SetTextSize(V(0.6, 0.6))
        t.SetTextThickness(MM(0.1))
        t.SetPosition(F[r].GetPosition())
        v = F[r].Value()
        v.SetLayer(pcbnew.F_Fab)
        v.SetTextSize(V(0.5, 0.5))
        v.SetTextThickness(MM(0.08))
        v.SetPosition(F[r].GetPosition() + V(0, 0.9 if F[r].GetOrientationDegrees() % 180 == 0 else 0))
        v.SetVisible(False)
    print(f"references moved to F.Fab on {len(dense)} densely placed parts")
    hits = overlaps(F)
    print("courtyard overlaps:", ", ".join(hits) if hits else "none")
    pcbnew.SaveBoard(path, b)
    print("saved", path)


if __name__ == "__main__":
    main()
