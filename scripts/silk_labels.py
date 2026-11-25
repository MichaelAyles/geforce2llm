#!/usr/bin/env python3
"""Silkscreen labels: LED function labels, buck placement legends. Idempotent.

  python3 scripts/silk_labels.py kicad/geforce2llm.kicad_pcb

System python3 (pcbnew). Each block is its own PCB group, so it can be moved as one in pcbnew:
  auto_labels_rail   rail LEDs, their resistors, their labels
  auto_labels_dbg    debug header J3, debug LEDs, their resistors, DBGk labels
  auto_labels_U1/U2  buck placement legends
On every run the groups are emptied, the text they held is deleted and redrawn, the footprints stay
where they are (so moving a group in pcbnew and rerunning keeps the move). Also:
- LED references (rail and debug) move to F.Fab: the function label replaces them on silk.
- Debug LED rows get one even pitch, both rows on the same x.
- U2's group is aligned to U1's y (the two bucks are the same layout).
"""
import sys

import pcbnew

MM = pcbnew.FromMM
mm = pcbnew.ToMM
V = pcbnew.VECTOR2I_MM
GROUP = "auto_labels"                 # prefix
H, T = 0.9, 0.15                      # silk text height, stroke (JLC: >= 0.8 mm / 0.15 mm)


def net_of(f, prefix):
    for p in f.Pads():
        n = p.GetNetname().lstrip("/")
        if n.startswith(prefix):
            return n
    return None


def text(b, grp, s, x, y, h=H, just=pcbnew.GR_TEXT_H_ALIGN_CENTER):
    t = pcbnew.PCB_TEXT(b)
    t.SetText(s)
    t.SetLayer(pcbnew.F_SilkS)
    t.SetTextSize(V(h, h))
    t.SetTextThickness(MM(T))
    t.SetHorizJustify(just)
    t.SetVertJustify(pcbnew.GR_TEXT_V_ALIGN_TOP)
    t.SetPosition(V(x, y))
    b.Add(t)
    grp.AddItem(t)
    return t


def ref_to_fab(f):
    r = f.Reference()
    r.SetLayer(pcbnew.F_Fab)
    r.SetTextSize(V(0.6, 0.6))
    r.SetTextThickness(MM(0.1))
    r.SetPosition(f.GetPosition())


def main():
    path = sys.argv[1] if len(sys.argv) > 1 else "kicad/geforce2llm.kicad_pcb"
    b = pcbnew.LoadBoard(path)
    groups = {}
    for g in list(b.Groups()):
        if g.GetName().startswith(GROUP):
            items = list(g.GetItems())
            for it in items:
                g.RemoveItem(it)
            for it in items:
                if isinstance(it, pcbnew.PCB_TEXT):
                    b.Delete(it)
            groups[g.GetName()] = g             # emptied and reused: removing a group crashes pcbnew 10

    def new_group(name, members=()):
        g = groups.get(f"{GROUP}_{name}")
        if g is None:
            g = pcbnew.PCB_GROUP(b)
            g.SetName(f"{GROUP}_{name}")
            b.Add(g)
        for m in members:
            g.AddItem(m)
        return g
    F = {f.GetReference(): f for f in b.GetFootprints()}

    # ---- U2 aligned to U1 (same template, see tidy_placement.py)
    dy = mm(F["U1"].GetPosition().y) - mm(F["U2"].GetPosition().y)
    if abs(dy) > 0.01:
        u2 = [f for f in F.values() if any(p.GetNetname().lstrip("/").startswith("U2_") for p in f.Pads())
              or (f.HasField("Note") and f.GetFieldText("Note").startswith("U2 "))]
        for f in u2 + [F["R8"], next(f for f in F.values() if f.HasField("Note") and "bleed" in f.GetFieldText("Note"))]:
            f.Move(V(0, dy))
        print(f"U2 group ({len(u2) + 2} parts) moved {dy:+.2f} mm to line up with U1")

    # ---- rail LEDs
    grp = new_group("rail")
    rails = [("+12V_IN", "+12V"), ("+5V", "+5V"), ("+3V3_CARD", "CARD\n3V3")]
    for net, label in rails:
        tag = "LED_" + net.strip("+").replace("+", "")
        d = next(f for f in F.values() if f.GetReference().startswith("D") and net_of(f, tag) == tag)
        ref_to_fab(d)
        grp.AddItem(d)
        for r in F.values():
            if r.GetReference().startswith("R") and net_of(r, tag) == tag:
                grp.AddItem(r)
        c = d.GetCourtyard(pcbnew.F_CrtYd).BBox()
        text(b, grp, label, mm(d.GetPosition().x), mm(c.GetBottom()) + 0.25)
        print(f"{d.GetReference()}: {label!r}")

    # ---- debug LEDs: even pitch, labels where the refs were
    grp = new_group("dbg")
    grp.AddItem(F["J3"])                   # the debug header moves with its LEDs
    dbg = []
    for k in range(8):
        d = next(f for f in F.values() if f.GetReference().startswith("D") and net_of(f, f"LED_DBG{k}") == f"LED_DBG{k}")
        r = next(f for f in F.values() if f.GetReference().startswith("R") and net_of(f, f"LED_DBG{k}")
                 and net_of(f, "DBG") == f"DBG{k}")
        dbg.append((k, d, r))
        grp.AddItem(d)
        grp.AddItem(r)
    rows = {}
    for k, d, r in dbg:
        rows.setdefault(round(mm(d.GetPosition().y), 1), []).append((k, d, r))
    xs = sorted(mm(d.GetPosition().x) for _, d, _ in dbg)
    n = max(len(v) for v in rows.values())
    x0, x1 = xs[0], xs[-1]
    pitch = (x1 - x0) / (n - 1)
    for y, items in rows.items():
        for i, (k, d, r) in enumerate(sorted(items, key=lambda t: mm(t[1].GetPosition().x))):
            x = x0 + i * pitch
            for f in (d, r):
                f.SetPosition(V(x, mm(f.GetPosition().y)))
            ref_to_fab(d)
            top = mm(d.GetCourtyard(pcbnew.F_CrtYd).BBox().GetTop())
            t = text(b, grp, f"DBG{k}", x, top - 0.25)
            t.SetVertJustify(pcbnew.GR_TEXT_V_ALIGN_BOTTOM)
    print(f"debug LEDs: {len(rows)} rows, x {x0:.2f} + {pitch:.2f} n")

    # ---- buck legends, refs listed left to right as placed
    def xs_sorted(refs):
        return " ".join(sorted(refs, key=lambda r: mm(F[r].GetPosition().x)))

    legends = []
    for u, rail in (("U1", "12V > 5V"), ("U2", "12V > 3V3")):
        note = lambda f, s: f.HasField("Note") and f.GetFieldText("Note").startswith(s)  # noqa: E731
        cin = [r for r, f in F.items() if note(f, f"{u} input")]
        cout = [r for r, f in F.items() if note(f, f"{u} output")]
        sw = f"{u}_SW"
        L = next(r for r, f in F.items() if r.startswith("L") and net_of(f, sw) == sw)
        bst = next(r for r, f in F.items() if r.startswith("C") and net_of(f, f"{u}_BST"))
        en = next(r for r, f in F.items() if r.startswith("R") and net_of(f, f"{u}_EN"))
        fb = [r for r, f in F.items() if r.startswith("R") and net_of(f, f"{u}_FB")]
        top_row = xs_sorted([bst, en] + fb)
        group = [F[r] for r in [u, L, bst, en] + cin + cout + fb]
        bb = group[0].GetCourtyard(pcbnew.F_CrtYd).BBox()
        for f in group[1:]:
            bb.Merge(f.GetCourtyard(pcbnew.F_CrtYd).BBox())
        if u == "U2":
            bb.Merge(F["R8"].GetCourtyard(pcbnew.F_CrtYd).BBox())
        x, y = mm(bb.GetLeft()), mm(bb.GetBottom()) + 0.8
        lines = [f"{u} {rail}", f"TOP  {top_row}", f"IN   {xs_sorted(cin)}", f"OUT  {xs_sorted(cout)}   L {L}"]
        if u == "U2":
            bleed = next(r for r, f in F.items() if f.HasField("Note") and "bleed" in f.GetFieldText("Note"))
            lines.append(f"SHUNT R8 10mR  BLEED {bleed}")
        legends.append((u, lines, x, y))
    ybase = max(y for *_, y in legends)
    for u, lines, x, _ in legends:
        text(b, new_group(u), "\n".join(lines), x, ybase, h=0.8, just=pcbnew.GR_TEXT_H_ALIGN_LEFT)
        print(f"{u} legend at ({x:.1f}, {ybase:.1f}): " + " | ".join(lines))

    pcbnew.SaveBoard(path, b)
    print("saved", path)


if __name__ == "__main__":
    main()
