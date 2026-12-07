#!/usr/bin/env python3
"""Push schematic changes onto the placed board without touching placement: what Update PCB from
Schematic (F8) does, from the command line. System python3 (pcbnew).

  python3 scripts/sync_board.py [board]

- footprints whose reference is gone from the schematic are deleted (with any track stubs on their pads
  left for DRC to flag)
- every remaining footprint gets the schematic's value, fields and pad nets
- schematic parts missing from the board are reported, not placed (use gen_pcb.py's staging or place by hand)
- nets no pad uses any more are dropped; zones on a dropped net are reported
"""
import pathlib
import sys

import pcbnew

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from gen_pcb import netlist  # noqa: E402


def main():
    path = sys.argv[1] if len(sys.argv) > 1 else str(ROOT / "kicad/geforce2llm.kicad_pcb")
    comps, pin_net = netlist()
    sch = {c["ref"]: c for c in comps}
    b = pcbnew.LoadBoard(path)

    def net(name):
        ni = b.FindNet(name)
        if ni is None:
            ni = pcbnew.NETINFO_ITEM(b, name)
            b.Add(ni)
            print("  new net", name)
        return ni

    removed, changed = [], []
    for f in [x for x in b.GetFootprints()]:
        r = f.GetReference()
        if f.GetAttributes() & pcbnew.FP_BOARD_ONLY:
            continue
        if r not in sch:
            g = f.GetParentGroup()
            if g:
                g.RemoveItem(f)
            removed.append(r)
            b.Delete(f)
            continue
        c = sch[r]
        if f.GetValue() != c["value"]:
            changed.append(f"{r} value {f.GetValue()} -> {c['value']}")
            f.SetValue(c["value"])
        for k, v in c["fields"].items():
            if not f.HasField(k) or f.GetFieldText(k) != v:
                f.SetField(k, v)
                f.GetField(k).SetVisible(False)
        for pad in f.Pads():
            want = pin_net.get((r, pad.GetNumber()))
            if want is None:
                continue
            if pad.GetNetname() != want:
                changed.append(f"{r}.{pad.GetNumber()} {pad.GetNetname()} -> {want}")
                pad.SetNet(net(want))
    on_board = {f.GetReference() for f in b.GetFootprints()}
    missing = sorted(set(sch) - on_board)

    used = {p.GetNetname() for p in b.GetPads()}
    for z in b.Zones():
        if z.GetNetname() and z.GetNetname() not in used:
            print(f"  zone on {z.GetNetname()} has no pads left")
    for t in b.GetTracks():
        if t.GetNetname() and t.GetNetname() not in used:
            print(f"  track/via on dropped net {t.GetNetname()}")
    pcbnew.ZONE_FILLER(b).Fill(b.Zones())
    pcbnew.SaveBoard(path, b)
    print(f"removed {len(removed)}: {' '.join(sorted(removed)) or '-'}")
    print(f"changed {len(changed)}:" + "".join(f"\n  {c}" for c in changed))
    print(f"in schematic, not on board: {' '.join(missing) or '-'}")


if __name__ == "__main__":
    main()
