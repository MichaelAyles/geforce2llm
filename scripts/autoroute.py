#!/usr/bin/env python3
"""Freerouting round trip. System python3 (pcbnew).

  python3 scripts/autoroute.py export  [board] [out.dsn]   # In1/In2 -> power layers, write Specctra DSN
  python3 scripts/autoroute.py import  [board] [in.ses]    # import the routed session, refill zones, save

Run freerouting in between, e.g.
  java -jar ~/tools/freerouting/freerouting-2.5.0.jar --gui.enabled=false -de board.dsn -do board.ses -mp 30

In1.Cu (GND) and In2.Cu (+3V3_CARD | GND) are marked as power layers so the DSN exports their zones as
planes: freerouting drops a via to the plane instead of running a trace on an inner layer.
"""
import pathlib
import sys

import pcbnew

ROOT = pathlib.Path(__file__).resolve().parents[1]
BOARD = str(ROOT / "kicad/geforce2llm.kicad_pcb")


def export(board=BOARD, dsn="/tmp/fr/board.dsn"):
    b = pcbnew.LoadBoard(board)
    for layer in (pcbnew.In1_Cu, pcbnew.In2_Cu):
        b.SetLayerType(layer, pcbnew.LT_POWER)
    pcbnew.SaveBoard(board, b)
    for g in b.Groups():                     # scripted power copper and plane vias: fixed for the router only,
        if g.GetName() in ("auto_power", "auto_plane_vias"):          # the saved board stays unlocked
            for it in g.GetItems():
                if it.Type() in (pcbnew.PCB_TRACE_T, pcbnew.PCB_VIA_T):
                    it.SetLocked(True)
    pathlib.Path(dsn).parent.mkdir(parents=True, exist_ok=True)
    assert pcbnew.ExportSpecctraDSN(b, dsn), "DSN export failed"
    print("wrote", dsn)


def imp(board=BOARD, ses="/tmp/fr/board.ses"):
    b = pcbnew.LoadBoard(board)
    assert pcbnew.ImportSpecctraSES(b, ses), "SES import failed"
    pcbnew.ZONE_FILLER(b).Fill(b.Zones())
    pcbnew.SaveBoard(board, b)
    tracks = [t for t in b.GetTracks() if t.Type() == pcbnew.PCB_TRACE_T]
    vias = [t for t in b.GetTracks() if t.Type() == pcbnew.PCB_VIA_T]
    print(f"imported {ses}: {len(tracks)} tracks, {len(vias)} vias, "
          f"{pcbnew.ToMM(sum(t.GetLength() for t in tracks)) / 1000:.2f} m of track")


if __name__ == "__main__":
    cmd, args = sys.argv[1:2], sys.argv[2:]
    if cmd == ["export"]:
        export(*args)
    elif cmd == ["import"]:
        imp(*args)
    else:
        sys.exit(__doc__)
