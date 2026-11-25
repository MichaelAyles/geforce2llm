#!/usr/bin/env python3
"""Freerouting round trip. System python3 (pcbnew).

  python3 scripts/autoroute.py export  [board] [out.dsn] [--fix-all]   # In1/In2 -> power layers, write DSN;
                                                          # --fix-all: route only what is still unconnected
  python3 scripts/autoroute.py import  [board] [in.ses]    # import the routed session, refill zones, save
  python3 scripts/autoroute.py merge   board in.ses         # after --fix-all: add only the new wiring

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


def export(board=BOARD, dsn="/tmp/fr/board.dsn", fix_all=False):
    """fix_all: every existing track and via is fixed for the router (fill in the gaps only)."""
    b = pcbnew.LoadBoard(board)
    for layer in (pcbnew.In1_Cu, pcbnew.In2_Cu):
        b.SetLayerType(layer, pcbnew.LT_POWER)
    pcbnew.SaveBoard(board, b)
    if fix_all:
        for t in b.GetTracks():
            t.SetLocked(True)
    for g in b.Groups():                     # scripted power copper and plane vias: fixed for the router only,
        if g.GetName() in ("auto_power", "auto_plane_vias"):          # the saved board stays unlocked
            for it in g.GetItems():
                if it.Type() in (pcbnew.PCB_TRACE_T, pcbnew.PCB_VIA_T):
                    it.SetLocked(True)
    pathlib.Path(dsn).parent.mkdir(parents=True, exist_ok=True)
    assert pcbnew.ExportSpecctraDSN(b, dsn), "DSN export failed"
    print("wrote", dsn)


def merge(board, ses):
    """After an export with --fix-all the session holds only the new wiring, and KiCad's SES import replaces
    every track on the board. So import into a scratch copy and add just those new tracks to the real board."""
    import shutil
    import tempfile
    with tempfile.TemporaryDirectory() as tmp:
        scratch = str(pathlib.Path(tmp) / "scratch.kicad_pcb")
        shutil.copy(board, scratch)
        s = pcbnew.LoadBoard(scratch)
        assert pcbnew.ImportSpecctraSES(s, ses), "SES import failed"
        new = [t for t in s.GetTracks()]
        b = pcbnew.LoadBoard(board)
        n = 0
        for t in new:
            net = b.FindNet(t.GetNetname())
            if t.Type() == pcbnew.PCB_VIA_T:
                c = pcbnew.PCB_VIA(b)
                c.SetPosition(t.GetPosition())
                c.SetWidth(t.GetWidth(pcbnew.F_Cu))
                c.SetDrill(t.GetDrillValue())
                c.SetViaType(t.GetViaType())
                c.SetLayerPair(t.TopLayer(), t.BottomLayer())
            else:
                c = pcbnew.PCB_TRACK(b)
                c.SetStart(t.GetStart())
                c.SetEnd(t.GetEnd())
                c.SetWidth(t.GetWidth())
                c.SetLayer(t.GetLayer())
            c.SetNet(net)
            b.Add(c)
            n += 1
        pcbnew.ZONE_FILLER(b).Fill(b.Zones())
        pcbnew.SaveBoard(board, b)
    print(f"merged {n} new tracks/vias from {ses} into {board}")


def imp(board=BOARD, ses="/tmp/fr/board.ses"):
    b = pcbnew.LoadBoard(board)
    assert pcbnew.ImportSpecctraSES(b, ses), "SES import failed"
    for t in b.GetTracks():                  # fixed-for-the-router comes back locked; the board stays editable
        t.SetLocked(False)
    pcbnew.ZONE_FILLER(b).Fill(b.Zones())
    pcbnew.SaveBoard(board, b)
    tracks = [t for t in b.GetTracks() if t.Type() == pcbnew.PCB_TRACE_T]
    vias = [t for t in b.GetTracks() if t.Type() == pcbnew.PCB_VIA_T]
    print(f"imported {ses}: {len(tracks)} tracks, {len(vias)} vias, "
          f"{pcbnew.ToMM(sum(t.GetLength() for t in tracks)) / 1000:.2f} m of track")


if __name__ == "__main__":
    cmd, args = sys.argv[1:2], sys.argv[2:]
    if cmd == ["export"]:
        fix = "--fix-all" in args
        export(*[a for a in args if a != "--fix-all"], fix_all=fix)
    elif cmd == ["import"]:
        imp(*args)
    elif cmd == ["merge"]:
        merge(*args)
    else:
        sys.exit(__doc__)
