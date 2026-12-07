#!/usr/bin/env python3
"""Everything needed to order and build the board, in fab/ (git-ignored). System python3 + kicad-cli.

  python3 scripts/fab_export.py [--out fab]

Refuses to run unless DRC (with schematic parity) and ERC are clean; the reports are kept in docs/.

  geforce2llm_gerbers.zip     upload to JLCPCB / any fab: Gerbers (4 copper, mask, paste, silk, outline),
                              Gerber job file, Excellon drills (PTH and NPTH separate), drill map
  gerbers/                    the same files unzipped
  jlc/                        bom_jlc.csv + cpl_jlc.csv (JLC assembly), handsolder.csv (order/fit yourself)
  bom/bom_full.csv            every part, grouped, with LCSC / manufacturer / MPN
  bom/positions_all.csv       placement of every footprint incl. THT (KiCad format, mm)
  ipc/                        IPC-D-356 netlist (fab electrical test), IPC-2581, ODB++
  3d/geforce2llm.step         board with components, for enclosure / bracket work
  docs/                       schematic.pdf, pcb_layers.pdf (one page per layer), assembly_top.pdf,
                              DRC / ERC / board-stats reports
  renders/                    3D and 2D renders from renders/
  README.md                   order settings
"""
import json
import pathlib
import shutil
import subprocess
import sys
import zipfile

ROOT = pathlib.Path(__file__).resolve().parents[1]
PCB = ROOT / "kicad/geforce2llm.kicad_pcb"
SCH = ROOT / "kicad/geforce2llm.kicad_sch"
GERBER_LAYERS = "F.Cu,In1.Cu,In2.Cu,B.Cu,F.Mask,B.Mask,F.Paste,B.Paste,F.SilkS,B.SilkS,Edge.Cuts"
PDF_LAYERS = "F.Cu,In1.Cu,In2.Cu,B.Cu,F.SilkS,B.SilkS,F.Mask,B.Mask,F.Fab,Edge.Cuts"
RENDERS = ["pcb_3d_top.png", "pcb_3d_bottom.png", "pcb_3d_iso.png", "pcb_2d.png", "dogs_on_board.png", "schematic.png"]


def kc(*args):
    r = subprocess.run(["kicad-cli", *map(str, args)], capture_output=True, text=True)
    if r.returncode:
        sys.exit(f"fab_export: kicad-cli {' '.join(map(str, args))} failed:\n{r.stdout}\n{r.stderr}")
    return r.stdout


def checks(docs):
    kc("pcb", "drc", "--severity-all", "--schematic-parity", "--refill-zones", "--format", "json",
       "-o", docs / "drc.json", PCB)
    kc("pcb", "drc", "--severity-all", "--schematic-parity", "--refill-zones", "-o", docs / "drc.rpt", PCB)
    d = json.loads((docs / "drc.json").read_text())
    n = {k: len(d.get(k, [])) for k in ("violations", "unconnected_items", "schematic_parity")}
    kc("sch", "erc", "--severity-all", "--format", "json", "-o", docs / "erc.json", SCH)
    kc("sch", "erc", "--severity-all", "-o", docs / "erc.rpt", SCH)
    n["erc"] = sum(len(s.get("violations", [])) for s in json.loads((docs / "erc.json").read_text())["sheets"])
    print("checks:", ", ".join(f"{k} {v}" for k, v in n.items()))
    if any(n.values()):
        sys.exit("fab_export: DRC/ERC not clean, nothing exported (see the reports in docs/)")
    return n


def main():
    out = ROOT / (sys.argv[sys.argv.index("--out") + 1] if "--out" in sys.argv else "fab")
    for sub in ("gerbers", "bom", "ipc", "3d", "docs", "renders"):
        shutil.rmtree(out / sub, ignore_errors=True)
        (out / sub).mkdir(parents=True)
    docs = out / "docs"
    checks(docs)

    g = out / "gerbers"
    kc("pcb", "export", "gerbers", "--layers", GERBER_LAYERS, "--subtract-soldermask", "--check-zones", "-o", g, PCB)
    kc("pcb", "export", "drill", "--excellon-separate-th", "--excellon-units", "mm", "--excellon-oval-format",
       "route", "--generate-map", "--map-format", "gerberx2", "-o", g, PCB)
    zpath = out / "geforce2llm_gerbers.zip"
    with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED) as z:
        for f in sorted(g.iterdir()):
            z.write(f, f.name)

    subprocess.run([sys.executable, str(ROOT / "scripts/jlc_export.py"), str(PCB), "--out", str(out / "jlc")],
                   check=True, capture_output=True)
    kc("sch", "export", "bom", "--fields", "Reference,Value,Footprint,${QUANTITY},${DNP},LCSC,Manufacturer,MPN,JLC",
       "--labels", "Refs,Value,Footprint,Qty,DNP,LCSC,Manufacturer,MPN,JLC",
       "--group-by", "Value,Footprint,LCSC,DNP", "-o", out / "bom/bom_full.csv", SCH)
    kc("pcb", "export", "pos", "--format", "csv", "--units", "mm", "--side", "both", "-o",
       out / "bom/positions_all.csv", PCB)

    kc("pcb", "export", "ipcd356", "-o", out / "ipc/geforce2llm.ipc", PCB)
    kc("pcb", "export", "ipc2581", "--bom-col-mfg-pn", "MPN", "--bom-col-mfg", "Manufacturer",
       "--bom-col-dist-pn", "LCSC", "--bom-col-dist", "LCSC", "-o", out / "ipc/geforce2llm.xml", PCB)
    kc("pcb", "export", "odb", "-o", out / "ipc/geforce2llm_odb.zip", PCB)
    kc("pcb", "export", "step", "--subst-models", "--include-silkscreen", "--include-soldermask", "-f",
       "-o", out / "3d/geforce2llm.step", PCB)

    kc("sch", "export", "pdf", "-o", docs / "schematic.pdf", SCH)
    kc("pcb", "export", "pdf", "--mode-multipage", "--layers", PDF_LAYERS, "--ibt", "--scale", "0",
       "--cl", "Edge.Cuts", "-o", docs / "pcb_layers.pdf", PCB)
    kc("pcb", "export", "pdf", "--mode-single", "--layers", "F.Fab,F.SilkS,Edge.Cuts", "--sp", "--cdnp",
       "--ibt", "--scale", "0", "--black-and-white", "-o", docs / "assembly_top.pdf", PCB)
    kc("pcb", "export", "stats", "-o", docs / "board_stats.txt", PCB)
    for r in RENDERS:
        if (ROOT / "renders" / r).exists():
            shutil.copy(ROOT / "renders" / r, out / "renders" / r)
    shutil.copy(ROOT / "scripts/fab_README.md", out / "README.md")
    n = sum(1 for _ in out.rglob("*") if _.is_file())
    print(f"wrote {out}: {n} files; upload {zpath.name} + jlc/bom_jlc.csv + jlc/cpl_jlc.csv")


if __name__ == "__main__":
    main()
