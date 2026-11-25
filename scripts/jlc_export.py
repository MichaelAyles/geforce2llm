#!/usr/bin/env python3
"""JLCPCB assembly export: SMT BOM + CPL for JLC, and a hand-solder / order list for everything else.

  python3 scripts/jlc_export.py [board.kicad_pcb] [--out fab/jlc]

Sourcing fields (LCSC, Manufacturer, MPN, JLC, Qty, Order note) come from the schematic, which
gen_schematic.py fills from its SRC table. Placement and the SMD/THT split come from the board:
kicad-cli's position export with --smd-only, so only footprints whose attribute is SMD go to JLC.
Run it on the routed board (the XPS copy is the master); positions on an unrouted/staged board are
meaningless.

Outputs in --out:
  bom_jlc.csv      Comment, Designator, Footprint, LCSC          (upload to JLC "BOM")
  cpl_jlc.csv      Designator, Mid X, Mid Y, Layer, Rotation      (upload to JLC "CPL")
  handsolder.csv   THT and off-board parts with LCSC / MPN / quantity, to order from LCSC with the job
Then prints unsourced parts and the extended-part count (JLC charges a loading fee per extended type).

Rotation: written as KiCad reports it. JLC's preview may show some parts turned (often SOT-23, diodes,
polarised parts); fix those in the JLC viewer or add a "JLC_ROT" field (degrees added) to the symbol.
"""
import collections
import csv
import pathlib
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET

ROOT = pathlib.Path(__file__).resolve().parents[1]
SCH = ROOT / "kicad/geforce2llm.kicad_sch"

# Bought for the build but not on the board as footprints.
OFFBOARD = [
    dict(ref="SW1", desc="rocker switch, SPST, 3 A @ 12 V min, panel/lead-wired to J2", lcsc="C268222",
         mfr="HONGJU", mpn="MR1-110-C5N-BB", qty=1),
    dict(ref="J2 mate", desc="JST XH 2-pin housing + 2 contacts", lcsc="C144401 + 2x C140573",
         mfr="JST", mpn="XHP-2 + SXH-001T-P0.6", qty=1),
    dict(ref="JP3 cap", desc="2.54 mm jumper cap, 3 A", lcsc="C100114", mfr="BOOMELE", mpn="2.54 closed cap", qty=1),
    dict(ref="H1-H4", desc="M3 x 20 standoffs + screws (legs)", lcsc="", mfr="", mpn="", qty=4),
    dict(ref="DE0-Nano", desc="Terasic DE0-Nano", lcsc="", mfr="Terasic", mpn="P0082", qty=1),
]


def run(*a):
    r = subprocess.run(a, capture_output=True, text=True)
    if r.returncode:
        sys.exit(f"{a[0]} failed:\n{r.stderr or r.stdout}")
    return r.stdout


def schematic_parts(tmp):
    """{ref: dict(value, footprint, fields, in_bom, dnp)} from the schematic netlist."""
    net = tmp / "net.xml"
    run("kicad-cli", "sch", "export", "netlist", "--format", "kicadxml", "-o", str(net), str(SCH))
    parts = {}
    for c in ET.parse(net).getroot().iter("comp"):
        ref = c.get("ref")
        f = {x.get("name"): (x.text or "") for x in c.iter("field")}
        props = {x.get("name"): x.get("value") for x in c.iter("property")}
        parts[ref] = dict(value=c.findtext("value"), footprint=c.findtext("footprint") or "", fields=f,
                          in_bom="exclude_from_bom" not in props, dnp="dnp" in props)
    return parts


def smd_positions(board, tmp):
    pos = tmp / "pos.csv"
    run("kicad-cli", "pcb", "export", "pos", "--format", "csv", "--units", "mm", "--side", "both",
        "--smd-only", "--exclude-dnp", "-o", str(pos), str(board))
    return {r["Ref"]: r for r in csv.DictReader(open(pos))}


def main():
    args = [a for a in sys.argv[1:]]
    out = ROOT / "fab/jlc"
    if "--out" in args:
        i = args.index("--out")
        out = pathlib.Path(args[i + 1])
        del args[i:i + 2]
    board = pathlib.Path(args[0]) if args else ROOT / "kicad/geforce2llm.kicad_pcb"
    out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as t:
        tmp = pathlib.Path(t)
        parts = schematic_parts(tmp)
        smd = smd_positions(board, tmp)

    bom = [r for r, p in parts.items() if p["in_bom"] and not p["dnp"] and not r.startswith("#")]
    missing_on_board = sorted(set(smd) - set(parts))
    jlc, hand, unsourced = collections.OrderedDict(), [], []
    for ref in sorted(bom, key=lambda r: (r.rstrip("0123456789"), int("0" + r[len(r.rstrip("0123456789")):]))):
        p = parts[ref]
        f = p["fields"]
        lcsc = f.get("LCSC", "")
        if not lcsc:
            unsourced.append(ref)
        if ref in smd:
            key = (lcsc, p["footprint"].split(":")[-1]) if lcsc else (ref, p["footprint"].split(":")[-1])
            jlc.setdefault(key, []).append(ref)
        else:
            hand.append(dict(ref=ref, value=p["value"], footprint=p["footprint"].split(":")[-1], lcsc=lcsc,
                             mfr=f.get("Manufacturer", ""), mpn=f.get("MPN", ""), qty=int(f.get("Qty", "1")),
                             note=f.get("Order note", "")))

    with open(out / "bom_jlc.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["Comment", "Designator", "Footprint", "LCSC"])
        for (lcsc, fp), refs in jlc.items():
            w.writerow([parts[refs[0]]["value"], ",".join(refs), fp, parts[refs[0]]["fields"].get("LCSC", "")])
    with open(out / "cpl_jlc.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["Designator", "Mid X", "Mid Y", "Layer", "Rotation"])
        for refs in jlc.values():
            for ref in refs:
                r = smd[ref]
                rot = (float(r["Rot"]) + float(parts[ref]["fields"].get("JLC_ROT", "0") or 0)) % 360
                w.writerow([ref, f"{float(r['PosX']):.4f}mm", f"{float(r['PosY']):.4f}mm",
                            "Top" if r["Side"].lower().startswith("top") else "Bottom", f"{rot:g}"])
    # THT grouped by part number for ordering
    grp = collections.OrderedDict()
    for h in hand:
        k = (h["lcsc"], h["mpn"], h["value"])
        g = grp.setdefault(k, dict(h, refs=[], total=0))
        g["refs"].append(h["ref"])
        g["total"] += h["qty"]
    with open(out / "handsolder.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["Designators", "Value", "Footprint", "Qty", "LCSC", "Manufacturer", "MPN", "Note"])
        for g in grp.values():
            w.writerow([",".join(g["refs"]), g["value"], g["footprint"], g["total"], g["lcsc"], g["mfr"], g["mpn"],
                        g["note"]])
        for o in OFFBOARD:
            w.writerow([o["ref"], o["desc"], "off-board", o["qty"], o["lcsc"], o["mfr"], o["mpn"], ""])

    kinds = collections.Counter()
    for refs in jlc.values():
        kinds[parts[refs[0]]["fields"].get("JLC", "?")] += 1
    n_place = sum(len(r) for r in jlc.values())
    print(f"board: {board}")
    print(f"JLC SMT: {len(jlc)} lines, {n_place} placements; types basic {kinds['basic']}, "
          f"extended {kinds['extended']} (~${3 * kinds['extended']} loading), other {kinds['?']}")
    print(f"hand-solder/order: {len(grp)} lines, {sum(g['total'] for g in grp.values())} pieces + {len(OFFBOARD)} off-board")
    if unsourced:
        print("no LCSC number:", ", ".join(unsourced))
    if missing_on_board:
        print("on the board but not in the schematic:", ", ".join(missing_on_board))
    notplaced = [r for r in bom if r not in smd and parts[r]["footprint"] and "_SMD" in parts[r]["footprint"]]
    if notplaced:
        print("SMD-library footprints not marked SMD on the board (check attributes):", ", ".join(notplaced))
    print(f"wrote {out}/bom_jlc.csv, cpl_jlc.csv, handsolder.csv")


if __name__ == "__main__":
    main()
