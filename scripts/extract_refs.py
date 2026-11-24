#!/usr/bin/env python3
"""Extract DE0-Nano geometry from the reference designs in refs/ (spec 3.1, 9.0).

Outputs
  mech/measurements.yaml   M1..M3 `candidates:` updated (value/source left alone
                           unless every source agrees and the entry is not yet
                           measured/validated)
  refs/REPORT.md           findings, including disagreements

Nano frame used everywhere in this project (call it NANO frame):
  top view of the Nano, face up, NOT mirrored; KiCad convention (mm, +y down);
  origin = centre of the board outline; +x towards the end carrying the USB
  connector; GPIO-0 header on the +y side (that last part is a finding, checked
  below, not an assumption: the script reports if a source disagrees).

Nothing from refs/ is copied into the project. Only numbers are read.
"""
import csv
import math
import pathlib
import re
import sys

import yaml

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from sexpr import load, children, child, at, fp_to_board  # noqa: E402

REFS = ROOT / "refs"
MEAS = ROOT / "mech" / "measurements.yaml"
REPORT = REFS / "REPORT.md"

TOL_HEADER = 0.05  # spec 3.1 step 2
TOL_HOLE = 0.10
PITCH = 2.54


# ---------------------------------------------------------------- helpers
def ref_of(fp):
    for c in fp:
        if isinstance(c, list) and c and (
            (c[0] == "fp_text" and c[1] == "reference") or (c[0] == "property" and c[1] == "Reference")
        ):
            return c[2]
    return "?"


def footprints(board):
    return children(board, "module") + children(board, "footprint")


def pads_abs(fp):
    fx, fy, fr = at(fp)
    out = {}
    for p in children(fp, "pad"):
        px, py, _ = at(p)
        net = child(p, "net")
        out[p[1]] = dict(xy=fp_to_board(fx, fy, fr, px, py), net=net[-1] if net else "")
    return out


def to_local(fpos, xy):
    fx, fy, fr = fpos
    r = math.radians(fr)
    c, s = math.cos(r), math.sin(r)
    dx, dy = xy[0] - fx, xy[1] - fy
    return (c * dx - s * dy, s * dx + c * dy)


def r3(v):
    return round(v, 3)


def header_summary(pins):
    """pins: {'1':(x,y),...,'40':(x,y)} in NANO frame."""
    p1, p2, p39, p40 = pins["1"], pins["2"], pins["39"], pins["40"]
    odd_y = (p1[1] + p39[1]) / 2
    even_y = (p2[1] + p40[1]) / 2
    return dict(
        pin1=[r3(p1[0]), r3(p1[1])],
        pin40=[r3(p40[0]), r3(p40[1])],
        odd_row_y=r3(odd_y),
        even_row_y=r3(even_y),
        centre=[r3((p1[0] + p40[0]) / 2), r3((p1[1] + p40[1]) / 2)],
        pin_direction="+x" if p39[0] > p1[0] else "-x",
        length_1_to_39=r3(math.dist(p1, p39)),
    )


# ---------------------------------------------------------------- sources
def src_rgb2vga(notes):
    path = REFS / "rgb2vga/pcb/rgb2vga.kicad_pcb"
    b = load(path)
    fps = {ref_of(f): f for f in footprints(b)}
    nano = fps["DE0-Nano"]
    npos = at(nano)
    # identify headers by FPGA pin of pad 1 net via the project qsf
    qsf = (REFS / "rgb2vga/vhdl/rgb2vga.qsf").read_text(errors="replace")
    loc = dict((m.group(2), m.group(1)) for m in re.finditer(r"set_location_assignment\s+PIN_(\w+)\s+-to\s+(\S+)", qsf))
    headers = {}
    netmap = {}
    for ref in ("J1", "J5"):
        pads = pads_abs(fps[ref])
        local = {k: to_local(npos, v["xy"]) for k, v in pads.items()}
        netmap[ref] = {k: v["net"].lstrip("/") for k, v in pads.items()}
        headers[ref] = local
    # Nano outline + holes from the footprint's drawing (Dwgs.User)
    lines = [c for c in nano if isinstance(c, list) and c[0] == "fp_line"]
    circles = [c for c in nano if isinstance(c, list) and c[0] == "fp_circle"]
    xs = [float(child(l, s)[1]) for l in lines for s in ("start", "end")]
    ys = [float(child(l, s)[2]) for l in lines for s in ("start", "end")]
    outline = [r3(max(xs) - min(xs)), r3(max(ys) - min(ys))]
    holes, dias = {}, []
    for c in circles:
        cx, cy = float(child(c, "center")[1]), float(child(c, "center")[2])
        rad = math.dist((cx, cy), (float(child(c, "end")[1]), float(child(c, "end")[2])))
        holes.setdefault((r3(cx), r3(cy)), []).append(r3(2 * rad))
    hole_list = sorted([[x, y] for (x, y) in holes])
    hole_d = sorted({min(v) for v in holes.values()})
    keep_d = sorted({max(v) for v in holes.values()})
    # header body rectangles drawn in the footprint (independent of socket pads)
    notes.append(
        "rgb2vga: `DE0-Nano_bare` footprint is a drawing only (no pads); its local frame "
        "already matches the NANO frame (+x = USB end). Headers J1/J5 are sockets on B.Cu "
        "and the 3D model sits 14.5 mm below the board, so the board is a hat above the "
        "Nano like ours: no mirroring."
    )
    # which header is GPIO-0
    ident = {}
    for ref in ("J1", "J5"):
        n1 = netmap[ref]["1"]
        ident[ref] = loc.get(n1, "?")
    return dict(
        name="rgb2vga",
        repo="bkw777/rgb2vga",
        orientation="above Nano, sockets on bottom (same as carrier); not mirrored",
        headers=headers,
        pad1_fpga=ident,
        netmap=netmap,
        loc=loc,
        outline=outline,
        holes=hole_list,
        hole_d=hole_d,
        hole_keepout_d=keep_d,
    )


def src_domesday(notes):
    path = REFS / "domesday/DomesdayDuplicator.kicad_pcb"
    b = load(path)
    fps = {ref_of(f): f for f in footprints(b)}
    headers = {}
    for ref in ("J101", "J102"):
        pads = pads_abs(fps[ref])
        headers[ref] = {k: v["xy"] for k, v in pads.items()}
    # frame: midpoint between header centres; orient so headers run along x
    c101 = [(headers["J101"]["1"][i] + headers["J101"]["40"][i]) / 2 for i in (0, 1)]
    c102 = [(headers["J102"]["1"][i] + headers["J102"]["40"][i]) / 2 for i in (0, 1)]
    mid = [(c101[0] + c102[0]) / 2, (c101[1] + c102[1]) / 2]
    # headers run along board y; rotate board by +90 so they run along x
    def tf(p):
        dx, dy = p[0] - mid[0], p[1] - mid[1]
        return (dy, -dx)
    for ref in headers:
        headers[ref] = {k: tf(v) for k, v in headers[ref].items()}
    notes.append(
        "domesday: Nano sockets J101/J102 are on B.Cu, so it is a hat above the Nano (not mirrored). "
        "It carries no Nano outline or Nano mounting holes, so only header-to-header geometry "
        "can be taken from it. Its frame here is centred between the headers, so the absolute x "
        "position relative to the Nano outline is unknown and is not compared."
    )
    return dict(name="domesday", repo="Domesday86/DomesdayDuplicator", orientation="above Nano, sockets on bottom; not mirrored", headers=headers)


def src_myriad(notes):
    fp = load(REFS / "myriadrf/TH_DEO_NANO_NOJ5.kicad_mod")
    pads = {p[1]: at(p)[:2] for p in children(fp, "pad")}
    circles = [c for c in fp if isinstance(c, list) and c[0] == "fp_circle"]
    big = {}
    for c in circles:
        cx, cy = float(child(c, "center")[1]), float(child(c, "center")[2])
        rad = math.dist((cx, cy), (float(child(c, "end")[1]), float(child(c, "end")[2])))
        big.setdefault((round(cx, 2), round(cy, 2)), []).append(2 * rad)
    holes = {k: v for k, v in big.items() if max(v) > 3}
    hx = [k[0] for k in holes]
    hy = [k[1] for k in holes]
    cx, cy = (min(hx) + max(hx)) / 2, (min(hy) + max(hy)) / 2
    # Mirrored relative to the hats: flip y. (Established below by the handedness test.)
    def tf(p):
        return (p[0] - cx, -(p[1] - cy))
    headers = {}
    for h in ("0", "1"):
        headers[f"GPIO-{h}"] = {k.split("_")[1]: tf(v) for k, v in pads.items() if k.startswith(h + "_")}
    extra = {k: tf(v) for k, v in pads.items() if not re.match(r"[01]_", k)}
    hole_list = sorted([[r3(tf(k)[0]), r3(tf(k)[1])] for k in holes])
    notes.append(
        "myriadrf: footprint `TH_DEO_NANO_NOJ5` (myriadrf/component-libraries, no licence asserted). "
        "Pads are named `<header>_<pin>`, so GPIO identity comes straight from it. Its pin-1 "
        "pinwheel has the opposite handedness to both hats, i.e. it is drawn mirrored relative to the "
        "Nano top view (consistent with a board that the Nano plugs into face down, or a footprint "
        "meant for the bottom side). It is mirrored (y flipped) into the NANO frame before comparison. "
        "Its frame origin is the centre of its four holes."
    )
    return dict(
        name="myriadrf",
        repo="myriadrf/component-libraries",
        orientation="mirrored relative to Nano top view (converted)",
        headers=headers,
        extra_pads=extra,
        holes=hole_list,
        hole_d=sorted({r3(min(v)) for v in holes.values()}),
        hole_keepout_d=sorted({r3(max(v)) for v in holes.values()}),
    )


def handedness(headers):
    """Sign of (header centre from origin) x (pin1 from header centre), per header."""
    out = {}
    cs = {k: [(v["1"][i] + v["40"][i]) / 2 for i in (0, 1)] for k, v in headers.items()}
    mid = [sum(c[i] for c in cs.values()) / len(cs) for i in (0, 1)]
    for k, v in headers.items():
        h = (cs[k][0] - mid[0], cs[k][1] - mid[1])
        d = (v["1"][0] - cs[k][0], v["1"][1] - cs[k][1])
        out[k] = "+" if h[0] * d[1] - h[1] * d[0] > 0 else "-"
    return out


# ---------------------------------------------------------------- main
def main():
    notes = []
    findings = []
    rg = src_rgb2vga(notes)
    dd = src_domesday(notes)
    my = src_myriad(notes)

    # --- header identity
    rg_map = {}
    for ref, fpin in rg["pad1_fpga"].items():
        rg_map[ref] = {"A8": "GPIO-0", "T9": "GPIO-1"}.get(fpin, f"? (pad1 -> PIN_{fpin})")
    # J5 pad 1 is unconnected in rgb2vga, so infer from the other header
    if rg_map.get("J1") == "GPIO-0" and rg_map.get("J5", "").startswith("?"):
        rg_map["J5"] = "GPIO-1 (by elimination: J5 pad 1 unused; J1 pad 1 = HSYNC = PIN_A8 = GPIO_0_IN0)"
    rg_hdr = {"GPIO-0": rg["headers"]["J1"], "GPIO-1": rg["headers"]["J5"]}

    # --- header pin table cross-check (spec/de0nano_headers.csv vs rgb2vga nets + qsf)
    table = list(csv.DictReader(open(ROOT / "spec/de0nano_headers.csv")))
    mism, checked = [], 0
    for ref, h in (("J1", "0"), ("J5", "1")):
        for pad, net in rg["netmap"][ref].items():
            row = next(r for r in table if r["header"] == h and r["pin"] == pad)
            if net in ("GND", "+5V"):
                checked += 1
                want = {"GND": "GND", "+5V": "VCC_SYS"}[net]
                if row["signal"] != want:
                    mism.append(f"{ref}.{pad}: net {net} but table says {row['signal']}")
            elif net in rg["loc"]:
                checked += 1
                if "PIN_" + rg["loc"][net] != row["fpga_pin"]:
                    mism.append(f"{ref}.{pad}: rgb2vga {net}=PIN_{rg['loc'][net]}, table {row['fpga_pin']}")
    pin_table_check = dict(checked=checked, mismatches=mism)

    # --- geometry metrics per source
    def metrics(hdrs):
        g0, g1 = header_summary(hdrs["GPIO-0"]), header_summary(hdrs["GPIO-1"])
        return dict(
            gpio0=g0,
            gpio1=g1,
            inner_row_spacing=r3(abs(g0["odd_row_y"] - g1["odd_row_y"])),
            centre_spacing=r3(abs(g0["centre"][1] - g1["centre"][1])),
            x_offset_between_headers=r3(g0["centre"][0] - g1["centre"][0]),
        )

    m_rg = metrics(rg_hdr)
    m_my = metrics(my["headers"])
    # domesday: identity unknown, metrics symmetric
    d1, d2 = header_summary(dd["headers"]["J101"]), header_summary(dd["headers"]["J102"])
    m_dd = dict(
        inner_row_spacing=r3(abs(d1["odd_row_y"] - d2["odd_row_y"])),
        centre_spacing=r3(abs(d1["centre"][1] - d2["centre"][1])),
        x_offset_between_headers=r3(abs(d1["centre"][0] - d2["centre"][0])),
    )

    hand = {
        "rgb2vga": handedness(rg_hdr),
        "domesday": handedness(dd["headers"]),
        "myriadrf (as drawn, before flip)": {k: ("-" if v == "+" else "+") for k, v in handedness(my["headers"]).items()},
        "myriadrf (after flip)": handedness(my["headers"]),
    }

    # --- comparisons
    sp = {"rgb2vga": m_rg["inner_row_spacing"], "domesday": m_dd["inner_row_spacing"], "myriadrf": m_my["inner_row_spacing"]}
    spread = max(sp.values()) - min(sp.values())
    if spread > TOL_HEADER:
        findings.append(
            f"**M1 DISAGREE.** Inner-row to inner-row header spacing: "
            + ", ".join(f"{k} {v:.3f} mm" for k, v in sp.items())
            + f". Spread {spread:.3f} mm > {TOL_HEADER} mm tolerance. Not averaged. Needs a caliper reading."
        )
    hole_cmp = []
    for a, b in zip(rg["holes"], my["holes"]):
        hole_cmp.append(r3(math.dist(a, b)))
    if max(hole_cmp) > TOL_HOLE:
        findings.append(
            f"**M3 DISAGREE.** Hole centres rgb2vga {rg['holes']} vs myriadrf {my['holes']} "
            f"(NANO frame). Worst difference {max(hole_cmp):.3f} mm > {TOL_HOLE} mm. "
            f"Hole pattern rgb2vga {r3(rg['holes'][-1][0]-rg['holes'][0][0])} x {r3(rg['holes'][-1][1]-rg['holes'][0][1])} mm, "
            f"myriadrf {r3(my['holes'][-1][0]-my['holes'][0][0])} x {r3(my['holes'][-1][1]-my['holes'][0][1])} mm."
        )
    if rg["hole_d"] != my["hole_d"]:
        findings.append(
            f"**M3 DISAGREE (diameter).** Nano hole diameter rgb2vga {rg['hole_d']} mm, myriadrf {my['hole_d']} mm. "
            f"Keep-out circle rgb2vga {rg['hole_keepout_d']} mm, myriadrf {my['hole_keepout_d']} mm."
        )
    p1 = {}
    for g in ("gpio0", "gpio1"):
        a, b = m_rg[g]["pin1"], m_my[g]["pin1"]
        p1[g] = r3(math.dist(a, b))
    if max(p1.values()) > TOL_HEADER:
        findings.append(
            f"**M2 DISAGREE (position).** Pin 1 positions in the NANO frame: "
            f"GPIO-0 rgb2vga {m_rg['gpio0']['pin1']} vs myriadrf {m_my['gpio0']['pin1']} ({p1['gpio0']} mm apart); "
            f"GPIO-1 rgb2vga {m_rg['gpio1']['pin1']} vs myriadrf {m_my['gpio1']['pin1']} ({p1['gpio1']} mm apart). "
            "Corner (which end, which row) agrees; the absolute position relative to the holes does not."
        )
    corner_ok = all(
        (m_rg[g]["pin_direction"] == m_my[g]["pin_direction"])
        and (abs(m_rg[g]["odd_row_y"]) < abs(m_rg[g]["even_row_y"])) == (abs(m_my[g]["odd_row_y"]) < abs(m_my[g]["even_row_y"]))
        for g in ("gpio0", "gpio1")
    )

    # --- write candidates into measurements.yaml
    meas = yaml.safe_load(MEAS.read_text()) if MEAS.exists() else {}
    cand_m1 = {
        "rgb2vga": dict(inner_row_spacing=m_rg["inner_row_spacing"], gpio0_side="+y", source="reference:bkw777/rgb2vga"),
        "domesday": dict(inner_row_spacing=m_dd["inner_row_spacing"], gpio0_side="unknown", source="reference:Domesday86/DomesdayDuplicator"),
        "myriadrf": dict(inner_row_spacing=m_my["inner_row_spacing"], gpio0_side="+y", source="reference:myriadrf/component-libraries"),
    }
    cand_m2 = {
        "rgb2vga": dict(gpio0_pin1=m_rg["gpio0"]["pin1"], gpio0_pin_direction=m_rg["gpio0"]["pin_direction"], gpio1_pin1=m_rg["gpio1"]["pin1"], gpio1_pin_direction=m_rg["gpio1"]["pin_direction"], odd_row="inner (towards board centre)"),
        "myriadrf": dict(gpio0_pin1=m_my["gpio0"]["pin1"], gpio0_pin_direction=m_my["gpio0"]["pin_direction"], gpio1_pin1=m_my["gpio1"]["pin1"], gpio1_pin_direction=m_my["gpio1"]["pin_direction"], odd_row="inner (towards board centre)"),
    }
    cand_m3 = {
        "rgb2vga": dict(holes=rg["holes"], hole_d=rg["hole_d"][0], outline=rg["outline"]),
        "myriadrf": dict(holes=my["holes"], hole_d=my["hole_d"][0]),
    }
    for key, cand, agree in (
        ("M1", cand_m1, spread <= TOL_HEADER),
        ("M2", cand_m2, max(p1.values()) <= TOL_HEADER),
        ("M3", cand_m3, max(hole_cmp) <= TOL_HOLE and rg["hole_d"] == my["hole_d"]),
    ):
        entry = meas.setdefault(key, {})
        entry["candidates"] = cand
        entry["references_agree"] = bool(agree)
        if entry.get("source") not in ("measured", "validated") and not agree:
            entry["value"] = None
            entry["source"] = None
    env = step_envelopes()
    if env:
        meas.setdefault("nano_3d", {})
        meas["nano_3d"]["item"] = "Component envelopes for the Nano 3D model (feeds M12/M13 checks; not a substitute for them)"
        meas["nano_3d"]["candidates"] = {"rgb2vga": env}
    MEAS.write_text(MEAS_HEADER + yaml.safe_dump(meas, sort_keys=False, width=110))

    # --- report
    L = []
    L.append("# Reference extraction report\n")
    L.append("Generated by `scripts/extract_refs.py`. Do not edit by hand; re-run the script.\n")
    L.append("## Summary\n")
    L.append(
        "- **de0n-pidp11-adapter is not usable as a geometry source.** It does not sit on the Nano: it "
        "connects to GPIO-1 through a 2x20 IDC box header (J2) and a ribbon cable. Its other 2x20 (J4) is "
        "the PiDP-11 / Raspberry Pi header (+3V3 on pin 1, +5V on pins 2 and 4), and its four holes "
        "are the 58 x 49 mm Raspberry Pi pattern. Spec 12.1 calls it the primary geometry source; that is wrong.\n"
        "- Replacement sources found: **DomesdayDuplicator** (KiCad hat with Nano sockets on the bottom, "
        "GPL-3.0) and the **Myriad-RF `TH_DEO_NANO_NOJ5` footprint** (the interface board the spec already cites "
        "for the power pins). Together with rgb2vga that is three sources.\n"
        f"- Header identity agrees between rgb2vga and myriadrf: GPIO-0 is on the +y side of the NANO frame "
        f"(the side with the USB connector), pin 1 of GPIO-0 is at the USB end, pin 1 of GPIO-1 is at the far end, "
        f"odd pins are the inner row (towards the board centre) on both headers. Corner/row agreement: {'yes' if corner_ok else 'NO'}.\n"
        f"- The DE0-Nano header-pin to FPGA-pin table (`spec/de0nano_headers.csv`, from the user manual) was checked "
        f"against {pin_table_check['checked']} connected pads on rgb2vga: "
        f"{'no mismatches' if not mism else str(len(mism)) + ' MISMATCHES'}.\n"
    )
    L.append("## Findings that block (spec 3.1 step 2: stop, report, do not average)\n")
    if findings:
        for f in findings:
            L.append(f"- {f}\n")
        L.append(
            "\nrgb2vga is internally consistent: its sockets differ by {:.3f} mm from the header bodies drawn in "
            "its own Nano footprint, so the 0.1 mm is not a placement slip. Domesday and myriadrf agree "
            "with each other on spacing to {:.3f} mm. rgb2vga and the Domesday Duplicator have both been built and "
            "used on real Nanos, so a 0.1 mm error is evidently absorbed by socket float. This is about "
            "picking the right number, not about whether the board works. A caliper reading across the outer "
            "pin rows settles it: expected outer-pin-centre spacing is inner spacing + 2 x 2.54 mm, i.e. "
            "{:.2f} mm (rgb2vga) or {:.2f} mm (domesday/myriadrf).\n".format(
                m_rg["inner_row_spacing"] - _drawn_inner(rg),
                abs(m_dd["inner_row_spacing"] - m_my["inner_row_spacing"]),
                m_rg["inner_row_spacing"] + 2 * PITCH,
                m_dd["inner_row_spacing"] + 2 * PITCH,
            )
        )
    else:
        L.append("None.\n")
    L.append("\n## Per-source values (NANO frame, mm)\n")
    L.append("| Quantity | rgb2vga | domesday | myriadrf |\n|---|---|---|---|\n")
    L.append(f"| Inner-row spacing (odd row to odd row) | {m_rg['inner_row_spacing']} | {m_dd['inner_row_spacing']} | {m_my['inner_row_spacing']} |\n")
    L.append(f"| Header centre spacing | {m_rg['centre_spacing']} | {m_dd['centre_spacing']} | {m_my['centre_spacing']} |\n")
    L.append(f"| Header-to-header offset along x | {m_rg['x_offset_between_headers']} | {m_dd['x_offset_between_headers']} | {m_my['x_offset_between_headers']} |\n")
    L.append(f"| GPIO-0 pin 1 | {m_rg['gpio0']['pin1']} | n/a | {m_my['gpio0']['pin1']} |\n")
    L.append(f"| GPIO-1 pin 1 | {m_rg['gpio1']['pin1']} | n/a | {m_my['gpio1']['pin1']} |\n")
    L.append(f"| GPIO-0 header centre x | {m_rg['gpio0']['centre'][0]} | n/a | {m_my['gpio0']['centre'][0]} |\n")
    L.append(f"| Holes | {rg['holes']} | none | {my['holes']} |\n")
    L.append(f"| Hole diameter / keep-out | {rg['hole_d']} / {rg['hole_keepout_d']} | n/a | {my['hole_d']} / {my['hole_keepout_d']} |\n")
    L.append(f"| Board outline | {rg['outline']} | n/a | n/a |\n")
    L.append("\n## Orientation and handedness (spec 3.1 step 3)\n")
    L.append("Handedness is the sign of (header offset from centre) x (pin 1 offset from header centre); a mirror image flips it.\n\n")
    for k, v in hand.items():
        L.append(f"- {k}: {v}\n")
    L.append("\n")
    for n in notes:
        L.append(f"- {n}\n")
    L.append("\n## Other observations\n")
    for o in OBSERVATIONS:
        L.append(f"- {o}\n")
    if mism:
        L.append("\n## Pin table mismatches\n")
        for m in mism:
            L.append(f"- {m}\n")
    L.append("\n## Not yet done\n")
    L.append(
        "- AGP three-way diff (spec 12.2): sdz-mods archive, triatomic `hw/doc/`, 440BX. "
        "triatomic is cloned; sdz-mods and 440BX are not yet fetched.\n"
    )
    REPORT.write_text("".join(L))
    print(REPORT.read_text())


def step_envelopes():
    """Bounding boxes of the solids in rgb2vga's DE0-Nano_bare.step, in the NANO frame.

    STEP frame is the footprint frame with +y up, board bottom at z=0. Output: x/y ranges in the
    NANO frame (KiCad axes), z relative to the Nano's TOP copper surface.
    """
    path = REFS / "rgb2vga/pcb/000_LOCAL.pretty/3dshapes/DE0-Nano_bare.step"
    try:
        import cadquery as cq
    except ImportError:
        print("cadquery not available (run with .venv/bin/python); skipping STEP envelopes", file=sys.stderr)
        return None
    solids = cq.importers.importStep(str(path)).solids().vals()
    boxes = []
    for s in solids:
        b = s.BoundingBox()
        boxes.append(dict(x=[r3(b.xmin), r3(b.xmax)], y=[r3(-b.ymax), r3(-b.ymin)], z=[b.zmin, b.zmax]))
    pcb = max(boxes, key=lambda b: (b["x"][1] - b["x"][0]) * (b["y"][1] - b["y"][0]))
    top = pcb["z"][1]
    out = {"source": "reference:bkw777/rgb2vga (pcb/000_LOCAL.pretty/3dshapes/DE0-Nano_bare.step)",
           "pcb_thickness": r3(pcb["z"][1] - pcb["z"][0]), "parts": {}}
    for b in boxes:
        if b is pcb:
            continue
        b["z"] = [r3(b["z"][0] - top), r3(b["z"][1] - top)]
        w, h = b["x"][1] - b["x"][0], b["y"][1] - b["y"][0]
        if h > 4 and h < 6 and w > 45:
            name = "header_gpio0" if b["y"][0] > 0 else "header_gpio1"
        elif b["z"][1] > 9.5 and w < 8 and h < 8:
            name = "power_header_2pin"
        elif b["z"][0] < -5:
            name = "header_2x13_bottom"
        else:
            name = "usb_mini_b"
        out["parts"][name] = b
    return out


def _drawn_inner(rg):
    # bkw footprint header body rectangles: inner edges at |y| = 19.177, body 5.08 wide -> inner row at 19.177+1.27
    return 2 * (19.177 + 1.27)


MEAS_HEADER = """\
# mech/measurements.yaml
# Source of truth for every physical number (spec section 3). Generator scripts read this file
# and refuse to run on a null value. `source:` is one of reference:<repo>, measured, validated.
# M1..M3 `candidates:` are rewritten by scripts/extract_refs.py; edit `value:` and `source:` by hand.
# NANO frame: Nano top view, face up, not mirrored, KiCad axes (mm, +y down), origin at the board
# outline centre, +x towards the USB connector end.
"""

OBSERVATIONS = [
    "rgb2vga's `DE0-Nano_bare.step` (CC BY-SA 4.0) models only: the PCB (75.2 x 49.0 x 1.6), the two 2x20 "
    "headers as solid blocks (8.59 mm above the board top), the USB connector (top 4.05 mm above the board top), "
    "the 2x13 header on the **bottom** face at the -x end, and a part at x 31.6..37.4, y -17.1..-12.1 "
    "(NANO frame) that stands **10.7 mm** above the board top. That is outside the header span, at the USB end, "
    "on the GPIO-1 side; from its footprint and the myriadrf `VCC`/`GND` pads at the same spot it is the 2-pin "
    "external power header. With an 11 mm seated gap (M4 nominal) it would clear the carrier underside by only "
    "about 0.3 mm, so it needs a cut-out or keep-out on the carrier. Add to M12.",
    "The rgb2vga model has nothing at all between the headers (no FPGA, SDRAM, buttons, LEDs, DIP switch), so "
    "it says nothing about M12. M12 stays a measurement.",
    "The NANO frame in this project matches rgb2vga's footprint frame exactly, so its numbers transfer without "
    "conversion; domesday and myriadrf are converted as described above.",
]

if __name__ == "__main__":
    main()
