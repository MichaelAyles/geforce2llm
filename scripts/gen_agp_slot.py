#!/usr/bin/env python3
"""Generate the AGP slot footprint (spec 7.1) from mech/measurements.yaml and spec/agp_pins.csv.

Refuses to run while M5/M6/M7 have no `value` unless --provisional is given. In that case it uses
the nominal numbers below (spec 3.2 table), names the output AGP_Slot_PROVISIONAL and labels it.

Conventions
  * Origin = slot centre. Slot runs along x; pin 1 (bracket end) is at -x. Side A is -y, side B +y.
  * Pin n of a side sits at x = (n - 33.5) * pitch, so 1..66 straddle the origin.
  * Each side has two rows, one on F.Cu and one on B.Cu, 2.0 mm pitch each and offset 1.0 mm.
    Which parity is on F.Cu is M7 (ROW_PARITY below, per side).
  * SMD pads, no paste, mask = pad + 0.05 mm, inner edge pulled back `slot_pullback` from the slot.
  * Pads only for the pads that exist in agp_pins.csv (22..25 and 42..45 are key notches).
"""
import argparse
import csv
import pathlib
import sys
import uuid

import yaml

ROOT = pathlib.Path(__file__).resolve().parents[1]
MEAS = ROOT / "mech" / "measurements.yaml"
PRETTY = ROOT / "kicad" / "lib" / "geforce2llm.pretty"

# Nominal values, used only with --provisional (spec 3.2 table, 7.1)
NOMINAL = dict(
    card_t=1.57,          # M5
    pitch=1.0,            # M6: 1.0 mm overall, 2.0 mm within a row
    finger_w=1.0,         # M6 guess: gives the spec's 1.3 mm nominal pad width after +0.3
    tab_margin=1.5,       # M6 guess: tab end to outermost finger centre
    row_parity={"A": "odd", "B": "odd"},  # M7: which pin parity is on F.Cu
)
PAD_LEN = 2.8
SLOT_CLEAR = 0.30         # spec 7.1: slot width = M5 + 0.30
SLOT_EXTRA = 0.5          # spec 7.1: slot length = tab length + 0.5
MASK_MARGIN = 0.025       # mask opening = pad + 0.05 overall
MIN_ROW_GAP = 0.6


def die(msg):
    print(f"gen_agp_slot: {msg}", file=sys.stderr)
    sys.exit(2)


_n = [0]


def u():
    _n[0] += 1
    return str(uuid.uuid5(uuid.NAMESPACE_URL, f"geforce2llm/agp_slot/{_n[0]}"))


def line(x1, y1, x2, y2, layer, w=0.1):
    return (f'\t(fp_line (start {x1:.4f} {y1:.4f}) (end {x2:.4f} {y2:.4f}) '
            f'(stroke (width {w}) (type solid)) (layer "{layer}") (uuid "{u()}"))\n')


def arc(sx, sy, mx, my, ex, ey, layer, w=0.1):
    return (f'\t(fp_arc (start {sx:.4f} {sy:.4f}) (mid {mx:.4f} {my:.4f}) (end {ex:.4f} {ey:.4f}) '
            f'(stroke (width {w}) (type solid)) (layer "{layer}") (uuid "{u()}"))\n')


def text(t, x, y, layer, size=1.0, mirror=False):
    j = " (justify mirror)" if mirror else ""
    return (f'\t(fp_text user "{t}" (at {x:.4f} {y:.4f}) (layer "{layer}") (uuid "{u()}")\n'
            f'\t\t(effects (font (size {size} {size}) (thickness {size * 0.15:.3f})){j}))\n')


def params(provisional):
    meas = yaml.safe_load(MEAS.read_text())
    missing = [k for k in ("M5", "M6", "M7") if (meas.get(k) or {}).get("value") is None]
    if missing and not provisional:
        die(f"{', '.join(missing)} have no value. Measure them (spec 3.2) or pass --provisional for a labelled draft.")
    p = dict(NOMINAL)
    if not missing:
        m6 = meas["M6"]["value"]
        p.update(card_t=meas["M5"]["value"], pitch=m6["pitch"], finger_w=m6["finger_w"],
                 tab_margin=m6["tab_margin"], row_parity=meas["M7"]["value"])
    sp = meas.get("slot_pullback") or {}
    p["pullback"] = sp.get("value") if sp.get("value") is not None else sp.get("default", 0.2)
    p["pullback_src"] = "measured/fab" if sp.get("value") is not None else "default (fab not confirmed)"
    return p, missing


def build(p, name, provisional):
    rows = list(csv.DictReader(open(ROOT / "spec/agp_pins.csv")))
    pitch, row_pitch = p["pitch"], 2 * p["pitch"]
    pad_w = min(p["finger_w"] + 0.3, row_pitch - MIN_ROW_GAP)
    w = p["card_t"] + SLOT_CLEAR
    r = w / 2
    L = 65 * pitch + 2 * p["tab_margin"] + SLOT_EXTRA
    pad_cy = r + p["pullback"] + PAD_LEN / 2
    x_of = lambda n: (n - 33.5) * pitch  # noqa: E731

    s = [f'(footprint "{name}"\n\t(version 20241229)\n\t(generator "gen_agp_slot")\n\t(layer "F.Cu")\n']
    desc = (f"AGP card edge soldered into a routed slot (spec 7.1). Slot {w:.2f} x {L:.2f} mm. "
            f"Pads {pad_w:.2f} x {PAD_LEN} mm, pullback {p['pullback']} mm ({p['pullback_src']}). "
            f"Row parity on F.Cu: A={p['row_parity']['A']}, B={p['row_parity']['B']}. "
            + ("PROVISIONAL: nominal M5/M6/M7, not measured." if provisional else "From measurements.yaml."))
    s.append(f'\t(descr "{desc}")\n\t(tags "AGP card edge slot")\n')
    s.append(f'\t(property "Reference" "J" (at 0 {-pad_cy - 4:.3f} 0) (layer "F.SilkS") (uuid "{u()}")\n'
             f'\t\t(effects (font (size 1 1) (thickness 0.15))))\n')
    s.append(f'\t(property "Value" "{name}" (at 0 {pad_cy + 4:.3f} 0) (layer "F.Fab") (uuid "{u()}")\n'
             f'\t\t(effects (font (size 1 1) (thickness 0.15))))\n')
    s.append('\t(attr smd)\n')
    # routed slot: stadium on Edge.Cuts
    x0, x1 = -L / 2 + r, L / 2 - r
    s.append(line(x0, -r, x1, -r, "Edge.Cuts", 0.05))
    s.append(line(x0, r, x1, r, "Edge.Cuts", 0.05))
    s.append(arc(x1, -r, x1 + r, 0, x1, r, "Edge.Cuts", 0.05))
    s.append(arc(x0, r, x0 - r, 0, x0, -r, "Edge.Cuts", 0.05))
    # courtyard and fab
    cy = pad_cy + PAD_LEN / 2 + 0.5
    cx = L / 2 + 0.5
    for lay in ("F.CrtYd", "B.CrtYd"):
        s.append(f'\t(fp_rect (start {-cx:.4f} {-cy:.4f}) (end {cx:.4f} {cy:.4f}) (stroke (width 0.05) (type solid)) '
                 f'(fill no) (layer "{lay}") (uuid "{u()}"))\n')
    # silk: side labels, pin 1 marker at the bracket end, pin numbers
    sy = pad_cy + PAD_LEN / 2 + 1.2
    s.append(text("A", -L / 2 - 1.5, -pad_cy, "F.SilkS", 1.2))
    s.append(text("B", -L / 2 - 1.5, pad_cy, "F.SilkS", 1.2))
    s.append(text("A", -L / 2 - 1.5, -pad_cy, "B.SilkS", 1.2, mirror=True))
    s.append(text("B", -L / 2 - 1.5, pad_cy, "B.SilkS", 1.2, mirror=True))
    px = x_of(1)
    for lay in ("F.SilkS", "B.SilkS"):
        s.append(line(px - 0.6, -sy - 0.9, px, -sy + 0.1, lay, 0.15))
        s.append(line(px + 0.6, -sy - 0.9, px, -sy + 0.1, lay, 0.15))
    for n in (1, 21, 26, 41, 46, 66):
        if n != 1:  # pin 1 on side A has the marker instead
            s.append(text(str(n), x_of(n), -sy - 0.4, "F.SilkS", 0.8))
        s.append(text(str(n), x_of(n), sy + 0.4, "F.SilkS", 0.8))
    if provisional:
        s.append(text("PROVISIONAL", 0, sy + 2.0, "F.SilkS", 1.2))
        s.append(text("PROVISIONAL slot: nominal M5/M6/M7", 0, 0, "F.Fab", 0.8))
    # pads
    for row in rows:
        side, n = row["side"], int(row["pin"])
        par = "odd" if n % 2 else "even"
        top = par == p["row_parity"][side]
        lay = '"F.Cu" "F.Mask"' if top else '"B.Cu" "B.Mask"'
        y = -pad_cy if side == "A" else pad_cy
        s.append(f'\t(pad "{row["pad"]}" smd rect (at {x_of(n):.4f} {y:.4f}) (size {pad_w:.4f} {PAD_LEN:.4f}) '
                 f'(layers {lay}) (solder_mask_margin {MASK_MARGIN}) (uuid "{u()}"))\n')
    s.append(")\n")
    PRETTY.mkdir(parents=True, exist_ok=True)
    path = PRETTY / f"{name}.kicad_mod"
    path.write_text("".join(s))
    return path, dict(slot_w=w, slot_l=L, pad_w=pad_w, row_gap=row_pitch - pad_w, pads=len(rows))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--provisional", action="store_true", help="use nominal M5/M6/M7 and label the output")
    a = ap.parse_args()
    p, missing = params(a.provisional)
    prov = bool(missing)
    name = "AGP_Slot_PROVISIONAL" if prov else "AGP_Slot"
    path, info = build(p, name, prov)
    print(f"wrote {path.relative_to(ROOT)}: " + ", ".join(f"{k}={v:.2f}" if isinstance(v, float) else f"{k}={v}"
                                                         for k, v in info.items()))


if __name__ == "__main__":
    main()
