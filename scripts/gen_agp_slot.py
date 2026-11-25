#!/usr/bin/env python3
"""Generate the AGP slot footprint (spec 7.1) and a 3D model of the card tab passing through it.

Reads mech/measurements.yaml (M5 card thickness, M6 finger geometry, M7 row parity, slot_pullback) and
spec/agp_pins.csv. Refuses to run while M5..M7 have no `value` unless --provisional <candidate> is given;
then the output is named AGP_Slot_PROVISIONAL, says which candidate it came from, and is labelled.

Frame
  * Footprint origin = datum W of the AGP card drawings: the centre line of the 3.3 V key notch, which
    sits between pins 21 and 26. Pin n is at x = (n - 23.5) * pitch, so pin 1 (bracket end) is at -x.
  * Side A pads are at -y, side B pads at +y. This is the only handedness the card allows when it stands
    up through the carrier with its edge pointing down: looking at side B (the component side) with the
    edge down, pin 1 is on the left (AGP 1.0 Fig 5-1, AGP 2.0 draft Fig 5-2). Rotate the footprint, never
    mirror it.
  * F.Cu pads meet the card's upper finger row (far from the card edge), B.Cu pads the lower row.
    Which parity is in the upper row is M7, per side.

Slot (spec 7.1): one routed slot on Edge.Cuts, width M5 + 0.30, length tab + 0.5, full-radius ends. By
default the slot also covers the AGP 2.0 retention extension past pin 66 (some cards have it, M9);
pass --no-retention-ext for a card without it.

Outputs
  kicad/lib/geforce2llm.pretty/AGP_Slot[_PROVISIONAL].kicad_mod
  kicad/lib/3dmodels/AGP_Card_Tab.step   card tab, fingers and notches, positioned so the carrier
                                         mid-plane sits on M6 row_boundary (spec 7.1 last paragraph)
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
MODELS = ROOT / "kicad" / "lib" / "3dmodels"

CARRIER_T = 1.6           # spec 2: 1.6 mm FR4
PAD_LEN = 2.8             # spec 7.1 nominal, long axis perpendicular to the slot
SLOT_CLEAR = 0.30         # spec 7.1: slot width = M5 + 0.30
SLOT_EXTRA = 0.5          # spec 7.1: slot length = tab length + 0.5
MASK_MARGIN = 0.025       # spec 7.1: mask opening = pad + 0.05
MIN_ROW_GAP = 0.6         # spec 7.1: gap between pads in a row
CARD_BODY_STEP = 9.52     # AGP 2.0 draft Fig 5-1: card lower edge either side of the tab, above the tab edge
CARD_MODEL_TOP = 25.0     # how much of the card to model above the tab edge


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


def rect(x1, y1, x2, y2, layer, w=0.1):
    return (f'\t(fp_rect (start {x1:.4f} {y1:.4f}) (end {x2:.4f} {y2:.4f}) (stroke (width {w}) (type solid)) '
            f'(fill no) (layer "{layer}") (uuid "{u()}"))\n')


def arc(sx, sy, mx, my, ex, ey, layer, w=0.1):
    return (f'\t(fp_arc (start {sx:.4f} {sy:.4f}) (mid {mx:.4f} {my:.4f}) (end {ex:.4f} {ey:.4f}) '
            f'(stroke (width {w}) (type solid)) (layer "{layer}") (uuid "{u()}"))\n')


def text(t, x, y, layer, size=1.0, mirror=False):
    j = " (justify mirror)" if mirror else ""
    return (f'\t(fp_text user "{t}" (at {x:.4f} {y:.4f}) (layer "{layer}") (uuid "{u()}")\n'
            f'\t\t(effects (font (size {size} {size}) (thickness {size * 0.15:.3f})){j}))\n')


def resolve(meas, key, provisional):
    e = meas.get(key) or {}
    if e.get("value") is not None:
        return e["value"], f"{key}: {e.get('source')}"
    if not provisional:
        return None, None
    c = (e.get("candidates") or {}).get(provisional)
    if c is None:
        die(f"{key} has no candidate {provisional!r}; available: {list((e.get('candidates') or {}))}")
    return c, f"{key}: PROVISIONAL {c.get('source', provisional)}"


def params(provisional, retention_ext):
    meas = yaml.safe_load(MEAS.read_text())
    got = {k: resolve(meas, k, provisional) for k in ("M5", "M6", "M7")}
    missing = [k for k, (v, _) in got.items() if v is None]
    if missing:
        die(f"{', '.join(missing)} have no value. Measure them (spec 3.2) or pass --provisional <candidate> "
            f"(e.g. agp_spec) for a labelled draft.")
    m5, m6, m7 = (got[k][0] for k in ("M5", "M6", "M7"))
    p = dict(card_t=m5["thickness"] if isinstance(m5, dict) else m5,
             card_t_max=(m5["thickness"] + m5.get("tol_plus", 0)) if isinstance(m5, dict) else m5,
             pitch=m6["pitch"], finger_w=m6["finger_w"], stem_w=m6["stem_w"],
             lower_row=m6["lower_row"], upper_row=m6["upper_row"], row_boundary=m6["row_boundary"],
             tab_x=m6["tab_x"], keys=[m6["key_33v_x"], m6["key_15v_x"]], key_w=m6["key_w"],
             key_depth=m6["key_depth"], ext=m6.get("retention_ext_x") if retention_ext else None,
             upper_parity={"A": m7["A"], "B": m7["B"]},
             sources=[s for _, s in got.values()], provisional=any("PROVISIONAL" in s for _, s in got.values()))
    sp = meas.get("slot_pullback") or {}
    p["pullback"] = sp.get("value") if sp.get("value") is not None else sp.get("default", 0.2)
    p["pullback_src"] = "set" if sp.get("value") is not None else "default, fab minimum not confirmed"
    return p


def x_of(p, n):
    return (n - 23.5) * p["pitch"]


def is_upper(p, side, n):
    return ("odd" if n % 2 else "even") == p["upper_parity"][side]


def build_footprint(p, name):
    rows = list(csv.DictReader(open(ROOT / "spec/agp_pins.csv")))
    row_pitch = 2 * p["pitch"]
    pad_w = min(p["finger_w"] + 0.3, row_pitch - MIN_ROW_GAP)
    w = p["card_t"] + SLOT_CLEAR
    r = w / 2
    x_lo = p["tab_x"][0] - SLOT_EXTRA / 2
    x_hi = (p["ext"][1] if p["ext"] else p["tab_x"][1]) + SLOT_EXTRA / 2
    L = x_hi - x_lo
    pad_cy = r + p["pullback"] + PAD_LEN / 2

    s = [f'(footprint "{name}"\n\t(version 20241229)\n\t(generator "gen_agp_slot")\n\t(layer "F.Cu")\n']
    desc = (f"AGP card edge soldered into a routed slot (spec 7.1). Origin = datum W (3.3 V key centre). "
            f"Slot {w:.2f} x {L:.2f} mm{' incl. retention extension' if p['ext'] else ''}. "
            f"Pads {pad_w:.2f} x {PAD_LEN} mm, pullback {p['pullback']} mm ({p['pullback_src']}). "
            f"F.Cu = upper finger row: A {p['upper_parity']['A']}, B {p['upper_parity']['B']}. "
            f"Rotate only, never mirror. Sources: " + "; ".join(p["sources"]))
    s.append(f'\t(descr "{desc}")\n\t(tags "AGP card edge slot")\n')
    s.append(f'\t(property "Reference" "J" (at {x_lo - 3:.3f} 0 90) (layer "F.SilkS") (uuid "{u()}")\n'
             f'\t\t(effects (font (size 1 1) (thickness 0.15))))\n')
    s.append(f'\t(property "Value" "{name}" (at {(x_lo + x_hi) / 2:.3f} {pad_cy + 5.5:.3f} 0) (layer "F.Fab") '
             f'(uuid "{u()}")\n\t\t(effects (font (size 1 1) (thickness 0.15))))\n')
    s.append('\t(attr smd)\n')
    # routed slot: stadium on Edge.Cuts
    x0, x1 = x_lo + r, x_hi - r
    s.append(line(x0, -r, x1, -r, "Edge.Cuts", 0.05))
    s.append(line(x0, r, x1, r, "Edge.Cuts", 0.05))
    s.append(arc(x1, -r, x1 + r, 0, x1, r, "Edge.Cuts", 0.05))
    s.append(arc(x0, r, x0 - r, 0, x0, -r, "Edge.Cuts", 0.05))
    # card section on Fab: nominal thickness, tab extent, key notches
    t2 = p["card_t"] / 2
    segs = [p["tab_x"]] + ([p["ext"]] if p["ext"] else [])
    for a, b in segs:
        s.append(rect(a, -t2, b, t2, "F.Fab", 0.05))
    for k in p["keys"]:
        s.append(line(k, -t2 - 1, k, t2 + 1, "F.Fab", 0.05))
    s.append(text("W", p["keys"][0], -t2 - 1.6, "F.Fab", 0.7))
    # courtyard
    cy = pad_cy + PAD_LEN / 2 + 0.5
    for lay in ("F.CrtYd", "B.CrtYd"):
        s.append(rect(x_lo - 0.5, -cy, x_hi + 0.5, cy, lay, 0.05))
    # silk: side labels, pin 1 marker at the bracket end, pin numbers at 1, 21, 26, 41, 46, 66
    sy = pad_cy + PAD_LEN / 2 + 1.2
    for lay, mir in (("F.SilkS", False), ("B.SilkS", True)):
        s.append(text("A", x_lo - 1.0, -pad_cy, lay, 1.2, mir))
        s.append(text("B", x_lo - 1.0, pad_cy, lay, 1.2, mir))
        px = x_of(p, 1)
        s.append(line(px - 0.6, -sy - 0.9, px, -sy + 0.1, lay, 0.15))
        s.append(line(px + 0.6, -sy - 0.9, px, -sy + 0.1, lay, 0.15))
    for n in (1, 21, 26, 41, 46, 66):
        if n != 1:
            s.append(text(str(n), x_of(p, n), -sy - 0.4, "F.SilkS", 0.8))
        s.append(text(str(n), x_of(p, n), sy + 0.4, "F.SilkS", 0.8))
    if p["provisional"]:
        s.append(text("PROVISIONAL", (x_lo + x_hi) / 2, sy + 2.2, "F.SilkS", 1.2))
    # pads
    for row in rows:
        side, n = row["side"], int(row["pin"])
        lay = '"F.Cu" "F.Mask"' if is_upper(p, side, n) else '"B.Cu" "B.Mask"'
        y = -pad_cy if side == "A" else pad_cy
        s.append(f'\t(pad "{row["pad"]}" smd rect (at {x_of(p, n):.4f} {y:.4f}) (size {pad_w:.4f} {PAD_LEN:.4f}) '
                 f'(layers {lay}) (solder_mask_margin {MASK_MARGIN}) (uuid "{u()}"))\n')
    # card tab model: STEP frame = footprint frame with y flipped, z = 0 at the carrier top
    s.append('\t(model "${KIPRJMOD}/lib/3dmodels/AGP_Card_Tab.step"\n'
             '\t\t(offset (xyz 0 0 0)) (scale (xyz 1 1 1)) (rotate (xyz 0 0 0)))\n')
    s.append(")\n")
    PRETTY.mkdir(parents=True, exist_ok=True)
    path = PRETTY / f"{name}.kicad_mod"
    path.write_text("".join(s))
    return path, dict(slot_w=w, slot_l=L, pad_w=pad_w, row_gap=row_pitch - pad_w,
                      clearance_per_side_at_max_card=(w - p["card_t_max"]) / 2, pads=len(rows))


def build_card_step(p):
    """Card tab, notches and fingers. Card edge at z = -(CARRIER_T/2 + row_boundary)."""
    import cadquery as cq
    z0 = -(CARRIER_T / 2 + p["row_boundary"])
    t = p["card_t"]
    segs = [p["tab_x"]] + ([p["ext"]] if p["ext"] else [])
    x_min, x_max = p["tab_x"][0] - 12, max(b for _, b in segs) + 12
    card = cq.Workplane("XY").box(x_max - x_min, t, CARD_MODEL_TOP - CARD_BODY_STEP, centered=False) \
        .translate((x_min, -t / 2, z0 + CARD_BODY_STEP))
    for a, b in segs:
        card = card.union(cq.Workplane("XY").box(b - a, t, CARD_BODY_STEP + 0.01, centered=False)
                          .translate((a, -t / 2, z0)))
    kw, kd = p["key_w"], p["key_depth"]
    for k in p["keys"]:
        notch = cq.Workplane("XY").box(kw, t + 2, kd - kw / 2, centered=(True, True, False)).translate((k, 0, z0 - 0.01))
        notch = notch.union(cq.Workplane("XZ").circle(kw / 2).extrude(t + 2, both=True)
                            .translate((k, 0, z0 + kd - kw / 2)))
        card = card.cut(notch)
    parts = [("card", card, (0.05, 0.30, 0.10))]
    lo, hi = p["lower_row"], p["upper_row"]
    top = hi[1]
    fingers = None
    for side, ysign in (("A", 1), ("B", -1)):  # STEP +y = footprint -y = side A
        for n in [n for n in range(1, 67) if not (22 <= n <= 25 or 42 <= n <= 45)]:
            x = x_of(p, n)
            wide = hi if is_upper(p, side, n) else lo
            th = 0.05
            yb = ysign * (t / 2) - (th if ysign < 0 else 0)
            f = cq.Workplane("XY").box(p["finger_w"], th, wide[1] - wide[0], centered=(True, False, False)) \
                .translate((x, yb, z0 + wide[0]))
            f = f.union(cq.Workplane("XY").box(p["stem_w"], th, top - lo[0], centered=(True, False, False))
                        .translate((x, yb, z0 + lo[0])))
            fingers = f if fingers is None else fingers.union(f)
    parts.append(("fingers", fingers, (0.85, 0.65, 0.15)))
    assy = cq.Assembly()
    for nm, wp, col in parts:
        assy.add(wp, name=nm, color=cq.Color(*col))
    MODELS.mkdir(parents=True, exist_ok=True)
    path = MODELS / "AGP_Card_Tab.step"
    assy.save(str(path), exportType="STEP")
    return path


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--provisional", metavar="CANDIDATE", help="use this M5..M7 candidate (e.g. agp_spec)")
    ap.add_argument("--no-retention-ext", action="store_true", help="card has no AGP 2.0 retention extension")
    ap.add_argument("--no-step", action="store_true", help="skip the 3D model (needs cadquery)")
    a = ap.parse_args()
    p = params(a.provisional, not a.no_retention_ext)
    name = "AGP_Slot_PROVISIONAL" if p["provisional"] else "AGP_Slot"
    path, info = build_footprint(p, name)
    print(f"wrote {path.relative_to(ROOT)}: " + ", ".join(f"{k}={v:.2f}" if isinstance(v, float) else f"{k}={v}"
                                                         for k, v in info.items()))
    if info["clearance_per_side_at_max_card"] < 0.05:
        print(f"WARNING: a max-thickness card ({p['card_t_max']:.2f} mm) leaves "
              f"{info['clearance_per_side_at_max_card']:.3f} mm per side in the slot; measure M5")
    if not a.no_step:
        print("wrote", build_card_step(p).relative_to(ROOT))


if __name__ == "__main__":
    main()
