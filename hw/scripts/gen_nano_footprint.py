#!/usr/bin/env python3
"""Generate the DE0-Nano carrier footprint, the Nano 3D model and the 1:1 check drawing.

Reads mech/measurements.yaml only. Refuses to run while M1..M3 have no `value`
unless --provisional <candidate> is given, in which case every output is
labelled PROVISIONAL and names the candidate it came from.

Outputs
  kicad/lib/geforce2llm.pretty/DE0-Nano_Carrier[_PROVISIONAL].kicad_mod
  kicad/lib/3dmodels/DE0-Nano.step                 Nano alone, NANO frame, Nano top copper at z=0
  kicad/lib/3dmodels/DE0-Nano_Carrier_Assy.step    2 sockets + Nano hanging under the carrier;
                                                   carrier top at z=0, so the footprint uses it with
                                                   zero offset and zero rotation
  mech/nano_check.pdf                              1:1 overlay drawing (spec 3.1 step 4)

Footprint conventions (spec 2.2, 6)
  * Placed on the carrier FRONT, never flipped. Geometry is the Nano top view, not mirrored.
  * Pads are through-hole; socket bodies, courtyard and Nano outline are on B.* layers because
    they hang below the carrier.
  * Pad names: <header>_<pin>, header 0 = GPIO-0 (Terasic JP1), 1 = GPIO-1 (JP2). 0_1 .. 1_40.
  * Footprint origin = Nano board centre, axes = NANO frame (+x towards the USB end).
"""
import argparse
import math
import pathlib
import sys
import uuid

import yaml

ROOT = pathlib.Path(__file__).resolve().parents[1]
MEAS = ROOT / "mech" / "measurements.yaml"
PRETTY = ROOT / "kicad" / "lib" / "geforce2llm.pretty"
MODELS = ROOT / "kicad" / "lib" / "3dmodels"

# Design choices (not measurements of the Nano). Each one cites the spec or is a part choice.
PITCH = 2.54                 # 0.1" header, by definition of the part
CARRIER_T = 1.6              # spec 2: 1.6 mm FR4
SOCKET_BODY_H = 8.5          # spec 6: standard 8.5 mm body socket
PAD_D, DRILL = 1.7, 1.0      # standard 2.54 mm socket land
STANDOFF_DRILL = 3.2         # M3 clearance on the carrier (spec 2.5)
SOCKET_W = 2 * PITCH
SOCKET_L = 20 * PITCH


def die(msg):
    print(f"gen_nano_footprint: {msg}", file=sys.stderr)
    sys.exit(2)


def resolve(meas, key, provisional):
    e = meas.get(key) or {}
    if e.get("value") is not None:
        return e["value"], e.get("source")
    if not provisional:
        die(f"{key} has no value (source {e.get('source')!r}). References "
            f"{'agree' if e.get('references_agree') else 'DISAGREE'}; see refs/REPORT.md. "
            f"Fill {key}.value, or pass --provisional <candidate> for a labelled draft.")
    c = (e.get("candidates") or {}).get(provisional)
    if c is None:
        die(f"{key} has no candidate {provisional!r}; available: {list((e.get('candidates') or {}))}")
    return c, f"PROVISIONAL reference:{provisional}"


def geometry(meas, provisional):
    m1, s1 = resolve(meas, "M1", provisional)
    m2, s2 = resolve(meas, "M2", provisional)
    m3, s3 = resolve(meas, "M3", provisional)
    for k in ("gpio0_pin1", "gpio1_pin1", "gpio0_pin_direction", "gpio1_pin_direction"):
        if k not in m2:
            die(f"M2 is missing {k}")
    for k in ("holes", "hole_d", "outline"):
        if k not in m3:
            die(f"M3 is missing {k}")
    # consistency: M1 spacing vs M2 pin-1 rows (odd row inner)
    spacing = abs(m2["gpio0_pin1"][1] - m2["gpio1_pin1"][1])
    if abs(spacing - m1["inner_row_spacing"]) > 0.01:
        die(f"M1 inner_row_spacing {m1['inner_row_spacing']} disagrees with M2 pin-1 rows ({spacing:.3f})")
    if m1.get("gpio0_side") != ("+y" if m2["gpio0_pin1"][1] > 0 else "-y"):
        die("M1 gpio0_side disagrees with M2 gpio0_pin1")
    pins = {}
    for h in (0, 1):
        p1 = m2[f"gpio{h}_pin1"]
        d = 1 if m2[f"gpio{h}_pin_direction"] == "+x" else -1
        outward = 1 if p1[1] > 0 else -1     # odd row is the inner row (M2 candidates: odd_row inner)
        for n in range(1, 41):
            k = (n - 1) // 2
            x = p1[0] + d * k * PITCH
            y = p1[1] + (0 if n % 2 else outward * PITCH)
            pins[(h, n)] = (round(x, 4), round(y, 4))
    env = None
    n3d = (meas.get("nano_3d") or {}).get("candidates") or {}
    if n3d:
        env = n3d.get(provisional) if provisional else next(iter(n3d.values()))
    m4 = meas.get("M4") or {}
    gap, gap_src = m4.get("value"), m4.get("source")
    if gap is None:
        if not provisional:
            die("M4 (seated gap) has no value; needed for the assembly 3D model")
        gap, gap_src = m4.get("nominal"), "PROVISIONAL spec nominal"
    return dict(pins=pins, holes=m3["holes"], hole_d=m3["hole_d"], outline=m3["outline"], env=env,
                gap=gap, sources=dict(M1=s1, M2=s2, M3=s3, M4=gap_src))


# ---------------------------------------------------------------- footprint
def u():
    return str(uuid.uuid5(uuid.NAMESPACE_URL, f"geforce2llm/{u.n}")) if (setattr(u, "n", u.n + 1) or True) else ""
u.n = 0


def fp_line(x1, y1, x2, y2, layer, w=0.1):
    return f'\t(fp_line (start {x1:.4f} {y1:.4f}) (end {x2:.4f} {y2:.4f}) (stroke (width {w}) (type solid)) (layer "{layer}") (uuid "{u()}"))\n'


def fp_rect(x1, y1, x2, y2, layer, w=0.1):
    return f'\t(fp_rect (start {x1:.4f} {y1:.4f}) (end {x2:.4f} {y2:.4f}) (stroke (width {w}) (type solid)) (fill no) (layer "{layer}") (uuid "{u()}"))\n'


def fp_circle(x, y, d, layer, w=0.1):
    return f'\t(fp_circle (center {x:.4f} {y:.4f}) (end {x + d / 2:.4f} {y:.4f}) (stroke (width {w}) (type solid)) (fill no) (layer "{layer}") (uuid "{u()}"))\n'


def fp_text(txt, x, y, layer, size=1.0, mirror=False):
    j = " (justify mirror)" if mirror else ""
    return (f'\t(fp_text user "{txt}" (at {x:.4f} {y:.4f}) (layer "{layer}") (uuid "{u()}")\n'
            f'\t\t(effects (font (size {size} {size}) (thickness {size * 0.15:.3f})){j}))\n')


def header_box(pins, h):
    xs = [pins[(h, n)][0] for n in range(1, 41)]
    ys = [pins[(h, n)][1] for n in range(1, 41)]
    return min(xs) - PITCH / 2, min(ys) - PITCH / 2, max(xs) + PITCH / 2, max(ys) + PITCH / 2


def write_footprint(g, name, provisional):
    pins = g["pins"]
    W, H = g["outline"]
    s = []
    s.append(f'(footprint "{name}"\n\t(version 20241229)\n\t(generator "gen_nano_footprint")\n\t(layer "F.Cu")\n')
    desc = ("DE0-Nano hanging face up under the carrier on two 2x20 sockets fitted to the carrier bottom. "
            "Top view, not mirrored. Place on F.Cu, never flip. Pads <header>_<pin>: 0=GPIO-0/JP1, 1=GPIO-1/JP2. "
            "Sources: " + ", ".join(f"{k} {v}" for k, v in g["sources"].items()))
    s.append(f'\t(descr "{desc}")\n\t(tags "DE0-Nano Terasic Cyclone IV hat socket")\n')
    s.append(f'\t(property "Reference" "NANO" (at 0 {-H / 2 - 2:.3f} 0) (layer "F.SilkS") (uuid "{u()}")\n'
             f'\t\t(effects (font (size 1 1) (thickness 0.15))))\n')
    s.append(f'\t(property "Value" "{name}" (at 0 {H / 2 + 2:.3f} 0) (layer "F.Fab") (uuid "{u()}")\n'
             f'\t\t(effects (font (size 1 1) (thickness 0.15))))\n')
    s.append('\t(attr through_hole)\n')
    # Nano outline and its keep-out, bottom side
    s.append(fp_rect(-W / 2, -H / 2, W / 2, H / 2, "B.Fab"))
    # No whole-Nano courtyard: the Nano hangs ~11 mm below the carrier (M4), so low parts on B.Cu and the
    # card tab may sit over it (spec 2, 7.5). The courtyards are the sockets and standoffs, which touch.
    s.append(fp_rect(-W / 2, -H / 2, W / 2, H / 2, "Dwgs.User", 0.1))
    s.append(fp_text("DE0-Nano outline (hangs below)", 0, 6.0, "Dwgs.User", 1.0))
    if provisional:
        s.append(fp_text(f"PROVISIONAL geometry from {provisional}: M1-M3 not validated", 0, 0, "F.Fab", 1.2))
        s.append(fp_text("PROVISIONAL", W / 2 - 13.0, 9.0, "F.SilkS", 1.5))   # clear of the slot at y = 0
    # socket bodies (bottom) and silk on both sides
    for h in (0, 1):
        x1, y1, x2, y2 = header_box(pins, h)
        s.append(fp_rect(x1, y1, x2, y2, "B.Fab"))
        s.append(fp_rect(x1, y1, x2, y2, "B.SilkS", 0.12))
        s.append(fp_rect(x1, y1, x2, y2, "F.SilkS", 0.12))
        s.append(fp_rect(x1 - 0.25, y1 - 0.25, x2 + 0.25, y2 + 0.25, "B.CrtYd", 0.05))
        s.append(fp_rect(x1 - 0.25, y1 - 0.25, x2 + 0.25, y2 + 0.25, "F.CrtYd", 0.05))
        px, py = pins[(h, 1)]
        # pin-1 marker: a triangle outside the header end, on both silk layers
        dx = -1 if pins[(h, 3)][0] > px else 1
        tx = px + dx * (PITCH / 2 + 0.6)
        for layer in ("F.SilkS", "B.SilkS"):
            s.append(fp_line(tx, py - 0.6, tx, py + 0.6, layer, 0.15))
            s.append(fp_line(tx, py - 0.6, tx + dx * 0.9, py, layer, 0.15))
            s.append(fp_line(tx, py + 0.6, tx + dx * 0.9, py, layer, 0.15))
        cy = (y1 + y2) / 2
        lab_y = cy + (3.7 if cy > 0 else -3.7)
        s.append(fp_text(f"GPIO-{h} (JP{h + 1}) pin 1", px + dx * 7.0, lab_y, "F.SilkS", 1.0))
        s.append(fp_text(f"GPIO-{h} (JP{h + 1})", (x1 + x2) / 2, lab_y, "B.SilkS", 1.0, mirror=True))
    # holes for M3 standoffs at the Nano's holes; Nano's own hole on Fab
    for (x, y) in g["holes"]:
        s.append(f'\t(pad "" np_thru_hole circle (at {x:.4f} {y:.4f}) (size {STANDOFF_DRILL} {STANDOFF_DRILL}) '
                 f'(drill {STANDOFF_DRILL}) (layers "*.Cu" "*.Mask") (uuid "{u()}"))\n')
        s.append(fp_circle(x, y, g["hole_d"], "B.Fab"))
        s.append(fp_circle(x, y, 6.0, "B.CrtYd", 0.05))
    # keep-outs for tall parts from the 3D envelopes (reference only)
    env = g["env"] or {}
    for nm, b in (env.get("parts") or {}).items():
        if b["z"][1] > 0.5 and not nm.startswith("header_gpio"):
            s.append(fp_rect(b["x"][0], b["y"][0], b["x"][1], b["y"][1], "B.Fab"))
            s.append(fp_text(f"{nm} {b['z'][1]:.1f}mm", (b["x"][0] + b["x"][1]) / 2, (b["y"][0] + b["y"][1]) / 2,
                             "B.Fab", 0.6, mirror=True))
    # pads
    for h in (0, 1):
        for n in range(1, 41):
            x, y = pins[(h, n)]
            shape = "rect" if n == 1 else "circle"
            s.append(f'\t(pad "{h}_{n}" thru_hole {shape} (at {x:.4f} {y:.4f}) (size {PAD_D} {PAD_D}) '
                     f'(drill {DRILL}) (layers "*.Cu" "*.Mask") (remove_unused_layers no) (uuid "{u()}"))\n')
    s.append('\t(model "${KIPRJMOD}/lib/3dmodels/DE0-Nano_Carrier_Assy.step"\n'
             '\t\t(offset (xyz 0 0 0)) (scale (xyz 1 1 1)) (rotate (xyz 0 0 0)))\n')
    s.append(")\n")
    PRETTY.mkdir(parents=True, exist_ok=True)
    path = PRETTY / f"{name}.kicad_mod"
    path.write_text("".join(s))
    return path


# ---------------------------------------------------------------- 3D
def build_nano(g):
    """Nano alone. NANO frame with y flipped for STEP (+y up), top copper at z=0."""
    import cadquery as cq
    env = g["env"]
    if env is None:
        die("no nano_3d envelopes in measurements.yaml (run scripts/extract_refs.py with .venv/bin/python)")
    W, H = g["outline"]
    t = env["pcb_thickness"]
    board = cq.Workplane("XY").box(W, H, t, centered=(True, True, False)).translate((0, 0, -t))
    for (x, y) in g["holes"]:
        board = board.cut(cq.Workplane("XY").circle(g["hole_d"] / 2).extrude(t + 2).translate((x, -y, -t - 1)))
    parts = [("pcb", board, (0.10, 0.35, 0.15))]

    def box(b):
        return cq.Workplane("XY").box(b["x"][1] - b["x"][0], b["y"][1] - b["y"][0], b["z"][1] - b["z"][0],
                                      centered=False).translate((b["x"][0], -b["y"][1], b["z"][0]))

    for nm, b in env["parts"].items():
        if nm.startswith("header_gpio"):
            h = 0 if nm.endswith("0") else 1
            # male header: plastic strip on the board plus square pins up to the envelope top.
            base = 2.5  # plastic strip height of a standard 2.54 mm male header (part convention)
            x1, y1, x2, y2 = header_box(g["pins"], h)
            body = cq.Workplane("XY").box(x2 - x1, y2 - y1, base, centered=False).translate((x1, -y2, 0))
            parts.append((f"{nm}_body", body, (0.08, 0.08, 0.08)))
            pins = None
            for n in range(1, 41):
                x, y = g["pins"][(h, n)]
                p = cq.Workplane("XY").box(0.64, 0.64, b["z"][1] - b["z"][0], centered=(True, True, False)) \
                    .translate((x, -y, b["z"][0]))
                pins = p if pins is None else pins.union(p)
            parts.append((f"{nm}_pins", pins, (0.85, 0.7, 0.2)))
        else:
            color = {"usb_mini_b": (0.75, 0.75, 0.78)}.get(nm, (0.1, 0.1, 0.1))
            parts.append((nm, box(b), color))
    # pin-1 marks: small white dots beside pin 1 on the Nano board top
    for h in (0, 1):
        x, y = g["pins"][(h, 1)]
        dx = -1 if g["pins"][(h, 3)][0] > x else 1
        dot = cq.Workplane("XY").circle(0.4).extrude(0.05).translate((x + dx * 1.9, -y, 0))
        parts.append((f"pin1_mark_gpio{h}", dot, (1, 1, 1)))
    return parts


def build_sockets(g, z_top):
    import cadquery as cq
    out = []
    for h in (0, 1):
        x1, y1, x2, y2 = header_box(g["pins"], h)
        body = cq.Workplane("XY").box(x2 - x1, y2 - y1, SOCKET_BODY_H, centered=False) \
            .translate((x1, -y2, z_top - SOCKET_BODY_H))
        for n in range(1, 41):
            x, y = g["pins"][(h, n)]
            body = body.cut(cq.Workplane("XY").rect(1.0, 1.0).extrude(SOCKET_BODY_H + 2)
                            .translate((x, -y, z_top - SOCKET_BODY_H - 1)))
        out.append((f"socket_gpio{h}", body, (0.12, 0.12, 0.12)))
        tails = None
        for n in range(1, 41):
            x, y = g["pins"][(h, n)]
            p = cq.Workplane("XY").box(0.5, 0.5, CARRIER_T + 1.0, centered=(True, True, False)).translate((x, -y, z_top))
            tails = p if tails is None else tails.union(p)
        out.append((f"socket_gpio{h}_tails", tails, (0.85, 0.7, 0.2)))
    return out


def write_step(parts, path, offset_z=0.0):
    import cadquery as cq
    assy = cq.Assembly()
    for nm, wp, col in parts:
        assy.add(wp.translate((0, 0, offset_z)), name=nm, color=cq.Color(*col))
    path.parent.mkdir(parents=True, exist_ok=True)
    assy.save(str(path), exportType="STEP")


# ---------------------------------------------------------------- 1:1 drawing
def write_check_pdf(g, path, provisional):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Circle, Rectangle, Polygon

    MM = 1 / 25.4
    PW, PH = 297, 210                       # A4 landscape, mm
    fig = plt.figure(figsize=(PW * MM, PH * MM))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, PW)
    ax.set_ylim(PH, 0)                      # y down like KiCad
    ax.set_aspect("equal")
    ax.axis("off")
    ox, oy = 110, 95                        # Nano centre on the page
    W, H = g["outline"]

    def P(x, y):
        return ox + x, oy + y

    ax.add_patch(Rectangle(P(-W / 2, -H / 2), W, H, fill=False, lw=0.6))
    for (x, y) in g["holes"]:
        ax.add_patch(Circle(P(x, y), g["hole_d"] / 2, fill=False, lw=0.5))
        ax.plot(*zip(P(x - 2, y), P(x + 2, y)), lw=0.2, color="k")
        ax.plot(*zip(P(x, y - 2), P(x, y + 2)), lw=0.2, color="k")
    for (h, n), (x, y) in g["pins"].items():
        gnd = n in (12, 30)
        if n == 1:
            ax.add_patch(Rectangle(P(x - 0.6, y - 0.6), 1.2, 1.2, fill=True, color="red"))
        else:
            ax.add_patch(Circle(P(x, y), 0.5, fill=gnd, lw=0.3, color="blue" if gnd else "k"))
        if n in (1, 2, 11, 12, 29, 30, 39, 40):
            off = 1.6 if (y > 0) == (n % 2 == 0) else -1.6
            ax.text(*P(x, y + off), str(n), fontsize=4, ha="center", va="center")
    env = g["env"] or {}
    for nm, b in (env.get("parts") or {}).items():
        if nm.startswith("header_gpio"):
            continue
        ax.add_patch(Rectangle(P(b["x"][0], b["y"][0]), b["x"][1] - b["x"][0], b["y"][1] - b["y"][0],
                               fill=False, lw=0.3, ls="--", color="gray"))
        ax.text(*P((b["x"][0] + b["x"][1]) / 2, (b["y"][0] + b["y"][1]) / 2), nm.replace("_", " "),
                fontsize=3.5, ha="center", va="center", color="gray", rotation=90 if b["y"][1] - b["y"][0] > 15 else 0)
    for h in (0, 1):
        x1, y1, x2, y2 = header_box(g["pins"], h)
        cy = (y1 + y2) / 2
        ax.text(*P((x1 + x2) / 2, cy + (4 if cy > 0 else -4)), f"GPIO-{h} (JP{h + 1})", fontsize=6, ha="center", va="center")
    ax.annotate("", xy=P(W / 2 + 6, 0), xytext=P(W / 2 + 1, 0), arrowprops=dict(arrowstyle="->", lw=0.5))
    ax.text(*P(W / 2 + 7, 0), "+x: USB end", fontsize=5, va="center")
    # scale bars, both axes (printers can scale x and y differently)
    sx, sy = 20, 190
    ax.plot([sx, sx + 50], [sy, sy], color="k", lw=0.8)
    for t in range(0, 51, 10):
        ax.plot([sx + t, sx + t], [sy - (1.5 if t % 50 == 0 else 0.8), sy], color="k", lw=0.4)
    ax.text(sx + 25, sy + 3, "50 mm", fontsize=6, ha="center")
    vx, vy = 250, 40
    ax.plot([vx, vx], [vy, vy + 50], color="k", lw=0.8)
    for t in range(0, 51, 10):
        ax.plot([vx - (1.5 if t % 50 == 0 else 0.8), vx], [vy + t, vy + t], color="k", lw=0.4)
    ax.text(vx + 2, vy + 25, "50 mm", fontsize=6, rotation=90, va="center")
    head = "DE0-Nano check drawing, 1:1. PRINT AT 100% (no fit-to-page). Check both 50 mm bars with a ruler."
    lines = [
        head,
        "Lay the Nano FACE UP on this sheet, USB connector to the right. View is from above, not mirrored.",
        "Red square = pin 1. Filled blue = pins 12 and 30 (GND): beep each to the USB shell (M2).",
        "Check every pin lands in its circle and all four holes line up (M1-M3). Beep each hole to pin 12 (M3).",
        "Grey dashed = component envelopes from a reference 3D model, not verified.",
        "Sources: " + "; ".join(f"{k}: {v}" for k, v in g["sources"].items() if k != "M4"),
    ]
    if provisional:
        lines.append(f"PROVISIONAL: references disagree by 0.1-0.25 mm (refs/REPORT.md). Drawn from '{provisional}'.")
        lines.append("Caliper across outer pin rows (pin centres): rgb2vga predicts 45.95 mm, domesday/myriadrf 45.85 mm.")
    for i, t in enumerate(lines):
        ax.text(10, 8 + i * 4.2, t, fontsize=6.5, color="red" if t.startswith("PROVISIONAL") else "k")
    fig.savefig(path)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--provisional", metavar="CANDIDATE",
                    help="build a labelled draft from this reference candidate while M1..M3 are unresolved")
    ap.add_argument("--no-3d", action="store_true")
    a = ap.parse_args()
    meas = yaml.safe_load(MEAS.read_text())
    g = geometry(meas, a.provisional)
    name = "DE0-Nano_Carrier" + ("_PROVISIONAL" if a.provisional else "")
    fp = write_footprint(g, name, a.provisional)
    print("wrote", fp.relative_to(ROOT))
    pdf = ROOT / "mech" / "nano_check.pdf"
    write_check_pdf(g, pdf, a.provisional)
    print("wrote", pdf.relative_to(ROOT))
    if not a.no_3d:
        nano = build_nano(g)
        write_step(nano, MODELS / "DE0-Nano.step")
        print("wrote", (MODELS / "DE0-Nano.step").relative_to(ROOT))
        # carrier top at z=0; carrier bottom at -CARRIER_T; Nano top at -(CARRIER_T + gap)
        z_bot = -CARRIER_T
        assy = build_sockets(g, z_bot) + [(f"nano_{n}", w.translate((0, 0, z_bot - g["gap"])), c) for n, w, c in nano]
        write_step(assy, MODELS / "DE0-Nano_Carrier_Assy.step")
        print("wrote", (MODELS / "DE0-Nano_Carrier_Assy.step").relative_to(ROOT), f"(seated gap {g['gap']} mm, {g['sources']['M4']})")


if __name__ == "__main__":
    main()
