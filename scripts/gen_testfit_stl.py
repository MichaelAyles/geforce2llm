#!/usr/bin/env python3
"""3D-printable test-fit plate of the carrier: slot, socket holes, mounting holes, finger pad marks.

Run with .venv/bin/python (cadquery). Geometry comes from the preview board (scripts/preview_board.py,
run with the system python3 for pcbnew), so the plate matches the KiCad footprints and the pin-plan
scenario exactly. Like the preview it is NOT the PCB outline: it is the footprints' bounding box + 4 mm.

What it is for
  * Push the real 2x20 sockets in from the bottom and the Nano onto them: header spacing and pin 1s.
  * Push the GeForce card through the slot: slot width/length, key notch positions, and whether the
    finger rows line up with the pad marks (upper row at the top face, lower row at the bottom face).
  * Mounting holes against the Nano's holes and your standoffs.

Features
  * Plate thickness 1.6 mm, as the PCB (the finger rows straddle the plate's mid-plane, spec 7.1).
  * Holes and slot are enlarged by --comp (default 0.2 mm on diameter / width) because FDM prints holes
    undersized. An exact copy (no compensation) is written too, for resin or for checking.
  * Slot pads are 0.3 mm deep recesses on the face they belong to: F.Cu pads in the top face,
    B.Cu pads in the bottom face.
  * Engraved 0.4 mm: pin-1 triangles at both headers and at slot pin 1, "A"/"B" beside the slot rows,
    and a label. Top face = carrier top (the side the card's body sits on).

Outputs
  mech/testfit/carrier_testfit_fdm.stl    compensated (print this on FDM)
  mech/testfit/carrier_testfit_exact.stl  no compensation
  renders/testfit_iso.png, renders/testfit_top.png, renders/testfit_bottom.png
"""
import argparse
import json
import math
import pathlib
import subprocess
import sys
import tempfile

import cadquery as cq

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
OUTDIR = ROOT / "mech" / "testfit"
RENDERS = ROOT / "renders"
T = 1.6            # spec 2: 1.6 mm FR4
PAD_RECESS = 0.3
ENGRAVE = 0.4
EDGE_STROKE = 0.05  # Edge.Cuts line width in the slot footprint; the bbox includes half of it each side


def load_geometry(scen):
    with tempfile.TemporaryDirectory() as t:
        js = pathlib.Path(t) / "g.json"
        r = subprocess.run(["python3", str(ROOT / "scripts/preview_board.py"), scen,
                            str(ROOT / "kicad/preview_assembly.kicad_pcb"), "--json", str(js)],
                           capture_output=True, text=True)
        if r.returncode:
            sys.exit(f"gen_testfit_stl: preview_board failed:\n{r.stdout}{r.stderr}")
        return json.loads(js.read_text())


def Y(y):
    """KiCad (+y down) to cadquery (+y up), so the STL top view matches the KiCad top view."""
    return -y


def stadium(x0, x1, w):
    """Stadium (full-radius ends) along x, width w, as a 2D sketch extruded through the plate."""
    length = x1 - x0
    return (cq.Workplane("XY").slot2D(length, w, 0).extrude(T + 2)
            .translate(((x0 + x1) / 2, 0, -1)))


def triangle(x, y, size, angle_deg, z_top=True):
    """Engraved arrow-head pointing along angle_deg (0 = +x), at (x, y) in cadquery coords."""
    a = math.radians(angle_deg)
    pts = [(size * math.cos(a), size * math.sin(a)),
           (size * math.cos(a + 2.5), size * math.sin(a + 2.5)),
           (size * math.cos(a - 2.5), size * math.sin(a - 2.5))]
    z = T - ENGRAVE if z_top else -0.01
    return cq.Workplane("XY").polyline(pts).close().extrude(ENGRAVE + 0.01).translate((x, y, z))


def engraved_text(txt, x, y, size, z_top=True, mirror=False):
    try:
        wp = cq.Workplane("XY")
        s = wp.text(txt, size, ENGRAVE + 0.01, halign="center", valign="center", combine=False)
        if mirror:
            s = s.mirror("YZ")
        z = T - ENGRAVE if z_top else -0.01
        return s.translate((x, y, z))
    except Exception as e:  # missing fonts etc.: marks are nice-to-have
        print(f"  (text '{txt}' skipped: {e})")
        return None


def build(g, comp):
    (x0, y0), (x1, y1) = g["outline"]
    plate = cq.Workplane("XY").box(x1 - x0, y1 - y0, T, centered=False).translate((x0, Y(y1), 0))
    cuts = []
    # slot
    sx, sy = g["slot"]["x"], g["slot"]["y"]
    sw = (sy[1] - sy[0]) - EDGE_STROKE
    sl0, sl1 = sx[0] + EDGE_STROKE / 2 - comp / 2, sx[1] - EDGE_STROKE / 2 + comp / 2
    cuts.append(stadium(sl0, sl1, sw + comp).translate((0, Y((sy[0] + sy[1]) / 2), 0)))
    # plated holes (socket tails) and mounting holes
    for p in g["pads"]:
        if p["layer"] == "TH":
            x, y = p["at"]
            cuts.append(cq.Workplane("XY").circle((p["drill"] + comp) / 2).extrude(T + 2).translate((x, Y(y), -1)))
    for h in g["npth"]:
        x, y = h["at"]
        cuts.append(cq.Workplane("XY").circle((h["d"] + comp) / 2).extrude(T + 2).translate((x, Y(y), -1)))
    # slot pad recesses on their own face
    for p in g["pads"]:
        if p["layer"] in ("F", "B"):
            x, y = p["at"]
            z = T - PAD_RECESS if p["layer"] == "F" else -0.01
            cuts.append(cq.Workplane("XY").box(p["w"], p["h"], PAD_RECESS + 0.01, centered=(True, True, False))
                        .translate((x, Y(y), z)))
    # marks
    pin1 = g["pin1"]
    rot = g["slot_rot"]
    for hdr in ("GPIO-0", "GPIO-1"):
        x, y = pin1[hdr]
        # point at pin 1 from outside the header row, along x, from the header end
        side = -1 if x < 0 else 1
        cuts.append(triangle(x + side * 2.6, Y(y), 1.0, 180 if side > 0 else 0))
    ax, ay = pin1["slot_A1"]
    bx, by = pin1["slot_B1"]
    along = -1 if rot == 0 else 1          # pin 1 end direction along x
    out_a = 1 if Y(ay) > 0 else -1          # away from the slot on side A (cadquery y)
    cuts.append(triangle(ax, Y(ay) + out_a * 2.9, 0.9, -90 * out_a))
    for txt, (px, py) in (("A", (ax, ay)), ("B", (bx, by))):
        o = 1 if Y(py) > 0 else -1
        for top in (True, False):
            t = engraved_text(txt, px + along * 3.0, Y(py) + o * 0.3, 2.2, z_top=top, mirror=not top)
            if t is not None:
                cuts.append(t)
    lab = engraved_text(f"TESTFIT {g['scenario']} PROVISIONAL  top", (x0 + x1) / 2, Y(y0) - 2.0, 2.0)
    if lab is not None:
        cuts.append(lab)
    for c in cuts:
        plate = plate.cut(c)
    return plate


def png_views(shape, stem):
    """Hidden-line SVG projections via cadquery, rasterised with cairosvg."""
    import cairosvg
    views = {"top": (0, 0, 1), "bottom": (0, 0, -1)}
    out = []
    for name, d in views.items():
        with tempfile.TemporaryDirectory() as t:
            svg = pathlib.Path(t) / "v.svg"
            cq.exporters.export(shape, str(svg), opt={"width": 1600, "height": 1000, "marginLeft": 20,
                                                      "marginTop": 20, "projectionDir": d,
                                                      "showHidden": False, "strokeWidth": 0.15})
            png = RENDERS / f"{stem}_{name}.png"
            cairosvg.svg2png(url=str(svg), write_to=str(png), output_width=1600, background_color="white")
            out.append(png)
    out.append(shaded_iso(shape, RENDERS / f"{stem}_iso.png"))
    return out


def shaded_iso(shape, png):
    """Shaded perspective-free render of the tessellated plate (matplotlib), for a quick look."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection
    verts, tris = shape.val().tessellate(0.05, 0.2)
    v = np.array([(p.x, p.y, p.z) for p in verts])
    t = np.array(tris)
    faces = v[t]
    n = np.cross(faces[:, 1] - faces[:, 0], faces[:, 2] - faces[:, 0])
    n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-12
    light = np.array([-0.4, -0.6, 0.7]); light /= np.linalg.norm(light)
    elev, azim = np.radians(38), np.radians(-62)
    cam = np.array([np.cos(elev) * np.cos(azim), np.cos(elev) * np.sin(azim), np.sin(elev)])
    keep = n @ cam > 1e-6          # back-face culling: matplotlib's painter sort can't handle the slab
    faces, n = faces[keep], n[keep]
    shade = 0.35 + 0.65 * np.clip(n @ light, 0, 1)
    col = np.stack([0.55 * shade, 0.75 * shade, 0.95 * shade], axis=1)
    fig = plt.figure(figsize=(16, 10), dpi=100)
    ax = fig.add_subplot(projection="3d")
    ax.add_collection3d(Poly3DCollection(faces, facecolors=col, edgecolors="none"))
    lo, hi = v.min(0), v.max(0)
    ax.set_xlim(lo[0], hi[0]); ax.set_ylim(lo[1], hi[1]); ax.set_zlim(-20, 20)
    ax.set_box_aspect((hi[0] - lo[0], hi[1] - lo[1], 40))
    ax.view_init(elev=38, azim=-62)
    ax.set_axis_off()
    fig.subplots_adjust(0, 0, 1, 1)
    fig.savefig(png, facecolor="white")
    plt.close(fig)
    return png


def main():
    from gen_schematic import SCENARIO
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--comp", type=float, default=0.2, help="FDM hole/slot enlargement, mm (default 0.2)")
    ap.add_argument("--scenario", default=SCENARIO)
    a = ap.parse_args()
    g = load_geometry(a.scenario)
    OUTDIR.mkdir(parents=True, exist_ok=True)
    RENDERS.mkdir(exist_ok=True)
    fdm = build(g, a.comp)
    exact = build(g, 0.0)
    for shape, name in ((fdm, "carrier_testfit_fdm.stl"), (exact, "carrier_testfit_exact.stl")):
        path = OUTDIR / name
        cq.exporters.export(shape, str(path), tolerance=0.02, angularTolerance=0.1)
        print("wrote", path.relative_to(ROOT))
    bb = fdm.val().BoundingBox()
    sw = (g["slot"]["y"][1] - g["slot"]["y"][0]) - EDGE_STROKE
    print(f"plate {bb.xlen:.1f} x {bb.ylen:.1f} x {bb.zlen:.2f} mm; slot {sw:.2f} mm wide exact, "
          f"{sw + a.comp:.2f} mm FDM; socket holes {1.0:.2f} / {1.0 + a.comp:.2f} mm")
    for p in png_views(fdm, "testfit"):
        print("wrote", p.relative_to(ROOT))


if __name__ == "__main__":
    main()
