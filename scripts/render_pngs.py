#!/usr/bin/env python3
"""Render PNGs of the project so far into renders/, for a visual sanity check.

Run after any generator (schematic, symbols, footprints, 3D models).

  renders/schematic.png             whole schematic sheet
  renders/fp_<footprint>.png        every footprint in kicad/lib/geforce2llm.pretty (copper, edge, silk, fab)
  renders/3d_top.png, 3d_bottom.png, 3d_iso.png, 3d_side.png
                                    3D preview: Nano footprint + AGP slot placed per the chosen pin-plan
                                    scenario on a plain rectangular board. This is NOT the PCB: no other
                                    parts, no routing, outline is just a bounding box.

Needs kicad-cli, pdftoppm, the pcbnew Python module (system python3) and cairosvg (.venv). The preview
board is written to kicad/preview_assembly.kicad_pcb (git-ignored) so ${KIPRJMOD} resolves the 3D models.
"""
import pathlib
import shutil
import subprocess
import sys
import tempfile

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
OUT = ROOT / "renders"
KDIR = ROOT / "kicad"
PRETTY = KDIR / "lib" / "geforce2llm.pretty"
VENV_PY = ROOT / ".venv" / "bin" / "python"
FP_LAYERS = "F.Cu,B.Cu,F.Mask,Edge.Cuts,F.SilkS,F.Fab,F.CrtYd,B.Fab"


def run(cmd, **kw):
    r = subprocess.run(cmd, capture_output=True, text=True, **kw)
    if r.returncode:
        sys.exit(f"render_pngs: {' '.join(map(str, cmd))} failed:\n{r.stdout}\n{r.stderr}")
    return r


def svg_to_png(svg, png, width=2400):
    run([str(VENV_PY), "-c", "import sys, cairosvg; cairosvg.svg2png(url=sys.argv[1], write_to=sys.argv[2], "
         "output_width=int(sys.argv[3]), background_color='white')", str(svg), str(png), str(width)])


def schematic():
    with tempfile.TemporaryDirectory() as t:
        pdf = pathlib.Path(t) / "sch.pdf"
        run(["kicad-cli", "sch", "export", "pdf", "-o", str(pdf), str(KDIR / "geforce2llm.kicad_sch")])
        run(["pdftoppm", "-r", "110", "-png", "-singlefile", str(pdf), str(OUT / "schematic")])
    return [OUT / "schematic.png"]


def caption(png, lines):
    """Add a white caption strip under an image."""
    code = (
        "import sys; from PIL import Image, ImageDraw, ImageFont\n"
        "im = Image.open(sys.argv[1]).convert('RGB'); lines = sys.argv[2:]\n"
        "f = ImageFont.load_default(size=max(16, im.width // 90))\n"
        "h = (f.size + 8) * len(lines) + 12\n"
        "out = Image.new('RGB', (im.width, im.height + h), 'white'); out.paste(im, (0, 0))\n"
        "d = ImageDraw.Draw(out)\n"
        "for i, t in enumerate(lines): d.text((12, im.height + 6 + i * (f.size + 8)), t, fill='black', font=f)\n"
        "out.save(sys.argv[1])\n")
    run([str(VENV_PY), "-c", code, str(png), *lines])


FP_LEGEND = ["Colours: red = F.Cu (carrier top), blue = B.Cu (carrier bottom), magenta = F.Mask outline, "
             "light grey = Edge.Cuts, yellow = F.SilkS, grey = Fab (part outline, card section)",
             "Top view, KiCad axes. PROVISIONAL = geometry from references, not yet measured."]


def footprints():
    out = []
    with tempfile.TemporaryDirectory() as t:
        for mod in sorted(PRETTY.glob("*.kicad_mod")):
            name = mod.stem
            run(["kicad-cli", "fp", "export", "svg", "--footprint", name, "--layers", FP_LAYERS, "-o", t, str(PRETTY)])
            png = OUT / f"fp_{name}.png"
            svg_to_png(pathlib.Path(t) / f"{name}.svg", png)
            caption(png, [f"{name}"] + FP_LEGEND)
            out.append(png)
    return out




def preview_3d():
    from gen_schematic import SCENARIO
    board = KDIR / "preview_assembly.kicad_pcb"
    r = run(["python3", str(ROOT / "scripts/preview_board.py"), SCENARIO, str(board)])
    print(" ", r.stdout.strip())
    views = {"3d_top": ["--side", "top"],
             "3d_bottom": ["--side", "bottom"],
             "3d_iso": ["--side", "top", "--rotate", "-55,0,-35", "--perspective", "--zoom", "0.9"],
             "3d_side": ["--side", "front", "--zoom", "1.3"]}
    out = []
    for name, args in views.items():
        png = OUT / f"{name}.png"
        run(["kicad-cli", "pcb", "render", "-o", str(png), "-w", "1600", "-h", "1000", "--background", "opaque",
             "--quality", "high", *args, str(board)])
        caption(png, [f"3D preview ({name[3:]}): Nano + AGP slot + card tab only, scenario {SCENARIO}. "
                      "Not the PCB. Nano geometry and slot geometry PROVISIONAL."])
        out.append(png)
    return out


def pcb():
    """The real board (kicad/geforce2llm.kicad_pcb), if gen_pcb.py has made one: 2D plot and 3D views."""
    board = KDIR / "geforce2llm.kicad_pcb"
    if not board.exists():
        return []
    out = []
    with tempfile.TemporaryDirectory() as t:
        run(["kicad-cli", "pcb", "export", "svg", "--layers", "F.Cu,B.Cu,F.SilkS,Edge.Cuts,Dwgs.User,F.Fab",
             "--mode-single", "--page-size-mode", "0", "-o", str(pathlib.Path(t) / "pcb.svg"), str(board)])
        svg = next(pathlib.Path(t).glob("*.svg"))
        png = OUT / "pcb_2d.png"
        svg_to_png(svg, png, width=3200)
        caption(png, ["PCB: red F.Cu, blue B.Cu, yellow F.SilkS, grey Dwgs.User (card plane, keep-outs), "
                      "Edge.Cuts outline. Parts right of the board are staged for placement."])
        out.append(png)
    for name, args in {"pcb_3d_top": ["--side", "top"],
                       "pcb_3d_iso": ["--side", "top", "--rotate", "-50,0,-30", "--perspective", "--zoom", "0.8"]}.items():
        png = OUT / f"{name}.png"
        run(["kicad-cli", "pcb", "render", "-o", str(png), "-w", "1800", "-h", "1100", "--background", "opaque",
             "--quality", "high", *args, str(board)])
        caption(png, [f"PCB 3D ({name[7:]}): placed connectors and locked Nano/slot; staged parts float beside the board."])
        out.append(png)
    return out


def main():
    if not shutil.which("kicad-cli"):
        sys.exit("render_pngs: kicad-cli not found")
    OUT.mkdir(exist_ok=True)
    made = schematic() + footprints() + preview_3d() + pcb()
    for p in made:
        print("wrote", p.relative_to(ROOT))


if __name__ == "__main__":
    main()
