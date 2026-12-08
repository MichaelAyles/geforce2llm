# Getting an LLM running on a 26 year old GeForce 2

![The GeForce2 MX on its carrier board, with the Teensy at the front left. Behind it a monitor shows the card's video memory mid-answer: the model's working set, scanned out raw](docs/rig.jpg)

The GeForce2 MX came out in 2000. It has no programmable shaders, no CUDA and no floating-point compute, and it was designed to draw textured triangles for Quake III. This project runs a language model on one anyway. Every multiply, sum, exp, rsqrt and argmax of the forward pass happens in the card's fixed-function 3D engine. The host sends command streams, and it reads back one 32-bit word per token: the id of the next token.

The card is an MSI MS-8816 (a stock GeForce2 MX, NV11, 175 MHz core, 32 MB SDR). There is no PC. The card's edge fingers are soldered to a carrier board. A DE0-Nano FPGA on the carrier is the PCI host, and a Teensy 4.1 drives the FPGA. The Teensy even POSTs the card itself, running the card's own video BIOS in an x86 emulator.

**Live:** [geforce.mikeayles.com](https://geforce.mikeayles.com) shows the card answering questions, with its video memory streamed as it works. It's only up while the rig is switched on.

## Where it's got to

- **On the card:**
  - **Q&A-28M**, a 27.8M-parameter model trained for the card: dim 512, 8 layers, 4096-token vocabulary. It uses 31.0 MB of the 32 MB, matches the simulated card token for token, and runs at 8.4-8.6 tok/s greedy.
  - **Minueza-32M-Chat**: about 10 tok/s.
  - **stories260K**: 60-80 tok/s.
- **Weights:** all 8-bit, in VRAM.
- **Matrix multiplies:** register-combiner dot products followed by reduction passes.
- **Non-linear functions:** paletted-texture lookup tables.
- **Max and argmax:** the blender.
- **Sampling:** on the card, by adding Gumbel noise to the logits.
- **Command streams:** resident in VRAM, patched per token.
- **The screen:** the scanout points at the model's working set. Each tensor shows up as a rectangle of its real shape, and the capture page labels every region.
- **Doom:** runs on the Teensy and draws through the GeForce's 3D engine.

<p align="center"><img src="docs/doom.jpg" width="480" alt="Doom on the monitor, drawn by the GeForce2 MX's 3D engine at 70 fps, with the card on its carrier board in front"></p>

The design doc with every number is [interface/gpu/LLM_ON_NV11.md](interface/gpu/LLM_ON_NV11.md). [interface/gpu/NV11_3D_BRINGUP.md](interface/gpu/NV11_3D_BRINGUP.md) covers the 3D bring-up. [interface/gpu/JUMP_TRICK.md](interface/gpu/JUMP_TRICK.md) covers data-dependent branching: the card renders a pixel that is itself a JUMP command, and then executes it.

## How it fits together

```
        ┌──────────────────────────┐
        │  GeForce2 MX (vertical)  │   VGA out -> HDMI converter -> USB capture
        └───────────┬┬─────────────┘
  ══════════════════╡╞═══════════════════   carrier PCB: card fingers soldered
          ▓▓        └┘           ▓▓          through a milled slot, both faces
          ▓▓                     ▓▓          2x20 sockets
  ═════════════════════════════════════     DE0-Nano (FPGA = PCI host)
                     │ J3 link (4-bit frames)
                 Teensy 4.1  ── USB ──  host PC (Python)
```

- **The carrier** is a 4-layer, 180 x 100 mm board. The card's edge fingers pass through a routed slot and are soldered straight to pads on the top and bottom copper, so there's no AGP connector. The Nano plugs in underneath.
- **The bus** runs as plain 33 MHz PCI, which AGP 1.0 cards must support. There are no level shifters or bridge chips, because both sides use 3.3 V.
- **Power** comes from a single 12 V barrel jack. Two TPS565208 buck converters make 5 V and 3.3 V for the card, and the carrier powers the Nano too.
- **The command path:**
  - The Teensy sends nibble frames to the FPGA, and dual-clock FIFOs pass them to the PCI master.
  - The card's DMA pusher fetches commands from a ring in its own VRAM.

## Repository layout

- `interface/`: everything that drives the card. See [interface/README.md](interface/README.md).
  - `fpga/` is the PCI host gateware and the Teensy link.
  - `teensy/` is the firmware: the USB bridge, the VBIOS POST and Doom.
  - `host/` holds the Python tools:
    - POST and scanout;
    - `mz_loop.py`, the chat loop;
    - `capture_server.py`, the live capture with its memory-map overlay;
    - `public_server.py`, the public page.
  - `gpu/` is the model work:
    - the arithmetic measurements;
    - the bit-exact simulator (`sim/`);
    - the pass compiler and executor (`exec/`);
    - training (`train/`);
    - the interactive explainer.
  - `PUBLIC_STREAM.md` covers taking the live page public.
- `hw/`: everything for the carrier board
  - `spec/SPEC.md` is the design spec. Start here. `agp_pins.csv` and `de0nano_headers.csv` hold the pin tables.
  - `kicad/` holds the KiCad 10 project, with symbols, footprints and 3D models in `kicad/lib/`. The schematic is generated, so don't edit it by hand.
  - `fab/` is the fab package as ordered: gerbers zip, JLC BOM/CPL, hand-solder list, full BOM, assembly and layer PDFs, DRC/ERC reports. The STEP model and IPC/ODB++ outputs aren't committed; regenerate them with `scripts/fab_export.py`.
  - `placement/index.html` is an interactive assembly checker. Download it and open it in a browser. `placement/build.sh` rebuilds it from the board.
  - `mech/` holds every physical measurement with its source, plus test-fit STLs.
  - `refs/` contains the AGP card-edge research and the Nano geometry report.
  - `art/` is the dog artwork that ends up as exposed gold copper on the board.
  - `renders/` contains PNGs of the schematic, footprints and board.
  - `scripts/` holds the generators and checks: schematic, PCB, footprints, netlist check and fab export.
  - `tests/` holds the pin-table tests.
- `fpga/`: early gateware
  - `larsen/` is an LED scanner used as the toolchain and JTAG smoke test (`make -C fpga/larsen program`).
  - `scenarios/` has the pin plans for each card orientation. `QUARTUS_CHECK.md` holds the fit and timing results.
- `docs/`: images for this README

![Carrier board, 3D render](hw/renders/pcb_3d_top.png)

## Hardware tools

```sh
python3 -m venv .venv && .venv/bin/pip install cadquery pyyaml matplotlib
python3 hw/tests/test_agp_pins.py                  # net table counts
python3 hw/scripts/gen_symbols.py                  # AGP_Slot + DE0-Nano symbols from the CSVs
python3 hw/scripts/gen_schematic.py                # hw/kicad/geforce2llm.kicad_sch from the spec + pin plan
python3 hw/scripts/check_netlist.py                # exports the netlist with kicad-cli, checks it against the spec
(cd hw/kicad && kicad-cli pcb drc --schematic-parity geforce2llm.kicad_pcb)
(cd hw/kicad && kicad-cli sch erc geforce2llm.kicad_sch)
python3 hw/scripts/fab_export.py                   # hw/fab/, only if DRC, parity and ERC all pass
hw/placement/build.sh                              # hw/placement/index.html from the board + fab BOM
.venv/bin/python hw/scripts/plan_pins.py           # pin plans for every orientation -> fpga/scenarios/
.venv/bin/python hw/scripts/quartus_pincheck.py    # Quartus fit + PCI timing, needs docker image raetro/quartus:21.1.1
python3 hw/scripts/render_pngs.py                  # hw/renders/*.png
```

The bring-up order, including how to mask the card's finger stems before soldering, is in section 10 of `hw/spec/SPEC.md`.

## Licence

MIT (see [LICENSE](LICENSE)), with two exceptions:

- `interface/teensy/src/doom/` is GPL-2.0. `core/` is doomgeneric (GPL-2.0, see `core/LICENSE`), and the Teensy port and GPU renderer around it are derived from it, so they are GPL-2.0 too.
- `interface/teensy/src/post/x86emu/` is the X.Org x86emu, under its own permissive licence (see `x86emu/LICENSE`).

Any other third-party file keeps the licence stated in it. Doom's WAD files aren't included.
