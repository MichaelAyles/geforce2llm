# Getting an LLM running on a 26 year old GeForce 2

The GeForce2 MX came out in 2000. It has no programmable shaders, no CUDA and no floating-point compute, and it was designed to draw textured triangles for Quake III. This project is an attempt to run a (very small) language model on one anyway.

The card is an MSI MS-8816 (GeForce2 MX, NV11) on AGP. Rather than finding a period PC to host it, a DE0-Nano FPGA board (Cyclone IV EP4CE22) acts as the PCI host and talks to the card directly. The FPGA owns the bus, so every register poke, every texture upload and every framebuffer readback is under our control.

![Carrier board, 3D render](hw/renders/pcb_3d_top.png)

## How it fits together

```
        ┌──────────────────────────┐
        │  GeForce2 MX (vertical)  │   VGA out stays on the card
        └───────────┬┬─────────────┘
  ══════════════════╡╞═══════════════════   carrier PCB: card fingers soldered
          ▓▓        └┘           ▓▓          through a milled slot, both faces
          ▓▓                     ▓▓          2x20 sockets
  ═════════════════════════════════════     DE0-Nano (FPGA = PCI host)
```

- **The carrier** is a 4-layer, 180 x 100 mm board. The card's edge fingers pass through a routed slot and are soldered straight to pads on the top and bottom copper, so there's no AGP connector. The Nano plugs in underneath.
- **The bus** runs as plain 33 MHz PCI, which AGP 1.0 cards must support. There are no level shifters or bridge chips, because both sides use 3.3 V. The clock route is good enough to try 66 MHz as a fallback.
- **Power** comes from a single 12 V barrel jack. Two TPS565208 buck converters make 5 V and 3.3 V for the card, and the carrier powers the Nano too.

## Status

| Step | State |
|---|---|
| Spec, pin plan, Quartus fit and timing (all orientations pass at 33 and 66 MHz) | done |
| Schematic, layout, DRC/ERC/parity clean | done |
| Boards fabricated and assembled (JLCPCB, top side) | **boards in hand**, hand-fit parts going on now |
| Bring-up: rails, Nano on carrier power, bus pin toggle | next |
| Solder the card, read PCI config space, get vendor `0x10DE` back | Rev A goal |
| Drive the 2D/3D engine from the FPGA | |
| Get a model doing matrix maths through the fixed-function pipeline | the actual point |

The first hardware milestone is deliberately small: read the card's PCI config space and see NVIDIA's vendor ID. Everything after that is FPGA and software work.

## Repository layout

- `hw/`: everything for the carrier board
  - `spec/SPEC.md` is the design spec. Start here. `agp_pins.csv` and `de0nano_headers.csv` hold the pin tables.
  - `kicad/` holds the KiCad 10 project, with symbols, footprints and 3D models in `kicad/lib/`. The schematic is generated, so don't edit it by hand.
  - `fab/` is the fab package as ordered: gerbers zip, JLC BOM/CPL, hand-solder list, full BOM, assembly and layer PDFs, DRC/ERC reports. The STEP model and IPC/ODB++ outputs aren't committed; regenerate them with `scripts/fab_export.py`.
  - `placement/index.html` is an interactive assembly checker. Download it and open it in a browser. Hover any part to see its value, MPN, LCSC number and whether JLC or you fit it. Click to mark it fitted or missing. It also draws the DE0-Nano (headers, holes, USB end) and the AGP card (fingers, keys, both faces) from `mech/measurements.yaml`, with side views of each card face and a panel of alignment checks against the board's pads and nets. `placement/build.sh` rebuilds it from the board.
  - `mech/` holds every physical measurement with its source, plus test-fit STLs.
  - `refs/` contains the AGP card-edge research and the Nano geometry report.
  - `art/` is the dog artwork that ends up as exposed gold copper on the board.
  - `renders/` contains PNGs of the schematic, footprints and board.
  - `scripts/` holds the generators and checks: schematic, PCB, footprints, netlist check and fab export.
  - `tests/` holds the pin-table tests.
- `fpga/`: gateware
  - `larsen/` is an LED scanner used as the toolchain and JTAG smoke test (`make -C fpga/larsen program`).
  - `scenarios/` has the pin plans for each card orientation. `QUARTUS_CHECK.md` holds the fit and timing results.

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
