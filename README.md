# geforce2llm

Project description to follow.

## Layout

- `spec/` design spec (`SPEC.md`), AGP slot net table (`agp_pins.csv`), DE0-Nano header pin table (`de0nano_headers.csv`)
- `mech/` `measurements.yaml` (every physical number, with its source), `nano_check.pdf` (1:1 overlay drawing)
- `kicad/lib/` generated footprint and 3D models
- `fpga/scenarios/` pin plans per orientation; `fpga/QUARTUS_CHECK.md` fit and timing results
- `refs/` reference designs (git-ignored) and `REPORT.md`
- `scripts/` generators and checks

## Tools

```sh
python3 -m venv .venv && .venv/bin/pip install cadquery pyyaml matplotlib
python3 tests/test_agp_pins.py                       # net table counts
.venv/bin/python scripts/extract_refs.py             # reference geometry -> measurements.yaml candidates, refs/REPORT.md
.venv/bin/python scripts/gen_nano_footprint.py       # refuses until M1..M3 have values
.venv/bin/python scripts/gen_nano_footprint.py --provisional rgb2vga   # labelled draft
.venv/bin/python scripts/plan_pins.py                # pin plans for every unresolved orientation
.venv/bin/python scripts/quartus_pincheck.py         # Quartus fit + PCI timing, needs docker image raetro/quartus:21.1.1
```
