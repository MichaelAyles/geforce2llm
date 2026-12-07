# geforce2llm carrier: fab package

Made by `scripts/fab_export.py`, which only writes these files if DRC, the schematic/board parity check and ERC all pass.
The reports are in `docs/`.

## What to upload (JLCPCB)

1. PCB: `geforce2llm_gerbers.zip`
2. Assembly, top side: `jlc/bom_jlc.csv` as the BOM and `jlc/cpl_jlc.csv` as the CPL. Check the rotations in JLC's preview. SOT-23 parts, diodes and polarised parts are the ones most likely to show turned.
3. Order the parts in `jlc/handsolder.csv` with the job (THT and off-board parts) and fit them yourself.

## Board order settings

| Setting | Value |
|---|---|
| Layers | 4 (F.Cu / In1.Cu / In2.Cu / B.Cu); KiCad's default stackup is fine (JLC04161H-7628 or similar) |
| Size | 180 x 100 mm, 3 mm corner radius |
| Thickness | 1.6 mm. This is required, because the card's edge fingers straddle the board's top and bottom faces (spec 7.1) |
| Copper | 1 oz outer, 0.5 oz inner |
| Min track / gap | 0.15 / 0.20 mm |
| Min hole | 0.30 mm vias (0.6 mm pad) |
| Surface finish | **ENIG**. The dog art is exposed copper meant to look gold, and the slot pads are soldered to the card's fingers. HASL leaves both lumpy |
| Mask / silk | Any mask colour; white silk |
| Impedance control | Not needed |
| Remove order number | Specify a location, or choose "no"; there's no clear spot for it |

## Notes for the fab (paste these into the order remarks)

- **The long internal routed slot is intentional**, along with its full-radius ends. A graphics card's edge connector passes through it. Mill it as drawn, unplated.
- The SMD pads along both long edges of the slot sit 0.20 mm back from the routed edge, on both faces. Please confirm this is OK and don't pull them back further. If your minimum is larger, query it rather than clipping the pads.
- The exposed copper artwork on the top layer (two dogs) is intentional. It has no solder mask, so it gets ENIG.

## Other files

- `gerbers/`: the zip's contents unpacked. Drills are Excellon in mm, PTH and NPTH separate, oval holes routed. There's also a drill map and a Gerber job file.
- `bom/bom_full.csv`: every part, grouped, with LCSC, manufacturer and MPN. `bom/positions_all.csv` gives the position of every footprint, THT included.
- `ipc/`: an IPC-D-356 netlist (for the fab's electrical test), IPC-2581 and ODB++ for fabs that prefer them.
- `3d/geforce2llm.step`: the populated board, for the stand, legs and card bracket.
- `docs/`: schematic PDF, a layer-by-layer PCB PDF, the top assembly drawing (DNP parts crossed out), DRC/ERC reports and board stats.
- `renders/`: PNG renders.

## Still provisional

The Nano and slot geometry hasn't been measured yet (M1–M3, M5–M7; see the PROVISIONAL notes on F.Fab and spec section 2). Check these against the real card and Nano before you order.
