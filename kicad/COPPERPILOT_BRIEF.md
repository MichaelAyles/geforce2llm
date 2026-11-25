# CopperPilot brief: DE0-Nano AGP carrier, Rev A

Source of truth is `spec/SPEC.md` (Rev 3.3). This brief is the prompt. Claude Code checks CopperPilot's output against the spec afterwards. Anything marked PROVISIONAL must stay easy to change.

## Board

2-layer, 1.6 mm FR4, 1 oz, about 100 x 180 mm (final size waits on card measurement M9). A carrier that sits on top of a Terasic DE0-Nano (it hangs face up underneath on two 2x20 sockets) and holds an AGP graphics card vertically. The card's edge fingers pass through a milled slot and are soldered to pads on both copper layers. 3.3 V signalling only, no level shifters.

## Use these, do not redraw

- Nano footprint: `kicad/lib/geforce2llm.pretty/DE0-Nano_Carrier_PROVISIONAL.kicad_mod`. Place on the front, never flip. Pads `0_1`..`0_40` = GPIO-0, `1_1`..`1_40` = GPIO-1. Its 3D model is already attached.
- AGP slot pad list and nets: `spec/agp_pins.csv` (116 pads, `A1`..`B66`, no pads at 22-25 and 42-45). The slot footprint itself waits on card measurements M5 to M7. Generate a placeholder footprint now (four rows of SMD pads, 1.0 mm pitch per side, routed slot on Edge.Cuts), but keep its pad names and nets exactly as in the CSV.
- Nano header pin to FPGA pin table: `spec/de0nano_headers.csv`.
- Pin assignment: `fpga/scenarios/ja0_pin1far/assignment.csv` (PROVISIONAL: the final choice of scenario waits on M1/M8). Columns `net`, `header`, `header_pin` say which Nano pad each net lands on.

## Schematic

1. Power input: 5.5/2.1 mm barrel jack J1, 3.15 A fuse F1, 3 A switch SW1, `+12V_IN`. SMBJ15A TVS and 100 uF 25 V across `+12V_IN`.
2. U1: TO-220 7805 footprint (pin 1 IN, 2 GND, 3 OUT), `+12V_IN` to `+5V`. U2: same footprint, `+5V_CARD` to `+3V3_CARD`. These are footprints for drop-in switching modules: no heatsink, no adjust pins, no enable. 10 uF ceramic on each input. Outputs: 2 x 22 uF on `+5V`; 2 x 47 uF plus 220 uF on `+3V3_CARD`.
3. Card power relay K1: 5 V coil, contacts at least 5 A, switching `+5V` to `+5V_CARD`. Coil low side through a 2N7002 whose gate is FPGA net `CARD_PWR_EN`, with a 100 k gate pull-down and a flyback diode across the coil. JP3 solder jumper across the contacts, default open.
4. `+12V_CARD` from `+12V_IN` through solder jumper JP1, default open, to slot pad A1.
5. Nano power: `+5V` through Schottky D3 (1 A, anode carrier side) and solder jumper JP2 (default closed) to `NANO_VSYS`, which goes to pads `0_11` and `1_11`. Pads `0_12`, `0_30`, `1_12`, `1_30` to GND. Pads `0_29` and `1_29` no connect.
6. `CARD_PGOOD`: `+3V3_CARD` through 10 k to the `CARD_PGOOD` pad, 47 k from that pad to GND. 470 R bleed from `+3V3_CARD` to GND.
7. Slot: every CSV row with treatment PWR to its net; `PU` / `+PU` rows get an 8.2 k pull-up to `+3V3_CARD` (20 nets, use 4-resistor 0603 arrays where convenient); `FPGA+PD1K` (RST#) gets 1 k to GND; `NC+DNP_PD` rows get a DNP 0603 to GND; `VREF` (B66) gets 1.5 k from `+3V3_CARD` over 1.0 k to GND plus 100 nF; `TP` (A2) gets a test point; `NC` rows are pads with no net.
8. `AGP_CLK`: FPGA pad to a 33 R series resistor, then net `AGP_CLK_CARD` to slot pad B7.
9. Debug header: 2x5 2.54 mm, the 8 `DBG*` nets from the assignment plus 2 GND.
10. LEDs with resistors on `+12V_IN`, `+5V`, `+5V_CARD`, `+3V3_CARD`. Test point loops on every rail, three GND loops.
11. Decoupling: 100 nF at each card power position (9, 16, 28, 34, 40, 47, 52, 58, 64 on `+3V3_CARD`, alternating A and B sides; 47 on side B), one at B2/B3, one at A1. 100 uF on `+3V3_CARD` near the slot.

## PCB rules (spec 7)

- Net classes: `AGP_CLK`/`AGP_CLK_CARD` 0.25 mm, 0.5 mm clearance, under 60 mm, no vias. Bus 0.2/0.2 mm, under 60 mm, at most 1 via. `+3V3_CARD` pour or 2 mm. `+5V`, `+5V_CARD`, `NANO_VSYS` 1.0 mm (1.5 mm on U2's input path). `+12V_*` 1.5 mm, 0.3 mm clearance.
- 33 R within 5 mm of the Nano pad. Clock over unbroken ground, GND via pair beside B7.
- GND pour both layers, stitched every 10 mm and around the slot.
- U1, U2, K1, jack, switch, bulk caps at the end of the board away from the Nano and to one side of the card plane.
- Keep-outs: under the card's lower edge, 0603 passives only; nothing over 3 mm within 25 mm of the card on its component side, 6 mm on the back. Respect the footprint's B.CrtYd (the Nano hangs underneath) and the marked 10.7 mm power-header envelope.
- Four M3 corner holes for legs, one M3 hole for a card support bracket (position waits on M9).
- Min track/gap 0.15 mm, min drill 0.3 mm.
