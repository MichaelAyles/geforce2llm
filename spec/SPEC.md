# DE0-Nano AGP Carrier: Design Spec (Rev 3.6)

Rev 3.6 (2026-11-25) changes, to simplify the power side for routing and cost:

- The card power switch (Q1, Q2, JP3 and their parts) is gone. The slot's 5 V pins are on `+5V` directly; `+5V_CARD` and `CARD_PWR_EN` no longer exist (the FPGA pin is a spare). The card powers up with the 12 V switch, together with the Nano (4.7).
- U2's enable comes from `+5V`. The `+5V_CARD` LED and test point are gone (reference numbers R11, R13 to R15, C17, D4, TP6 retired, so nothing else renumbers).
- Feedback resistors moved to JLC basic parts: U1 R1 = 56k (5.02 V), U2 R1 = 33k (3.27 V).
- Power routing (7.2): 12 V along the north edge on F.Cu, 5 V along the north edge on B.Cu and down the west margin to B2/B3, the In2 `+3V3_CARD` plane extended to the shunt. `scripts/power_routes.py` draws these.

Rev 3.5 (2026-11-25) changes, for JLC SMT assembly:

- Power: two TPS565208 bucks from 12 V replace the 78xx module footprints (4.3). U2's enable comes from `+5V_CARD` (Rev 3.6: from `+5V`).
- The card power relay is replaced by a P-channel MOSFET with a 10 ms soft start (4.7). Rev 3.6 removed it.
- A 10 mohm shunt on the card's 3.3 V feed for M14, and eight activity LEDs on the debug nets (4.6).
- Every bought part carries LCSC, Manufacturer and MPN fields. `scripts/jlc_export.py` writes the JLC BOM/CPL and a hand-solder list.

Rev 3.4 (2026-11-25) changes, from the AGP card-edge research (`refs/AGP_CARD_EDGE.md`):

- M5 to M8 now have spec-sourced candidates in `measurements.yaml` (AGP 1.0 Fig 5-1/5-2, AGP 2.0 draft Fig 5-1/5-2/5-8, cross-checked against an independent KiCad card-edge footprint). They are still candidates. The card in hand is the authority.
- The card's handedness is fixed. Looking at side B (the component side) with the edge down, pin 1 is on the left. Only two of the four pin-plan orientations are physically possible (section 6). Pin plan `ja1_pin1far` replaces `ja0_pin1far`, which needed a mirrored card.
- Slot footprint origin is datum W (the 3.3 V key centre), and the slot covers the optional AGP 2.0 retention extension past pin 66 (section 7.1, M9).
- The stems between fingers are 0.41 mm wide with 0.25 mm gaps (0.60 / 0.15 on AGP 1.0 cards), so stem masking before soldering (section 10 step 5) is required, not optional.


Rev 3.3 (2026-11-24) changes, from the reference extraction and Quartus pin check (`refs/REPORT.md`, `fpga/QUARTUS_CHECK.md`):

- Power: two TPS565208 bucks on the board, both from 12 V (12 V to 5 V, 12 V to 3.3 V). The 3.3 V buck is enabled from the switched `+5V_CARD` (section 4.3).
- Card power is switched by a P-channel MOSFET (Rev 3.5, was a relay) under FPGA control, `CARD_PWR_EN`, default off (section 4.7).
- Section 6: input-only pins are used for INTA# and REQ# only where they sit at the slot's pin-1 end of their header. The Nano's two pin-1 corners are diagonally opposite, so the rule as written in 3.2 forced one of them to about 80 mm. No bus signal goes on a JB pin between `AGP_CLK` and the header end.
- Section 8: forwarded clock must lead the data (PLL phase offset), and the PCI clamp diodes are noted.
- Section 12.1: de0n-pidp11-adapter is not a usable geometry source (ribbon-cable adapter). DomesdayDuplicator and the Myriad-RF footprint replace it.

Rev 3.2 folds in an external review of 3.1: `CARD_PGOOD` pull-down and rail bleed, separate enable dividers per buck, pull-up count made explicit (20 nets, five quad arrays), DNP pull-down footprints on the complement strobes, clock length limit relaxed to 60 mm with a rule for which header end it uses, slot pad pullback made a fab-confirmed parameter, and a USB plug clearance check added to M12.

Status: ready for schematic capture. Layout is blocked on the checks in section 3.

Rev 3.1 adds section 12 (open source reference designs) and changes the Nano geometry from "measure from scratch" to "extract from two existing KiCad boards, then validate against the real Nano".

This replaces the Gemini "Rev 2.0" page. The pinout carried over fine. What changed is the mechanical arrangement (the card now sits directly above the Nano), the power input (12 V barrel jack only), the reset and power-up behaviour, and the pull-up values, which now come from the AGP spec.

Things I could not verify from documents are marked **MEASURE** or **UNVERIFIED**. Agents must not invent values for those. If a number is missing, stop and ask.

---

## 1. What this board is

A 2-layer carrier that lets a Terasic DE0-Nano (Cyclone IV EP4CE22) talk to an MSI MS-8816 AGP graphics card (GeForce2 MX, NV11) as a plain 33 MHz PCI target.

- The FPGA is the PCI host. The card is the only device on the bus.
- No level shifters, no bridge chips. Both sides are 3.3 V.
- The card is not plugged into a connector. Its edge fingers pass through a milled slot in the carrier and are soldered directly to pads on both copper layers.
- Power comes from one 12 V wall wart on a barrel jack. The carrier makes 3.3 V and 5 V and also powers the Nano.
- Video comes out of the card's own VGA connector. Nothing video related is on the carrier.

Goal for Rev A hardware: read the card's PCI config space and get vendor 0x10DE back. Everything after that is FPGA work.

### Why 33 MHz should work

The AGP 1.0 spec gives the clock period as 15 ns to 30 ns and says devices must work with any stable clock from 33 MHz to 66 MHz. It also says card makers tie the chip's IDSEL to AD16, and that the card enumerates as a normal PCI device. Passive AGP to PCI slot adapters exist and people run GeForce FX and Radeon cards on them. So this is inside the spec, not a hack on top of it. It is still the biggest unknown for this particular card, so the clock route must be good enough to try 66 MHz as a fallback (section 7.3).

---

## 2. Physical arrangement

The carrier is a "hat" on the Nano. The Nano sits face up underneath, its two 2x20 male headers plug upward into female sockets on the underside of the carrier, and the graphics card stands vertically on top of the carrier, in the gap between the two header rows.

```
                  ┌──────────────────────────┐
                  │   MS-8816 (vertical)     │
                  │                          │
                  └───────────┬┬─────────────┘
   carrier top (F.Cu)  ═══════╡╞═══════════════════   upper finger row soldered here
   carrier bot (B.Cu)  ═══════╡╞═══════════════════   lower finger row soldered here
                    ▓▓        └┘ tab end       ▓▓     2x20 sockets (under carrier)
                    ▓▓                         ▓▓
   DE0-Nano (face up) ═════════════════════════════
                    JP_a                      JP_b
```

Consequences:

1. The slot runs parallel to the Nano's long axis, centred between the two headers. Side A fingers face one header, side B fingers face the other. Signal runs are 10 to 25 mm and never cross the slot.
2. Because the Nano is face up under the carrier, the carrier footprint for the Nano is the Nano's **top view, not mirrored**. The sockets go on the carrier's bottom side. Pin 1 of each socket, seen from above the carrier, must land where pin 1 of the Nano header is seen from above the Nano. Print the layout 1:1 on paper and offer it up to the real Nano before ordering.
3. The card tab pokes out below the carrier into the gap above the Nano. Whatever is on top of the Nano under the slot line must be shorter than the gap minus the protrusion minus 1 mm (see M6, M7).
4. Slide the slot along its length so that pins 26 to 65 (all the AD lines, about 40 mm of the tab) sit alongside the 48 mm of header pins. Pins 1 to 21 are mostly power and no-connects and can overhang the end of the Nano.
5. The carrier is much bigger than the Nano. It carries the power section and supports the whole length of the card. It stands on its own four M3 legs. The Nano hangs underneath on the sockets, plus M3 standoffs if its holes line up (M3).

Outline target: about 100 mm x 180 mm, 1.6 mm FR4, 2 layers, 1 oz. Final size comes from the card length (M9).

---

## 3. Checks that gate layout

Two kinds. **Validate** items have a value that the agent extracts from the reference designs in section 12, and Mike only confirms it against the real part. **Measure** items have no trustworthy source and Mike measures them. All results go in `mech/measurements.yaml`, each with a `source:` field (`reference:<repo>`, `measured`, or `validated`). Every generator script reads that file. No script may hardcode these, and layout may not start while any M1 to M3 entry is still `reference:` only.

### 3.1 Nano geometry: extract, then validate

Terasic publishes no mechanical drawing for the DE0-Nano, but at least two open KiCad boards plug onto it (section 12.1). Procedure:

1. Agent parses the `.kicad_pcb` of both reference boards and pulls out: position and rotation of each 2x20 header, pin 1 location, which header is wired as GPIO-0 and which as GPIO-1, mounting hole positions and drill sizes, board outline.
2. Agent compares the two. Header spacing must agree within 0.05 mm, holes within 0.1 mm. If they disagree, stop and report both values. Do not average.
3. Agent checks whether each reference board sits above the Nano (sockets facing down, like this carrier) or below it. If a reference is the other way up, its footprint is mirrored relative to ours. Record which.
4. Agent writes the values to `measurements.yaml` with `source: reference:<repo>` and generates `mech/nano_check.pdf`: a 1:1 drawing of both header pin fields, pin 1 marked, the four holes, the outline, and a 50 mm scale bar.
5. Mike prints it at 100 percent, checks the scale bar with a ruler, lays the Nano on it face up and confirms the pins and holes land. Then does the two meter checks below. Only then do the entries change to `validated`.

| ID | Item | Type | How Mike confirms |
|----|------|------|------|
| M1 | Centre to centre distance between the two 2x20 headers, and which header (GPIO-0 or GPIO-1) is on which long edge | Validate | Paper overlay, plus one caliper reading across the outer pin rows |
| M2 | Pin 1 corner of each header, seen from above | Validate | Paper overlay, plus continuity from the drawn pin 12 and pin 30 positions to the USB connector shell (both are GND) |
| M3 | Mounting hole positions and diameter | Validate | Paper overlay. Also beep each hole to header pin 12 to decide metal or nylon standoffs |

### 3.2 Everything else: measure

Calipers and a meter. No open design I found covers these.

| ID | Measure | Why | Nominal to sanity check against |
|----|---------|-----|------|
| M4 | Seated gap: Nano top surface to carrier underside, with the actual sockets you will fit | Clearance under slot | about 11 mm |
| M5 | Card thickness at the fingers | Slot width | 1.57 mm +0.18/-0.13 (AGP 2.0 draft Fig 5-8). At the maximum, a 1.87 mm slot leaves 0.06 mm per side |
| M6 | Finger geometry: finger width, pitch along one row, tab total length, positions of both notches, height of the lower row and upper row from the tab edge, and the height of the boundary between rows | Slot footprint | AGP drawings: 1.00 mm pitch (2.0 within a row), fingers 1.09 wide, stems 0.41 with 0.25 gaps, lower row 1.14 to 3.70 mm from the edge, upper row 3.50 to 6.00 min, tab -24.00 to +44.00 mm from the 3.3 V key, keys 1.88 wide, 9.04 deep, 20.00 apart |
| M7 | Which pins are in the row nearest the tab edge on each side. Find A1 and B1 at the bracket end, then note whether odd or even pins are the lower row on side A, and on side B | Decides which layer each pin lands on | Side A even pins upper, side B odd pins upper. Agreed by the AGP 2.0 draft Fig 5-2 (Details A and B) and TeHSiGGi/agp-power-monitor's card-edge footprint. The card itself is still the authority |
| M8 | Which face of the card is side B. Method: pins 2 and 3 are joined together on side B (+5 V). On side A they are not | Orientation of everything | side B is the component face (AGP 1.0 Fig 5-1 note 2). Looking at side B with the edge down, pin 1 (bracket end) is on the left |
| M9 | Card overall length, tab start distance from the bracket end, height of the card's lower edge above the tab edge, tallest component near the lower edge on each face | Carrier outline, keep-outs, support bracket. Also: does the card have the AGP 2.0 retention extension (a second short tab past pin 66, beyond an R1.70 notch, ending 60.10 mm from the 3.3 V key)? The slot covers it by default | none |
| M10 | Continuity on the card: A2 (TYPEDET#) to GND, A1 (+12 V) to anything at all, B2 to the regulator input | 12 V jumper decision, sanity | passive card, 12 V probably unused |
| M11 | Wall wart: plug size, polarity, no-load voltage, rated current | Jack choice, whether 12 V may go to the card | 5.5/2.1 mm, centre positive, 11.4 to 12.6 V, 2 A or more |
| M12 | Tallest thing on top of the Nano between the headers, and whether the 2x13 header and 2-pin power header are on the top or bottom face. Also the height of the 2-pin power header at the USB end, GPIO-1 side: a reference model puts it 10.7 mm tall, which would clear the carrier by about 0.3 mm | Collision with the tab and with the carrier underside | UNVERIFIED |
| M13 | With a USB cable plugged into the Nano: how far the plug and boot stick out past the board edge, and their height above the Nano's top surface | The card tab and the carrier legs must clear the cable at the end where the slot overhangs the Nano | none |
| M14 | Card 3.3 V current, measured at bring-up across the 10 mohm shunt (thermocouple on U2) | whether U2 stays a TPS565208 or moves to a TPS56637 | 4 A continuous is the TPS565208 thermal limit |

---

## 4. Power

### 4.1 Rails

| Net | Source | Load | Design current |
|-----|--------|------|------|
| `+12V_IN` | Barrel jack J1, after fuse and switch | U1, optional card 12 V | 2.5 A |
| `+5V` | U1, TPS565208 12 V to 5 V | Nano VCC_SYS, card B2/B3 (2 A slot limit), U2 enable | 4 A (thermal) |
| `+3V3_CARD` | U2, TPS565208 12 V to 3.3 V (`+3V3_REG`), enabled by `+5V`, through the 10 mohm shunt | Card VCC3.3 and Vddq pins, all bus pull-ups, Vref divider | 4 A wanted (thermal limit, M14) |
| `+12V_CARD` | `+12V_IN` through solder jumper JP1 | Card A1 | 1 A max, default open |
| `NANO_VSYS` | `+5V` through Schottky D3 and jumper JP2 | Nano header pin 11 on both sockets | 0.5 A |
| `GND` | | Everything, one net | |

The AGP slot limits are 6 A on 3.3 V, 2 A on 5 V and 1 A on 12 V. A GeForce2 MX is a small passive card, so 4 A on 3.3 V is generous.

U1 carries the Nano and the card's 5 V. U2 runs from 12 V directly, so the 3.3 V load does not pass through U1. At 4 A out, U2 draws about 1.2 A from 12 V.

### 4.2 Input stage

J1 barrel jack (size per M11), then F1 (3.15 A fuse), then SW1 (slide or rocker rated 3 A at 12 V), then `+12V_IN`. Across `+12V_IN` to GND after the fuse: a unidirectional TVS (SMBJ15A class) which also acts as the reverse polarity crowbar, plus 100 uF 25 V bulk.

If M11 shows the wall wart is unregulated (no-load above 12.6 V), JP1 stays open permanently and the card gets no 12 V.

### 4.3 Regulators

Two TPS565208 synchronous bucks (TSOT-23-6, 5 A, D-CAP2, about 500 kHz, no compensation), both fed from `+12V_IN`: U1 makes `+5V`, U2 makes `+3V3_CARD`. Values follow TI's data sheet Fig 14 and Table 2.

Pins are 1 GND, 2 SW, 3 VIN, 4 VFB, 5 EN, 6 VBST. Each copy has:
- L: 3.3 uH, Changjiang FXL0630-3R3-M (7 x 6.6 mm, Isat about 8.7 A). TI allows 2.2 to 4.7 uH. Ripple at 12 V in is 1.6 A p-p on 5 V and 1.3 A p-p on 3.3 V, so the peak at 4 A is about 4.8 A, inside the 5.3 A minimum valley current limit.
- Input: 2 x 10 uF 25 V 0805 plus 100 nF 0805 placed tight across pins 3 and 1.
- 100 nF 0805 from VBST to SW.
- Output: 3 x 22 uF 25 V 1206. That is 66 uF nominal, about 35 to 45 uF after DC bias, inside TI's 20 to 68 uF range. No feed-forward cap.
- Feedback: VOUT = 0.76 V x (1 + R1/R2), R2 = 10k. R1 = 56k gives 5.02 V (U1) and R1 = 33k gives 3.27 V (U2), both JLC basic parts (Rev 3.6; was 54.9k / 33.2k).
- EN: U1 EN has 10k to `+12V_IN`. U2 EN has 10k to `+5V`, so 3.3 V comes up after 5 V. EN has an internal pull-down of about 245k, rated to 19 V. The pin is never left floating.

Limits and layout:
- VIN is 4.5 to 17 V operating, 19 V absolute maximum. Use a regulated switching 12 V adapter (M11). The SMBJ15A clamps at about 24 V under surge, which is above the 19 V maximum: it only catches short transients.
- At 4 A, heat in the SOT-23-6 sets the limit (theta JA 96 C/W on TI's board), not the 5 A rating. Give each IC large GND and VIN copper on both layers with vias around pin 1, and put a thermocouple on it during bring-up. If `+3V3_CARD` needs 4 A or more continuously, use the TPS56637 (6 A, VQFN-HR, C841386, not yet specified).
- The input loop (C 100 nF across pins 3 and 1, the 10 uF caps just behind) is the loop that matters. Keep the SW copper small: pin 2 to L only, with the bootstrap cap beside it. Route VFB from R1/R2 at the IC, sense VOUT at the output caps, and keep it away from SW and L. VIN, VOUT and GND copper at least 2 mm wide.
- `+3V3_CARD` also carries the 100 uF slot bulk (7.4) and the card's own capacitance, which takes the total past TI's 68 uF table. D-CAP2 is specified stable with low-ripple ceramic outputs, but check the startup and a load step on the scope at bring-up. C at the slot can be left unfitted if needed.

### 4.4 Powering the Nano

Nano header pin 11 is VCC_SYS (5 V in), pin 12 is GND, pin 29 is the Nano's own 3.3 V output, pin 30 is GND. This is the same on both headers.

- `NANO_VSYS` feeds pin 11 on both sockets through D3 (1 A Schottky, carrier to Nano direction) and JP2 (default closed). One switch then powers the Nano and the card together (4.7).
- D3 stops the Nano's USB supply back-feeding the carrier's 5 V rail when only USB is plugged in.
- Pin 29 (Nano 3.3 V) on both sockets is **not connected** to anything on the carrier. The card's 3.3 V and the Nano's 3.3 V are separate rails that only share ground.
- Pins 12 and 30 on both sockets go to GND. That is four ground pins total and all four must be used.

### 4.5 Power good

`CARD_PGOOD` is `+3V3_CARD` through a 10 k series resistor into an input-only FPGA pin (GPIO_x_IN1 on the side B header), with a 47 k pull-down to GND at the FPGA pin. That gives about 2.7 V high and a hard 0 V low when the rail is off. The series value stays at 10 k so that a powered card rail cannot push real current into an unpowered Nano if JP2 is ever open.

`+3V3_CARD` also gets a 470 R bleed resistor to GND (7 mA). Without it, and with no card fitted, the output caps hold the rail up for seconds after switch-off and `CARD_PGOOD` lingers high.

The FPGA design must hold every bus pin in high impedance while `CARD_PGOOD` is low, and should require it to be stable for 10 ms before believing it. This covers the bench case of USB plugged in with the 12 V switch off, and the window while the FPGA configures.

### 4.6 Indicators, test points and current shunt

Three rail LEDs: 12 V, 5 V, 3.3 V (card). Loop test points on every rail, plus three GND loops spread around the board for scope clips.

Eight activity LEDs, one on each debug-header net (DBG0 to DBG7) through 1k to GND. That is about 1.3 mA per pin, which does not bother a logic analyser on J3. The bus itself is far too fast to see directly. The FPGA drives these with pulse-stretched (about 30 ms one-shot) activity: FRAME#, DEVSEL#/TRDY#, REQ#/GNT#/PIPE#/SBA, RST#, INTA#, and PERR#/SERR# latched. The Nano's own eight LEDs face up once it is in its sockets and are free for status too.

Card 3.3 V current shunt (M14): U2's output is `+3V3_REG`, which feeds `+3V3_CARD` through R8, a 2512 footprint. Rev 3.6 builds it as a 0R link (hand-fitted, with D1, to keep both off the JLC extended list); fit the 10 mohm shunt (C393072) instead when M14 is measured. That gives 10 mV/A, so a multimeter across the two test points reads current directly. Route each test point from its own shunt pad (Kelvin connection), not from the plane. U2's feedback senses `+3V3_REG`, so the card sees 40 mV less at 4 A (3.24 V), well inside the 3.3 V +/- 0.3 V limit.

### 4.7 Card power (no switch, Rev 3.6)

The card has no separate power switch. Its 5 V pins (B2/B3) are on `+5V` and its 3.3 V comes from U2, which is enabled from `+5V`. The 12 V switch (SW1) powers the Nano and the card together. Rev 3.5's P-FET switch (Q2, Q1, JP3, `CARD_PWR_EN`) was removed to simplify the board and its routing; the FPGA can no longer power-cycle the card on its own (turn the 12 V off instead).

What keeps this safe:
- Nano and card share `+5V`, so whenever the card is powered the FPGA is powered too (through D3 and JP2). The card's pull-ups cannot back-feed an unpowered FPGA. **Keep JP2 closed**: with JP2 open and USB unplugged, the card would be powered while the FPGA is not.
- While the FPGA configures (a few hundred ms), its I/O is high impedance with weak pull-ups, and `AGP_RST_N`'s 1k pull-down holds the card in reset.
- USB on the Nano with 12 V off: D3 stops USB powering `+5V`, the card stays off, and the FPGA must keep the bus in high impedance while `CARD_PGOOD` is low (4.5).
- `+12V_CARD` stays on JP1, default open. Leave it open unless M10 shows the card needs 12 V.

---

## 5. AGP slot net table

This is the source of truth. Store it as `agp_pins.csv` and generate the schematic symbol, the footprint pad names and the Quartus pin file from it.

Positions 22 to 25 and 42 to 45 do not exist on this card (it has both key notches). No pads there.

Legend: **FPGA** = routed to a Nano GPIO on the same side. **PU** = 10 k pull-up to `+3V3_CARD`. **NC** = pad present, no net, for mechanical support only. Net names are what the schematic uses.

| Pin | Side B signal | Side B treatment | Side A signal | Side A treatment |
|----|----|----|----|----|
| 1 | OVRCNT# | NC | +12V | `+12V_CARD` |
| 2 | +5V | `+5V` | TYPEDET# | test point only |
| 3 | +5V | `+5V_CARD` | GC_DET# / reserved | NC |
| 4 | USB+ | NC | USB- | NC |
| 5 | GND | `GND` | GND | `GND` |
| 6 | INTB# | PU | INTA# | FPGA (input-only pin) + PU, `AGP_INTA_N` |
| 7 | CLK | FPGA via 33 R series, `AGP_CLK` | RST# | FPGA + 1 k pull-**down**, `AGP_RST_N` |
| 8 | REQ# | FPGA (input-only pin) + PU, `AGP_REQ_N` | GNT# | FPGA + PU, `AGP_GNT_N` |
| 9 | VCC3.3 | `+3V3_CARD` | VCC3.3 | `+3V3_CARD` |
| 10 | ST0 | PU | ST1 | PU |
| 11 | ST2 | PU | MB_DET# / reserved | NC |
| 12 | RBF# | PU | PIPE# | PU |
| 13 | GND | `GND` | GND | `GND` |
| 14 | DBI_LO / reserved | NC | WBF# | PU |
| 15 | SBA0 | NC | SBA1 | NC |
| 16 | VCC3.3 | `+3V3_CARD` | VCC3.3 | `+3V3_CARD` |
| 17 | SBA2 | NC | SBA3 | NC |
| 18 | SB_STB | PU | SB_STB# | NC + DNP pull-down |
| 19 | GND | `GND` | GND | `GND` |
| 20 | SBA4 | NC | SBA5 | NC |
| 21 | SBA6 | NC | SBA7 | NC |
| 22 to 25 | key notch | no pad | key notch | no pad |
| 26 | AD31 | FPGA | AD30 | FPGA |
| 27 | AD29 | FPGA | AD28 | FPGA |
| 28 | VCC3.3 | `+3V3_CARD` | VCC3.3 | `+3V3_CARD` |
| 29 | AD27 | FPGA | AD26 | FPGA |
| 30 | AD25 | FPGA | AD24 | FPGA |
| 31 | GND | `GND` | GND | `GND` |
| 32 | AD_STB1 | PU | AD_STB1# | NC + DNP pull-down |
| 33 | AD23 | FPGA | C/BE3# | FPGA |
| 34 | Vddq | `+3V3_CARD` | Vddq | `+3V3_CARD` |
| 35 | AD21 | FPGA | AD22 | FPGA |
| 36 | AD19 | FPGA | AD20 | FPGA |
| 37 | GND | `GND` | GND | `GND` |
| 38 | AD17 | FPGA | AD18 | FPGA |
| 39 | C/BE2# | FPGA | AD16 | FPGA (this is also the card's IDSEL) |
| 40 | Vddq | `+3V3_CARD` | Vddq | `+3V3_CARD` |
| 41 | IRDY# | FPGA + PU | FRAME# | FPGA + PU |
| 42 to 45 | key notch | no pad | key notch | no pad |
| 46 | DEVSEL# | FPGA + PU | TRDY# | FPGA + PU |
| 47 | Vddq | `+3V3_CARD` | STOP# | FPGA + PU |
| 48 | PERR# | FPGA + PU | PME# | NC |
| 49 | GND | `GND` | GND | `GND` |
| 50 | SERR# | FPGA + PU | PAR | FPGA |
| 51 | C/BE1# | FPGA | AD15 | FPGA |
| 52 | Vddq | `+3V3_CARD` | Vddq | `+3V3_CARD` |
| 53 | AD14 | FPGA | AD13 | FPGA |
| 54 | AD12 | FPGA | AD11 | FPGA |
| 55 | GND | `GND` | GND | `GND` |
| 56 | AD10 | FPGA | AD9 | FPGA |
| 57 | AD8 | FPGA | C/BE0# | FPGA |
| 58 | Vddq | `+3V3_CARD` | Vddq | `+3V3_CARD` |
| 59 | AD_STB0 | PU | AD_STB0# | NC + DNP pull-down |
| 60 | AD7 | FPGA | AD6 | FPGA |
| 61 | GND | `GND` | GND | `GND` |
| 62 | AD5 | FPGA | AD4 | FPGA |
| 63 | AD3 | FPGA | AD2 | FPGA |
| 64 | Vddq | `+3V3_CARD` | Vddq | `+3V3_CARD` |
| 65 | AD1 | FPGA | AD0 | FPGA |
| 66 | Vrefcg | 1.32 V divider (1.5 k over 1.0 k from `+3V3_CARD`) + 100 nF | Vrefgc | NC |

Counts, for the ERC check: 25 FPGA signals on side A, 24 on side B, plus `CARD_PGOOD` and `CARD_PWR_EN` on the side B header for 26 (Rev 3.6: `CARD_PWR_EN` is now a spare pin). Each Nano header has 34 bidirectional pins and 2 input-only pins (header pins 1 and 3), so both sides fit with spares.

### 5.1 Notes on the table

- **Pull-ups are 10 k to `+3V3_CARD`.** The AGP spec says 4 k minimum, 8.2 k typical, 16 k maximum, to Vddq. Rev 2.0's 4.7 k and 10 k mix is replaced by one value. Rev 3.6: 10 k rather than 8.2 k because the 10 k quad array (C29718) is a JLC basic part and the 8.2 k one is extended; 10 k is well inside the range. There are **20 pulled-up nets**: 12 on side B (INTB#, REQ#, ST0, ST2, RBF#, SB_STB, AD_STB1, IRDY#, DEVSEL#, PERR#, SERR#, AD_STB0) and 8 on side A (INTA#, GNT#, ST1, PIPE#, WBF#, FRAME#, TRDY#, STOP#). That is five quad 0603 arrays, three on the B side of the slot and two on the A side. Single 0603s are fine anywhere an array makes the routing awkward, especially near B7 (CLK).
- **Complement strobes get unpopulated pull-down footprints.** AD_STB0#, AD_STB1# and SB_STB# (A59, A32, A18) only exist for 4x transfers, which this board never does, so they are left floating by default. The NV11 is an AGP 2.0 part though, so each gets a DNP 0603 footprint to GND. Whether to fit them is decided by the section 12.2 diff.
- **RST# has a 1 k pull-down.** The card must sit in reset while the FPGA is unconfigured or unpowered. 1 k is low enough to beat the Cyclone IV configuration-time weak pull-ups.
- **GNT# has a pull-up** so the card never sees a grant while the FPGA is unconfigured.
- **TYPEDET# is left open.** If M10 finds it grounded, that only means the card is also happy at 1.5 V. A card with both notches has to accept 3.3 V Vddq, so the design does not change.
- **VCC3.3 and Vddq are the same net here.** 3.3 V signalling throughout.
- **AD16 needs nothing special.** IDSEL is internal to the card. A type 0 config cycle with AD16 high selects it.

---

## 6. Nano interface

- Two 2x20, 2.54 mm female sockets on the carrier **bottom** face. Standard 8.5 mm body unless M4 and M12 force a taller stacking type.
- **Handedness.** The card can only enter the carrier one way round for a given direction of pin 1. Viewed from above with the card standing up through the carrier, side A on the -y side (KiCad axes) puts pin 1 at -x, and side A on +y puts pin 1 at +x. With GPIO-0 on +y, the possible pin plans are `ja0_pin1usb` and `ja1_pin1far`. `plan_pins.py` marks the other two as impossible and `gen_schematic.py` refuses them. The baseline is `ja1_pin1far`, because it keeps the overhanging pins 1 to 21 away from the USB plug (M13).
- Which Nano header serves side A and which serves side B is decided by M1 and M8. Whichever header physically faces side A gets all side A signals. Call them `JA` and `JB` in the schematic until then.
- Within a side, pin assignment is free. Assign so that nothing crosses, then export the result. `scripts/plan_pins.py` does this for every orientation still open. Fixed constraints only:
  - `CARD_PGOOD` on an input-only pin of JB (header pin 1 or 3).
  - `AGP_INTA_N` on an input-only pin of JA, and `AGP_REQ_N` on the other input-only pin of JB, **only if** that pin is at the end of its header nearest the slot's pin 1 end. Otherwise they go on ordinary I/O pins in order with the rest. The Nano's pin-1 corners are diagonally opposite (GPIO-0 pin 1 at the USB end, GPIO-1 pin 1 at the far end), so in every orientation exactly one header has its input-only pins at the wrong end. Forcing the signal there costs about 80 mm and a crossing of the whole bus.
  - `AGP_CLK` on a JB pin adjacent to a ground pin (header pins 12 or 30 are GND, so pins 10, 14, 28 or 32 are the neighbours). Use the pair at whichever end of JB is nearest the slot's pin 1 end. B7 sits about 19 mm beyond pin 26, outside the header span, so the wrong end adds 25 mm to the clock. Each header has a ground pin about 13 mm in from both ends, so either Nano orientation works. The agent just has to pick the right pair once M1, M2 and M8 are in.
  - No bus signal on a JB pin between `AGP_CLK` and the header end nearest B7. Those pins are free for slow signals: `CARD_PWR_EN` went there (spare since Rev 3.6).
- Spare GPIOs: bring eight unused JA pins to a 2x5 debug header (8 signals, 2 GND) on the carrier top face, clear of the card. Each also drives an activity LED (4.6).

---

## 7. Layout rules

### 7.1 Slot footprint

Generated by `scripts/gen_agp_slot.py` from `measurements.yaml` and `agp_pins.csv`. Output is one `.kicad_mod`.

- Footprint origin is datum W of the AGP drawings, the centre line of the 3.3 V key notch. Pin n sits at x = (n - 23.5) mm. Rotate the footprint, never mirror it (section 6, handedness).
- One continuous routed slot on Edge.Cuts, not plated. Width = M5 + 0.30 mm. Length = tab length from M6 + 0.5 mm, including the retention extension unless M9 shows the card has none. Ends are full radius.
- Four pad rows: side A on F.Cu, side A on B.Cu, side B on F.Cu, side B on B.Cu. Each row is on 2.0 mm pitch. The F.Cu and B.Cu rows on the same side are offset by 1.0 mm. Which pins are on which layer comes from M7. Expose it as a parameter per side.
- Pad size nominal 1.39 mm x 2.8 mm (finger 1.09 + 0.3), long axis perpendicular to the slot. Final width = finger width from M6 + 0.3 mm, capped so the gap between pads in a row is at least 0.6 mm.
- Pad edge sits back from the slot edge by `slot_pullback`, a parameter in `measurements.yaml`. Default 0.20 mm. Do not run copper to the routed edge, the fab will either reject it or tear it. Many 2-layer fabs want 0.25 to 0.30 mm copper to a routed edge by default and will clip or query anything tighter, so confirm the chosen fab's minimum and set the parameter before generating the footprint. With the 0.15 mm slot clearance per side, even 0.30 mm leaves a 0.45 mm gap that a fillet still bridges.
- SMD pads, not through-hole. Paste layer off. Mask opening = pad + 0.05 mm. Keep a mask dam between neighbours.
- Pad names are `A1` to `A66` and `B1` to `B66`, skipping 22 to 25 and 42 to 45.
- Silkscreen: `A` and `B` side labels, a pin 1 marker at the bracket end, pin numbers at 1, 21, 26, 41, 46, 66.

The carrier's vertical position on the card is set by M6: the carrier's mid-plane sits on the boundary between the upper and lower finger rows, so the top fillet lands on the upper row and the bottom fillet on the lower row. If M6 shows the two rows do not straddle 1.6 mm cleanly, stop. That is a design change, not a tweak.

### 7.2 Net classes

| Class | Nets | Width | Clearance | Notes |
|----|----|----|----|----|
| `PWR_3V3` | `+3V3_CARD` | pour, or 2.0 mm minimum | 0.25 mm | Feed the slot from both ends. Two vias per layer change, 0.4 mm drill |
| `PWR_5V` | `+5V`, `NANO_VSYS` | 1.0 mm | 0.25 mm | `+5V` 1.0 mm to the slot (the north/west run) |
| `PWR_12V` | `+12V_IN`, `+12V_CARD` | 1.5 mm | 0.3 mm | |
| `CLK` | `AGP_CLK` | 0.25 mm | 0.5 mm | Under 60 mm, no vias, no stubs. 40 mm was not achievable with B7 outside the header span |
| `BUS` | all other FPGA signals | 0.2 mm | 0.2 mm | Under 60 mm, 0 vias preferred, 1 allowed |
| `PULL` | pull-up stubs | 0.2 mm | 0.2 mm | Stub from bus trace to resistor under 10 mm |

No length matching. At 33 MHz, and at 66 MHz over these distances, it does not matter.

### 7.3 Clock

- 33 R series resistor within 5 mm of the socket pin (source end), not at the slot.
- Route beside a ground trace or over unbroken ground pour for the full length.
- B7 is flanked by B5 (GND) two positions away. Put a ground via pair next to the CLK pad.
- This route is what makes a 66 MHz retry possible, so treat it as the most important trace on the board.

### 7.4 Ground and decoupling

- GND pour on both layers, stitched every 10 mm, and around the slot on both sides.
- 100 nF 0603 at every card power pin group, within 5 mm of the pad: pins 9, 16, 28, 34, 40, 47, 52, 58, 64 on `+3V3_CARD` (one cap per position, alternating between the A and B sides of the slot, except position 47 which is power on side B only so its cap goes on the B side), one at B2/B3 on `+5V`, one at A1 on `+12V_CARD`.
- 100 uF bulk on `+3V3_CARD` within 20 mm of the slot.
- Signals run without vias because the socket pins are through-hole and reach both layers. Power and ground do use vias.

### 7.5 Placement and keep-outs

- Under the card's lower edge, for the card's full length (M9): nothing taller than the gap between the card edge and the carrier, less 1 mm. In practice 0603 passives only.
- On the card's component face side: nothing taller than 3 mm within 25 mm of the card plane. On the back face: within 6 mm.
- Bucks, inductors, jack, switch, bulk caps: all at the far end of the board from the Nano, and off to one side of the card plane.
- Pull-up arrays: between the slot and the sockets if M1 leaves room, otherwise just outside the sockets on the same nets.
- Card support: no dedicated hole on this revision (H5 dropped in Rev 3.6); support the card from the leg holes or an external bracket (M9). The solder joints must not carry the card's weight or any leverage from the VGA cable. Add a second support at the far end of the card if it overhangs.
- Four M3 corner holes for legs. Leg length = Nano stack depth below the carrier + 5 mm.
- If the card's bracket is left on, the carrier edge at the pin 1 end must stop short of it. Otherwise remove the bracket.

### 7.6 Fab

4 layers (In1 GND, In2 +3V3_CARD/GND), 1.6 mm, 1 oz outer, ENIG (exposed-copper art, soldered slot pads), min track 0.15 mm, gap 0.2 mm, min drill 0.3 mm, routed slot per 7.1. `scripts/fab_export.py` writes the whole package to fab/ (order settings in fab/README.md). Flag the slot explicitly in the order notes so it is not treated as a mistake.

---

## 8. FPGA constraints the board assumes

These are not board features, but the board is only safe if the FPGA design follows them.

- I/O standard 3.3-V LVTTL, 8 mA drive, fast input and output registers on every bus pin.
- All bus outputs high impedance while `CARD_PGOOD` is low.
- `AGP_CLK` from a PLL, 33.33 MHz to start. Run it for at least 1 ms before releasing reset (the AGP spec allows the card's PLL 1000 us to lock).
- Hold `AGP_RST_N` low for at least 100 ms after `CARD_PGOOD` goes high.
- Wait 2^25 clocks (about one second at 33 MHz) after releasing reset before the first config access.
- Drive `AGP_GNT_N` high permanently. The FPGA is the only master.
- Power-up order: FPGA configured, bus tri-stated and `AGP_RST_N` low, then wait for `CARD_PGOOD` (10 ms stable; the card is powered with the Nano, Rev 3.6), then the clock and reset timing above. Power-cycle the card with the 12 V switch.
- Forward `AGP_CLK` through a DDIO output register from a second PLL output that leads the logic clock by about 2 ns. With no lead, output hold at the card fails by about 0.4 ns. Inputs then need a 2-cycle setup / 1-cycle hold multicycle constraint. `scripts/quartus_pincheck.py` holds a working SDC (33 and 66 MHz both close).
- Quartus enables the PCI clamp diode on these pins by default. Leave it on; it is the reason the card must not be powered while the FPGA is off, which the shared `+5V` (and JP2 closed) ensures.
- First test: type 0 config read of register 0x00 with AD16 high. Expect 0x011010DE or 0x011110DE (vendor 0x10DE, device 0x0110 or 0x0111).

`scripts/export_qsf.py` writes the pin assignments from the KiCad netlist, so the `.qsf` can never drift from the board.

For the PCI master itself, start from the OpenCores PCI bridge (section 12.3) in host mode instead of writing one from scratch.

---

## 9. Division of work

### Human (Mike)

1. Validate `mech/nano_check.pdf` against the real Nano (section 3.1).
2. Section 3.2 measurements into `measurements.yaml`.
3. Paper 1:1 check of the slot footprint against the real card, then print `mech/testfit/carrier_testfit_fdm.stl` (`scripts/gen_testfit_stl.py`): fit the sockets and the Nano, push the card through the slot, and check the finger rows land on the pad marks (upper row at the top face, lower row at the bottom face). Status 2026-11-25: FDM print done, sockets and Nano fit well; card part pending (no card yet).
4. Assembly and bring-up.

### Claude Code

0. Clone the section 12 references into `refs/` (git-ignored). Run `scripts/extract_refs.py` to produce the Nano geometry comparison, the AGP pinout cross-check against `agp_pins.csv`, and `mech/nano_check.pdf`. Write findings to `refs/REPORT.md`, including any disagreement between sources. Nothing from `refs/` is copied into the project. Several of these have no stated licence, so they are for reading and checking only.
1. Repo skeleton:
   ```
   spec/            this file, agp_pins.csv
   mech/            measurements.yaml, nano_check.pdf
   refs/            cloned reference designs (git-ignored), REPORT.md
   scripts/         extract_refs.py, gen_agp_slot.py, gen_nano_footprint.py, export_qsf.py, check_netlist.py,
                    render_pngs.py (PNG of everything after each generator run), gen_testfit_stl.py
   kicad/           project, schematic, custom symbol and footprint libs
   fpga/            pins.qsf (generated)
   ```
2. `agp_pins.csv` transcribed from section 5, then a test that counts: 25 side A FPGA nets, 24 side B, 17 `+3V3_CARD` pads, 2 `+5V`, 1 `+12V_CARD`, 16 GND pads, 0 pads at 22 to 25 or 42 to 45.
3. Symbols: AGP slot (from the CSV), DE0-Nano (two 2x20 units, power pins flagged, pin 29 marked no-connect).
4. Footprints from the generator scripts. Refuse to run if any required measurement is missing.
5. Schematic: power input, two TPS565208 bucks, card power P-FET, Nano sockets, slot, pull-ups, Vref divider, LEDs, test points, debug header. (Rev 3.3: CopperPilot generates schematic and PCB from a brief written by Claude Code; Claude Code then checks the result against this spec.)
6. `check_netlist.py`: every row of the CSV matches the netlist, there are exactly 20 PU nets and each has exactly one 10 k (`PU`) to `+3V3_CARD`, `CARD_PGOOD` has one 10 k series and one 47 k to GND, no card switch parts and no `+5V_CARD` / `CARD_PWR_EN` nets (Rev 3.6), `AGP_RST_N` has exactly one 1 k to GND, Nano pin 29 has no net, `AGP_CLK` has exactly one series resistor.
7. ERC clean, then hand the netlist, footprints, board outline, keep-outs and net classes to layout.

### CopperPilot

1. Placement inside the outline, honouring section 7.5. The slot footprint and the two sockets are fixed and locked before it starts.
2. Routing per section 7.2 to 7.4. `AGP_CLK` first, then `BUS`, then power.
3. JA and JB pin swapping is allowed within a header, subject to the fixed constraints in section 6. Swaps must be written back to the schematic.

### Back to Claude Code

DRC clean with `kicad-cli`, re-run `check_netlist.py`, generate `pins.qsf`, gerbers, BOM, and a 1:1 PDF of both copper layers for the paper check.

---

## 10. Bring-up order

1. Bare board, no Nano, no card. Power on. Check 12 V, 5 V, 3.3 V on the test points and ripple on a scope. Load each buck with a resistor to at least half its design current for five minutes.
2. Beep every adjacent pad pair at the slot for shorts. Check `+3V3_CARD`, `+5V` and `+12V_CARD` to GND.
3. Fit the Nano only. Check it boots from carrier power with JP2 closed, and from USB with the 12 V switch off. Confirm the carrier's 5 V rail stays at 0 V in the USB-only case.
4. Load a test bitstream that toggles every bus pin slowly. Scope each pad at the slot. Confirm `AGP_RST_N` sits low with the FPGA unconfigured.
5. Prepare the card: clean the fingers with IPA. Mask the stems with UV solder mask: lower-row stems where they pass between upper-row fingers above the carrier, and upper-row stems between lower-row fingers below it. The gap from a stem to the next finger is 0.25 mm (0.15 mm on AGP 1.0-era cards), so an unmasked fillet will bridge. Mask any card components that sit close to the carrier.
6. Solder the card. Top row first, check for bridges under magnification, then the bottom row. Fit the support bracket before anything else touches the card.
7. Beep adjacent pads again. Re-check the rails to GND.
8. Power on with a bench supply current limited to 1.5 A at 12 V if you have one. Note idle current. Feel for heat.
9. Run the config read. If nothing answers at 33 MHz, try 66 MHz before suspecting the wiring.

---

## 11. Open questions

0. M14, the card's real 3.3 V current. The TPS565208 in SOT-23-6 is thermally limited near 4 A. If the card needs more, U2 becomes a TPS56637.
1. M7, the row parity, is the one that can silently wreck the board. The footprint generator takes it as a parameter for that reason.
2. Whether this specific card's bus logic is happy at 33 MHz. The spec says it must be. A real card may differ.
3. Whether the Nano has anything tall on its top face under the slot line (M12). If it does, the fallback is taller stacking sockets or sliding the slot along.
4. A real AGP connector would remove the soldering risk and make the card swappable. A 3.3 V keyed or universal connector accepts this card. They can still be bought: a commenter on the sdz-mods adapter page cites JLCPCB part C4786675, with limited stock, and the author says Farnell sometimes has them. It is not the baseline because the slot approach was the brief, but the pinout, power and Nano sections of this spec apply unchanged if you go that way, and the sdz-mods and 440BX designs in section 12.2 would give you the footprint.

---

## 12. Open source reference designs

I have read the project pages for these, not the design files. Treat every footprint and dimension in them as a claim to check, which is what `extract_refs.py` and section 3.1 are for.

### 12.1 Boards that plug onto a DE0-Nano

| Project | What it is | What we take from it |
|----|----|----|
| [desaster/de0n-pidp11-adapter](https://github.com/desaster/de0n-pidp11-adapter) | Adapter from the DE0-Nano to the PiDP-11 front panel. KiCad `.kicad_pcb`, footprint folder, gerbers | **Not usable (Rev 3.3).** It connects to GPIO-1 by ribbon cable, so it has no Nano geometry. Replaced by [Domesday86/DomesdayDuplicator](https://github.com/Domesday86/DomesdayDuplicator) (a KiCad board that sits on the Nano, headers only) and the Myriad-RF `TH_DEO_NANO_NOJ5` footprint in [myriadrf/component-libraries](https://github.com/myriadrf/component-libraries) |
| [bkw777/rgb2vga](https://github.com/bkw777/rgb2vga) | 15 kHz RGB to VGA converter built on a DE0-Nano. KiCad schematic and layout in the `PCB` directory | Second, independent geometry source for the cross-check |
| [Myriad-RF DE0-Nano interface board](https://wiki.myriadrf.org/DE0-Nano_Interface_Board_Connections) | Open hardware RF interface board that sockets the Nano | Header pin table: pin 11 VCC_SYS, 12 GND, 29 VCC3P3, 30 GND. Already used in section 4.4 |
| [JacGoudsmit/P1V](https://github.com/JacGoudsmit/P1V) | Propeller 1 core ported to the DE0-Nano | Header pin to FPGA pin tables, as a check on `export_qsf.py` |

Not usable: `fm4dd/pmod2nano` is for the DE0-Nano-SoC, a different board with a different header layout. There is also an "Extension board for De0-Nano" listed under GitHub's `de0-nano` topic that I could not open. Worth a look at https://github.com/topics/de0-nano as a third source.

### 12.2 AGP hardware

| Project | What it is | What we take from it |
|----|----|----|
| [sdz-mods PCI to AGP adapter](https://sdz-mods.com/index.php/2020/06/22/pci-to-agp-adapter/) | A working adapter that runs AGP cards from a PCI slot. Archive `AGP_PCI_ADAPTER_V1_A01.zip` with schematic, PCB, gerbers and BOM. Tested with Voodoo 3, 4 and 5, Banshee, TNT2 and i740, and reported good to at least 95 MHz PCI clock. EDA format and licence not stated | The closest thing to this project that exists. Cross-check our net table against its schematic: which AGP pins it wires to PCI, pull-up values, how it treats ST, RBF#, WBF#, PIPE#, the strobes, TYPEDET# and Vref. Also an AGP connector footprint. Note it uses level shifters for 5 V PCI slots, which we do not need |
| [raszpl/440BX](https://github.com/raszpl/440BX) | Intel 440BX reference motherboard schematic redrawn in KiCad. Needs a recent KiCad build | AGP slot symbol and the chipset-side wiring of a real AGP 1.0 host: pull-ups, Vref, clock termination |
| [AmrikSadhra/triatomic](https://github.com/AmrikSadhra/triatomic) | Voodoo3 Linux driver project with an AGP to PCI adapter built from a PCI riser and a universal AGP slot. Has an AGP to PCI pinout document under `hw/doc/` | A second pin mapping to diff against section 5, and bring-up notes for reading config space from an AGP card over PCI: vendor ID read first, then set the memory and I/O enable bits in the command register |
| [AGP 1.0 and 2.0 (preliminary draft) specifications](https://www.dcs.ed.ac.uk/home/ecole/agp.html) | Intel AGP interface specs, PDFs. Local copies in `refs/agp_docs/` (git-ignored) | Card-edge mechanicals: AGP 1.0 Fig 5-1/5-2 (p.90), AGP 2.0 draft Fig 5-1/5-2 (p.196-197) and Fig 5-8 bevel and thickness (p.203). Source of the M5 to M8 candidates |
| [TeHSiGGi/agp-power-monitor](https://github.com/TeHSiGGi/agp-power-monitor) | AGP riser with power monitoring, KiCad, GPL-3.0. Has an AGP universal card-edge footprint (`hardware/lib/agp_edge.pretty/edge_universal.kicad_mod`) | Independent check of finger rows, parity and notch positions. Its pitch is 0.995 mm, a bug its README acknowledges, so do not copy the geometry |
| [Vogons thread: AGP to PCI adapters](https://www.vogons.org/viewtopic.php?t=76665) | Long design discussion behind the sdz-mods adapter | Field reports of which cards work. One user lists Voodoo3, FX5500, FX5600, 9600XT and 7600GS as working. Another reports GeForce cards giving a black screen after driver install on a different, older adapter. That is a driver stage problem, later than our config read goal, but it is the evidence against assuming a GeForce will be painless |

`extract_refs.py` must produce a three-way diff of AGP pin to signal mapping: section 5 of this spec, the sdz-mods schematic, and the triatomic pinout document. Any pin where they disagree goes in `refs/REPORT.md` and blocks schematic sign-off until resolved against the AGP spec.

The report must also answer these specifically, from the sdz-mods and 440BX schematics:

1. What is done with AD_STB0#, AD_STB1# and SB_STB#: pulled down, pulled up, or left open. This decides whether the DNP pull-downs in section 5.1 get fitted.
2. Pull-up values and which rail they go to.
3. Treatment of ST[2:0], RBF#, WBF#, PIPE#, TYPEDET# and both Vref pins.
4. Any series termination on CLK and its value.

I found no open design that solders a card into a milled slot, and none that drives an AGP card from a DE0-Nano or any other FPGA dev board. The slot footprint is new work.

### 12.3 PCI logic for the FPGA

| Project | What it is | What we take from it |
|----|----|----|
| [OpenCores PCI bridge](https://opencores.org/projects/pci) | Verilog bridge between Wishbone and 32-bit PCI. Supports host bridging and configuration read and write. Generic code apart from RAM primitives | The PCI master. Wishbone side driven by a small state machine or a soft CPU |
| [OpenCores pci_mini](https://opencores.org/projects/pci_mini) | Minimal PCI target to Wishbone bridge | Not a host, but a short readable example of PCI signal timing, useful as a simulation model of the card end |

---

## 13. References

- AGP Interface Specification 1.0 (clock range, pull-up table, pin list, IDSEL note): https://www.dcs.ed.ac.uk/home/ecole/agp/agp10.pdf
- AGP pinout and slot power limits: https://en.wikipedia.org/wiki/Accelerated_Graphics_Port
- DE0-Nano user manual v1.9 (power options, GPIO tables): https://www.physics.wisc.edu/courses/home/spring2023/623/Altera-DEO_reference/DE0_Nano_User_Manual_v1.9.pdf
- DE0-Nano header power pin numbers (11, 12, 29, 30): https://wiki.myriadrf.org/DE0-Nano_Interface_Board_Connections
- Slot-mounted daughterboard pad advice: https://forum.kicad.info/t/footprint-for-daughterboard-mounted-vertically-in-slot-best-method/26396
- AGP to PCI adapter experience: https://www.vogons.org/viewtopic.php?p=1000653
