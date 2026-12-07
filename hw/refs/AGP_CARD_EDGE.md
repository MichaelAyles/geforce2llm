# AGP card edge: research findings (2026-11-25)

The aim was the geometry of the AGP card's gold fingers, for the slot footprint (spec 7.1) and for M5 to M9. The values are in `mech/measurements.yaml` as `agp_spec` candidates. Every one of them is to be confirmed on the actual GeForce2 MX (spec 3.2).

## Sources

| Source | What it gave | Local copy (git-ignored) |
|---|---|---|
| AGP Interface Specification Rev 1.0 (Intel, 31 July 1996), Fig 5-1 card edge, Fig 5-2 finger layout (p.90), Fig 5-3 bevel | Tab length and key position, finger widths, row heights, side B only | `refs/agp_docs/agp10.pdf` |
| AGP Interface Specification Rev 2.0, preliminary draft (Intel, 10 December 1997), Fig 5-1 ATX card (p.196), Fig 5-2 Details A and B (p.197), Fig 5-8 bevel (p.203) | Both sides' finger layout, revised row heights and stems, card thickness tolerance, retention extension | `refs/agp_docs/agp2_draft.pdf` |
| [TeHSiGGi/agp-power-monitor](https://github.com/TeHSiGGi/agp-power-monitor) `hardware/lib/agp_edge.pretty/edge_universal.kicad_mod` (GPL-3.0) | An independent KiCad AGP universal card-edge footprint from a working riser | not kept |

Both PDFs come from https://www.dcs.ed.ac.uk/home/ecole/agp.html. They were read as rendered figures, because the drawings are vector art with no text layer.

No other open-source AGP card-edge footprint turned up. KiCad's `Connector_PCBEdge` library has PCI and PCIe but not AGP. Every other AGP footprint found (`raszpl/440BX`, `schenkmi/electronic-retro-computing-projects`, `O3S7/at586-ss7`) is the motherboard slot, not the card edge.

## Geometry (datum W = centre line of the 3.3 V key, heights from the card's bottom edge)

| Item | AGP 1.0 | AGP 2.0 draft | power-monitor footprint | Used |
|---|---|---|---|---|
| Pitch | 1.00 | 1.00 | 0.995 (README: "a bit offset", known bug) | 1.00 |
| Pin n position | B21 and B26 are 2.50 from W | same, both sides | | x = n - 23.5 |
| Finger width | 62X 1.09 +/-0.05 | 62X 1.09 +/-0.05 | 1.09 | 1.09 |
| Stem width / gap to next finger | (0.60) / 0.15 | 62X 0.41 +/-0.05 / (0.25) | 0.60 | 0.41 / 0.25 |
| Lower (near-edge) row, wide part | 1.14 to 3.91 max | 1.14 to 3.70 max | 1.17 to 3.79 | 1.14 to 3.70 |
| Upper row, wide part | 3.76 min to 7.00 | 3.50 min to 6.00 min | 3.94 to 7.03 | 3.50 to 6.00 |
| Tab ends from W | -24.00 / +43.99 (total 68.00) | -23.68 / +44.00 | -24.0 / +44.0 | -24.00 / +44.00 |
| 3.3 V key notch | 1.88 +/-0.05 wide, 9.14 deep, full radius | 1.88 +/-0.05, 9.04 min | 1.88, 9.14 | 1.88, 9.04 |
| 1.5 V key notch (pins 42 to 45) | n/a (3.3 V only in 1.0) | pin table only | centred 20.0 from W | +20.00 |
| Retention extension | none | R1.70 notch centred at +45.70, then tab to +60.10 | none | slot covers it, per M9 |
| Card thickness | 1.57 (0.062") | 1.57 +0.18 / -0.13 | | 1.57 |
| Edge bevel | | 70 deg +/-2, 1.14 high | not modelled | |

## Rows and sides

- **Parity** (which pins sit in the upper row, far from the edge): **side A even, side B odd**. In AGP 2.0 Detail A (drawn from the solder side, so mirrored), A21 is near-edge and A26 is upper. In Detail B and in AGP 1.0, B21 is upper and B26 is near-edge. The power-monitor footprint agrees: A1 is near-edge, A2 upper, B1 upper, B2 near-edge.
- **Component side is B.** AGP 1.0 Fig 5-1 note 2 says "near side = component side B (shown)", and AGP 2.0 Detail B is "as viewed from component side".
- **Handedness.** Looking at side B with the edge down, pin 1 (the bracket end) is on the left. The power-monitor footprint has B pins on F.Cu, the edge at the bottom and pin 1 on the left, which matches.

## Consequences for this design

1. **Pin plan.** With the card standing up through the carrier and its edge pointing down, the top view fixes which way pin 1 runs once you choose which header side A faces. `ja0_pin1far`, the plan the schematic used, needed a mirrored card. The schematic now uses `ja1_pin1far`: side A faces GPIO-1 and pin 1 is at the far end, away from the USB plug. `plan_pins.py` marks `ja0_pin1far` and `ja1_pin1usb` as impossible.
2. **Carrier height on the card.** The rows overlap in height (lower up to 3.70, upper from 3.50), so a 1.6 mm carrier centred at 3.70 from the edge has 1.76 mm of lower row exposed below it and at least 1.5 mm of upper row above it. That straddles cleanly, which is spec 7.1's go/no-go. Check it on the card.
3. **Bridging.** Every finger has a stem running through the other row's zone, 0.25 mm from the neighbouring finger (0.15 mm on 1.0-era cards). A top-face fillet sits 0.25 mm from another net's gold. Masking the stems (spec 10, step 5) is mandatory.
4. **Slot clearance.** A 1.87 mm slot (M5 nominal + 0.30) takes a maximum-thickness card (1.75 mm) with 0.06 mm per side. Measure M5 before ordering.
5. **Slot length.** With the retention extension the tab is 84.1 mm, not 68 mm. The slot covers it by default. Use `gen_agp_slot.py --no-retention-ext` if the card has no extension (M9), or trim the extension off the card.

## Outputs

- `kicad/lib/geforce2llm.pretty/AGP_Slot_PROVISIONAL.kicad_mod`, from `gen_agp_slot.py --provisional agp_spec`
- `kicad/lib/3dmodels/AGP_Card_Tab.step`: card tab, notches and fingers on both faces, placed at the chosen carrier height
- `mech/testfit/carrier_testfit_{fdm,exact}.stl`: a printable plate to test fit the card, sockets and Nano
- `renders/`: PNGs of all of the above
