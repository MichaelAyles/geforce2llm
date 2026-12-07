#!/usr/bin/env python3
"""Generate kicad/lib/geforce2llm.kicad_sym: AGP_Slot (units A, B) and DE0-Nano (units GPIO-0, GPIO-1).

AGP_Slot comes from spec/agp_pins.csv: pin number = pad name (A1..B66), pin name = card signal,
all pins passive (they are card fingers; the card is the driver, not this symbol).
DE0-Nano comes from spec/de0nano_headers.csv: pin numbers `<header>_<pin>` match the footprint
pads; VCC_SYS and GND are power inputs, VCC3P3 (pin 29) is no_connect (spec 4.4), the input-only
pins are inputs and the rest bidirectional.
"""
import csv
import pathlib

ROOT = pathlib.Path(__file__).resolve().parents[1]
OUT = ROOT / "kicad" / "lib" / "geforce2llm.kicad_sym"
G = 2.54


def q(s):
    return '"' + str(s).replace("\\", "\\\\").replace('"', '\\"') + '"'


def prop(name, value, x, y, hide=False):
    h = " (hide yes)" if hide else ""
    return f'\t\t(property {q(name)} {q(value)} (at {x:.2f} {y:.2f} 0) (effects (font (size 1.27 1.27)){h}))\n'


def pin(etype, x, y, ang, name, number, length=G * 2):
    return (f'\t\t\t(pin {etype} line (at {x:.2f} {y:.2f} {ang}) (length {length:.2f})'
            f' (name {q(name)} (effects (font (size 1.27 1.27))))'
            f' (number {q(number)} (effects (font (size 1.27 1.27)))))\n')


def unit_block(sym, unit, pins_left, pins_right, title, width=G * 12):
    """pins_*: list of (etype, name, number). Left pins point right into the body, right pins point left."""
    n = max(len(pins_left), len(pins_right))
    top = G * 2
    bottom = -G * (n + 1)
    s = [f'\t\t(symbol "{sym}_{unit}_1"\n']
    s.append(f'\t\t\t(rectangle (start {-width / 2:.2f} {top:.2f}) (end {width / 2:.2f} {bottom:.2f})'
             f' (stroke (width 0.254) (type default)) (fill (type background)))\n')
    s.append(f'\t\t\t(text {q(title)} (at 0 {G:.2f} 0) (effects (font (size 1.27 1.27))))\n')
    for i, (et, nm, num) in enumerate(pins_left):
        s.append(pin(et, -width / 2 - G * 2, -G * i, 0, nm, num))
    for i, (et, nm, num) in enumerate(pins_right):
        s.append(pin(et, width / 2 + G * 2, -G * i, 180, nm, num))
    s.append("\t\t)\n")
    return "".join(s), top, bottom


def agp():
    rows = list(csv.DictReader(open(ROOT / "spec/agp_pins.csv")))
    out = ['\t(symbol "AGP_Slot" (pin_names (offset 1.016)) (exclude_from_sim no) (in_bom no) (on_board yes)\n']
    out.append(prop("Reference", "J", 0, 7.62))
    out.append(prop("Value", "AGP_Slot", 0, 5.08))
    out.append(prop("Footprint", "geforce2llm:AGP_Slot_PROVISIONAL", 0, 0, True))
    out.append(prop("Datasheet", "spec/agp_pins.csv", 0, 0, True))
    out.append(prop("Description", "AGP card edge, soldered into a milled slot. Unit A = side A, unit B = side B", 0, 0, True))
    for u, side in ((1, "A"), (2, "B")):
        rs = sorted((r for r in rows if r["side"] == side), key=lambda r: int(r["pin"]))
        pins = [("passive", r["signal"], r["pad"]) for r in rs]
        half = (len(pins) + 1) // 2
        blk, _, _ = unit_block("AGP_Slot", u, pins[:half], pins[half:], f"AGP side {side}", width=G * 16)
        out.append(blk)
    out.append("\t)\n")
    return "".join(out)


def nano():
    rows = list(csv.DictReader(open(ROOT / "spec/de0nano_headers.csv")))
    et = {"IN": "input", "IO": "bidirectional", "PWR_IN": "power_in", "GND": "power_in", "PWR_OUT": "no_connect"}
    out = ['\t(symbol "DE0-Nano" (pin_names (offset 1.016)) (exclude_from_sim no) (in_bom no) (on_board yes)\n']
    out.append(prop("Reference", "NANO", 0, 7.62))
    out.append(prop("Value", "DE0-Nano", 0, 5.08))
    out.append(prop("Footprint", "geforce2llm:DE0-Nano_Carrier_PROVISIONAL", 0, 0, True))
    out.append(prop("Datasheet", "spec/de0nano_headers.csv", 0, 0, True))
    out.append(prop("Description", "Terasic DE0-Nano on two 2x20 sockets. Unit 1 = GPIO-0 (JP1), unit 2 = GPIO-1 (JP2). "
                    "Pin 29 (Nano 3.3 V out) is deliberately no-connect", 0, 0, True))
    for u, h in ((1, "0"), (2, "1")):
        rs = sorted((r for r in rows if r["header"] == h), key=lambda r: int(r["pin"]))
        pl = [(et[r["kind"]], f'{r["signal"]} ({r["fpga_pin"].replace("PIN_", "")})' if r["fpga_pin"] else r["signal"],
               f'{h}_{r["pin"]}') for r in rs if int(r["pin"]) % 2 == 1]
        pr = [(et[r["kind"]], f'{r["signal"]} ({r["fpga_pin"].replace("PIN_", "")})' if r["fpga_pin"] else r["signal"],
               f'{h}_{r["pin"]}') for r in rs if int(r["pin"]) % 2 == 0]
        blk, _, _ = unit_block("DE0-Nano", u, pl, pr, f"GPIO-{h} (JP{int(h) + 1})", width=G * 20)
        out.append(blk)
    out.append("\t)\n")
    return "".join(out)


def main():
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text('(kicad_symbol_lib (version 20231120) (generator "gen_symbols") (generator_version "1")\n'
                   + agp() + nano() + ")\n")
    print("wrote", OUT.relative_to(ROOT))


if __name__ == "__main__":
    main()
