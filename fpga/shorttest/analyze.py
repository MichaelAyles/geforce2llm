#!/usr/bin/env python3
"""Read the short test log (run.tcl output) and report what the carrier pins did.

  analyze.py run.log        report
  analyze.py --dbg-idx      print the pin indices of the DBG LED nets (the only pins run.tcl drives high)
  analyze.py --refresh-nets regenerate nano_nets.csv from hw/kicad/geforce2llm.kicad_pcb (needs pcbnew)

Pin index k: 0..33 = GPIO_0[k], 34..67 = GPIO_1[k-34], 68/69 = GPIO_0_IN0/IN1, 70/71 = GPIO_1_IN0/IN1.
"""
import csv
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
NETS = HERE / "nano_nets.csv"


def refresh_nets():
    import pcbnew
    b = pcbnew.LoadBoard(str(ROOT / "hw/kicad/geforce2llm.kicad_pcb"))
    fp = b.FindFootprintByReference("NANO1")
    pads = {p.GetNumber(): p for p in fp.Pads() if p.GetNumber()}
    netpads = {}
    for f in b.GetFootprints():
        for p in f.Pads():
            netpads.setdefault(p.GetNetname(), []).append(f"{f.GetReference()}.{p.GetNumber()}")
    with open(NETS, "w", newline="") as o:
        w = csv.writer(o)
        w.writerow(["header", "pin", "signal", "fpga_pin", "kind", "net", "others"])
        for s in csv.DictReader(open(ROOT / "hw/spec/de0nano_headers.csv")):
            n = pads[f"{s['header']}_{s['pin']}"].GetNetname()
            others = [] if n.startswith("unconnected") else [x for x in netpads.get(n, []) if not x.startswith("NANO1.")]
            w.writerow([s["header"], s["pin"], s["signal"], s["fpga_pin"], s["kind"], n, " ".join(others[:6])])


def index_of(signal):
    m = re.fullmatch(r"GPIO_([01])\[(\d+)\]", signal)
    if m:
        return int(m[1]) * 34 + int(m[2])
    m = re.fullmatch(r"GPIO_([01])_IN([01])", signal)
    if m:
        return 68 + int(m[1]) * 2 + int(m[2])
    return None


def load_pins():
    pins = {}
    for r in csv.DictReader(open(NETS)):
        k = index_of(r["signal"])
        if k is None:
            continue
        net = r["net"].lstrip("/")
        others = r["others"].split()
        if net.startswith("unconnected"):
            cls, note = "open", "no carrier net: should read high"
        elif net in ("AGP_RST_N",):
            cls, note = "pd", "1k pull-down: should read low"
        elif net == "CARD_PGOOD":
            cls, note = "pd", "10k from +3V3_CARD, 47k pull-down: high when the carrier is on, low when off"
        elif net.startswith("DBG"):
            cls, note = "led", "1k + LED to GND: weak pull-up into an LED, either level is fine"
        elif any(o.startswith("RN") for o in others):
            cls, note = "pu", "10k pull-up to +3V3_CARD: high when the carrier is on; low or in between when off"
        else:
            cls, note = "card", "straight to the card: high, or low if an unpowered card clamps it"
        pins[k] = dict(k=k, h=int(r["header"]), n=int(r["pin"]), signal=r["signal"], fpga=r["fpga_pin"],
                       net=net if not net.startswith("unconnected") else "-", cls=cls, note=note,
                       inonly=r["kind"] == "IN")
    return pins


def label(p):
    return f"J{p['h']}.{p['n']:<2} {p['signal']:<11} {p['net']}"


def main():
    if "--refresh-nets" in sys.argv:
        refresh_nets()
        return
    pins = load_pins()
    if "--dbg-idx" in sys.argv:
        print(" ".join(str(k) for k, p in sorted(pins.items()) if p["cls"] == "led"))
        return

    base, low, high = [], {}, {}
    for line in open(sys.argv[1]):
        f = line.split()
        if not f:
            continue
        if f[0] == "BASE":
            base.append(int(f[1], 16))
        elif f[0] == "LOW":
            low[int(f[1])] = int(f[2], 16)
        elif f[0] == "HIGH":
            high[int(f[1])] = int(f[2], 16)
        elif f[0] in ("INFO", "ERROR"):
            print(line.rstrip())
    if not base or len(low) != 68:
        sys.exit("log incomplete: expected 3 BASE lines and 68 LOW lines")
    bit = lambda v, k: (v >> k) & 1  # noqa: E731
    problems = 0

    # 1. rest state, and whether it was stable across the run
    print("\n== Rest state (nothing driven, weak pull-ups on) ==")
    unstable = [k for k in pins if len({bit(b, k) for b in base}) > 1]
    b0 = base[0]
    pg = next(k for k, p in pins.items() if p["net"] == "CARD_PGOOD")
    powered = bit(b0, pg) == 1
    print(f"  CARD_PGOOD reads {'HIGH: carrier 3.3 V is up' if powered else 'LOW: carrier 3.3 V is off'}")
    for k, p in sorted(pins.items()):
        v = bit(b0, k)
        flag = ""
        if p["cls"] == "open" and v == 0 and not p["inonly"]:
            flag = "  <-- LOW with nothing on the carrier: short to GND (or to a low net)?"
            problems += 1
        elif p["cls"] == "pd" and v == 1 and k != pg:
            flag = "  <-- HIGH: pull-down missing / pin not reaching the carrier?"
            problems += 1
        elif powered and p["cls"] == "pu" and v == 0:
            flag = "  <-- LOW with its 10k pull-up powered: short to GND, or the card holding it low"
            problems += 1
        if k in unstable:
            flag += "  (changed between reads: floating)"
        print(f"  {'H' if v else 'L'}  {label(p):<44} {p['note']}{flag}")

    # 2. the driven pin itself
    print("\n== Driven pin readback ==")
    bad = [k for k in range(68) if bit(low[k], k) != 0]
    bad += [k for k in high if bit(high[k], k) != 1]
    for k in range(68):
        if bit(low[k], k):
            print(f"  FAIL  {label(pins[k])}: reads HIGH while driven low -- fighting a strong source (rail short?)")
    for k in high:
        if not bit(high[k], k):
            print(f"  FAIL  {label(pins[k])}: reads LOW while driven high -- short to GND")
    if not bad:
        print(f"  ok    all 68 I/O pins read back low when driven low; {len(high)} DBG pins read back high when driven high")
    problems += len(bad)

    # 3. pin-to-pin: anything that drops when another pin is driven low
    print("\n== Pin-to-pin coupling (pin j follows driven pin i low) ==")
    pairs = []
    for i in range(68):
        for j, p in pins.items():
            if j == i or bit(b0, j) == 0 or j in unstable:
                continue
            if bit(low[i], j) == 0:
                pairs.append((i, j))
    for i, j in pairs:
        pi, pj = pins[i], pins[j]
        via = ""
        if pi["cls"] == "pu" and pj["cls"] == "pu":
            via = "  (both pulled up to +3V3_CARD: may be coupling through the unpowered rail)"
        adj = "  (adjacent header pins)" if pi["h"] == pj["h"] and abs(pi["n"] - pj["n"]) in (1, 2) else ""
        print(f"  {label(pi)}  ->  {label(pj)}{adj}{via}")
    if not pairs:
        print("  none: no pin follows any other")
    problems += sum(1 for i, j in pairs if not (pins[i]["cls"] == "pu" and pins[j]["cls"] == "pu"))

    # 4. DBG drive-high: does it disturb anything?
    if high:
        print("\n== DBG pins driven high ==")
        hp = [(i, j) for i in high for j, p in pins.items()
              if j != i and j not in unstable and bit(b0, j) == 0 and bit(high[i], j) == 1]
        for i, j in hp:
            print(f"  {label(pins[i])}  ->  {label(pins[j])} went HIGH")
        if not hp:
            print("  none: no other pin rose")
        problems += len(hp)

    print(f"\n{'NO SHORTS FOUND' if problems == 0 else f'{problems} ITEM(S) TO LOOK AT'}"
          f" ({sum(1 for p in pins.values() if p['net'] != '-')} carrier nets, {len(pins)} header signal pins)")


if __name__ == "__main__":
    main()
