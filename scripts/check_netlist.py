#!/usr/bin/env python3
"""Check the exported KiCad netlist against the spec (spec 9, Claude Code item 6, Rev 3.3).

Usage: python3 scripts/check_netlist.py [netlist.net]
  default: exports kicad/geforce2llm.kicad_sch with kicad-cli to /tmp and checks that.
Exit status 1 on any failure.
"""
import csv
import pathlib
import subprocess
import sys
from collections import defaultdict

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from sexpr import load, children, child  # noqa: E402

from gen_schematic import SCENARIO  # noqa: E402  (one source of truth)


def netlist(path):
    tree = load(path)
    comps = {}
    for c in children(child(tree, "components"), "comp"):
        ref = child(c, "ref")[1]
        comps[ref] = dict(value=child(c, "value")[1], lib=child(child(c, "libsource"), "lib")[1] + ":" +
                          child(child(c, "libsource"), "part")[1])
    nets = {}
    pin_net = {}
    for n in children(child(tree, "nets"), "net"):
        name = child(n, "name")[1].lstrip("/")
        nodes = [(child(x, "ref")[1], child(x, "pin")[1]) for x in children(n, "node")]
        nets[name] = nodes
        for r, p in nodes:
            pin_net[(r, p)] = name
    return comps, nets, pin_net


def main():
    if len(sys.argv) > 1:
        path = sys.argv[1]
    else:
        path = "/tmp/geforce2llm.net"
        subprocess.run(["kicad-cli", "sch", "export", "netlist", "--format", "kicadsexpr", "-o", path,
                        str(ROOT / "kicad/geforce2llm.kicad_sch")], check=True, capture_output=True)
    comps, nets, pin_net = netlist(path)
    fails, passes = [], 0

    def check(cond, msg):
        nonlocal passes
        if cond:
            passes += 1
        else:
            fails.append(msg)

    def net_of(ref, pin):
        n = pin_net.get((ref, pin))
        # KiCad names single-pin nets "unconnected-(...)"; treat those as no net
        return None if (n is None or n.startswith("unconnected-")) else n

    def parts_on(net, lib=None, value=None):
        out = []
        for r, p in nets.get(net, []):
            c = comps[r]
            if (lib is None or c["lib"] == lib) and (value is None or c["value"] == value):
                out.append((r, p))
        return out

    def other_pin_net(ref, pin):
        """For 2-pin parts: the net on the other pin."""
        other = "2" if pin == "1" else "1"
        return net_of(ref, other)

    slot = "J4"
    agp = list(csv.DictReader(open(ROOT / "spec/agp_pins.csv")))
    # 1. every CSV row matches the netlist
    for r in agp:
        got = net_of(slot, r["pad"])
        want = r["net"] or None
        check(got == want, f"slot pad {r['pad']}: netlist {got!r}, CSV {want!r}")

    # 2. exactly 20 pulled-up nets, each with exactly one 8k2 to +3V3_CARD
    pu_nets = [r["net"] for r in agp if r["treatment"] in ("PU", "FPGA+PU", "FPGA_IN+PU")]
    check(len(pu_nets) == 20, f"{len(pu_nets)} PU nets in CSV, want 20")
    for net in pu_nets:
        ups = []
        for ref, pin in nets.get(net, []):
            c = comps[ref]
            if c["value"] != "8k2":
                continue
            if c["lib"] == "Device:R_Pack04":
                other = str(9 - int(pin))
                if net_of(ref, other) == "+3V3_CARD":
                    ups.append(ref)
            elif c["lib"] == "Device:R" and other_pin_net(ref, pin) == "+3V3_CARD":
                ups.append(ref)
        check(len(ups) == 1, f"{net}: {len(ups)} x 8k2 to +3V3_CARD (want 1)")
    all_8k2_nets = set()
    for ref, c in comps.items():
        if c["value"] == "8k2" and c["lib"] == "Device:R_Pack04":
            for k in range(1, 5):
                n = net_of(ref, str(k))
                if n:
                    all_8k2_nets.add(n)
    check(all_8k2_nets == set(pu_nets), f"8k2 nets differ from PU list: {sorted(all_8k2_nets ^ set(pu_nets))}")

    # 3. CARD_PGOOD: one 10k from +3V3_CARD, one 47k to GND
    pg = nets.get("CARD_PGOOD", [])
    r10 = [r for r, p in pg if comps[r]["value"] == "10k" and other_pin_net(r, p) == "+3V3_CARD"]
    r47 = [r for r, p in pg if comps[r]["value"] == "47k" and other_pin_net(r, p) == "GND"]
    check(len(r10) == 1 and len(r47) == 1, f"CARD_PGOOD: 10k series {r10}, 47k pull-down {r47}")

    # 4. CARD_PWR_EN: one 100k to GND, drives exactly one MOSFET gate
    pe = nets.get("CARD_PWR_EN", [])
    r100 = [r for r, p in pe if comps[r]["value"] == "100k" and other_pin_net(r, p) == "GND"]
    gates = [r for r, p in pe if comps[r]["lib"].startswith("Transistor_FET:") and p == "1"]
    check(len(r100) == 1 and len(gates) == 1, f"CARD_PWR_EN: 100k {r100}, gates {gates}")
    # card 5 V switch: P-FET Q2 +5V -> +5V_CARD, gate pulled up to +5V, pulled down through 10k by the N-FET
    check((net_of("Q2", "2"), net_of("Q2", "3")) == ("+5V", "+5V_CARD") and comps["Q2"]["lib"] == "Transistor_FET:AO3401A",
          "Q2 P-FET source +5V, drain +5V_CARD")
    g = net_of("Q2", "1")
    pu = [r for r, p in nets.get(g, []) if comps[r]["value"] == "100k" and other_pin_net(r, p) == "+5V"]
    ser = [(r, other_pin_net(r, p)) for r, p in nets.get(g, []) if comps[r]["value"] == "10k"]
    drain = net_of(gates[0], "3") if gates else None
    check(len(pu) == 1 and len(ser) == 1 and ser[0][1] == drain, f"Q2 gate: pull-up {pu}, series to N-FET drain {ser}")
    check("K1" not in comps, "relay K1 removed")
    # 3.3 V shunt between U2's output and the card rail
    sh = [r for r, _ in nets.get("+3V3_REG", []) if comps[r]["value"] == "10mR"]
    check(len(sh) == 1 and {net_of(sh[0], "1"), net_of(sh[0], "2")} == {"+3V3_REG", "+3V3_CARD"}, f"3.3 V shunt {sh}")
    # debug LEDs: each DBG net has one 1k to an LED anode
    for i in range(8):
        lr = [r for r, p in nets.get(f"DBG{i}", []) if comps[r]["value"] == "1k"]
        an = other_pin_net(lr[0], [p for r, p in nets[f"DBG{i}"] if r == lr[0]][0]) if len(lr) == 1 else None
        led = [r for r, p in nets.get(an or "", []) if comps[r]["lib"] == "Device:LED" and p == "2"]
        check(len(lr) == 1 and len(led) == 1, f"DBG{i} LED: {lr} {led}")

    # 5. AGP_RST_N exactly one 1k to GND
    rst = [r for r, p in nets.get("AGP_RST_N", []) if comps[r]["value"] == "1k" and other_pin_net(r, p) == "GND"]
    check(len(rst) == 1, f"AGP_RST_N 1k pull-downs: {rst}")

    # 6. Nano pin 29 (both headers) has no net; pins 11 -> NANO_VSYS; 12/30 -> GND
    for h in (0, 1):
        check(net_of("NANO1", f"{h}_29") is None, f"Nano {h}_29 has net {net_of('NANO1', f'{h}_29')}")
        check(net_of("NANO1", f"{h}_11") == "NANO_VSYS", f"Nano {h}_11 not NANO_VSYS")
        for p in (12, 30):
            check(net_of("NANO1", f"{h}_{p}") == "GND", f"Nano {h}_{p} not GND")

    # 7. AGP_CLK exactly one series resistor between AGP_CLK and AGP_CLK_CARD
    ser = [r for r, p in nets.get("AGP_CLK", []) if comps[r]["lib"] == "Device:R" and other_pin_net(r, p) == "AGP_CLK_CARD"]
    check(len(ser) == 1 and comps[ser[0]]["value"] == "33R" if ser else False, f"AGP_CLK series resistor: {ser}")
    check(len(nets.get("AGP_CLK", [])) == 2, f"AGP_CLK has {len(nets.get('AGP_CLK', []))} nodes, want 2 (FPGA pin + R)")

    # 8. every FPGA net reaches the Nano pin the pin plan says
    asg = list(csv.DictReader(open(ROOT / "fpga/scenarios" / SCENARIO / "assignment.csv")))
    for r in asg:
        got = net_of("NANO1", f"{r['header']}_{r['header_pin']}")
        check(got == r["port"], f"Nano {r['header']}_{r['header_pin']}: {got!r}, plan says {r['port']!r}")

    # 9. regulators: TPS565208 (1 GND, 2 SW, 3 VIN, 4 VFB, 5 EN, 6 VBST), rails, feedback, EN source
    for u, l, vout, en_src, r1 in (("U1", "L1", "+5V", "+12V_IN", "54k9"), ("U2", "L2", "+3V3_REG", "+5V_CARD", "33k2")):
        check(comps[u]["value"] == "TPS565208", f"{u} is TPS565208")
        check((net_of(u, "1"), net_of(u, "3")) == ("GND", "+12V_IN"), f"{u} GND/VIN")
        sw = net_of(u, "2")
        check(sorted(nets.get(sw, [])) == sorted([(u, "2"), (l, "1")] + [n for n in nets.get(sw, []) if n[0].startswith("C")])
              and net_of(l, "2") == vout, f"{u} SW -> {l} -> {vout}")
        boot = [r for r, _ in nets.get(net_of(u, "6"), []) if r.startswith("C")]
        check(len(boot) == 1 and {net_of(boot[0], "1"), net_of(boot[0], "2")} == {net_of(u, "6"), sw}, f"{u} VBST cap to SW")
        fb = [(r, comps[r]["value"]) for r, _ in nets.get(net_of(u, "4"), []) if r.startswith("R")]
        top = [r for r, v in fb if v == r1 and vout in (net_of(r, "1"), net_of(r, "2"))]
        bot = [r for r, v in fb if v == "10k" and "GND" in (net_of(r, "1"), net_of(r, "2"))]
        check(len(top) == 1 and len(bot) == 1, f"{u} feedback {r1}/10k: {fb}")
        en = [r for r, _ in nets.get(net_of(u, "5"), []) if r.startswith("R")]
        check(len(en) == 1 and en_src in (net_of(en[0], "1"), net_of(en[0], "2")), f"{u} EN pulled up from {en_src}")

    # 10. no net with only one node except deliberate test points
    singles = [n for n, nodes in nets.items() if len(nodes) == 1 and not n.startswith("unconnected-")]
    singles = [n for n in singles if not all(comps[r]["lib"] == "Connector:TestPoint" for r, _ in nets[n])]
    check(not singles, f"single-node nets: {singles}")

    print(f"check_netlist: {passes} passed, {len(fails)} failed")
    for f in fails:
        print("  FAIL", f)
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
