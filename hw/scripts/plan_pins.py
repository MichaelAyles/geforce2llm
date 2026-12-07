#!/usr/bin/env python3
"""Plan AGP-to-Nano pin assignments for each unresolved orientation and check them.

Spec 6: side A signals go to the header facing side A (JA), side B to JB. Within a header the
assignment is free, but must not cross, and must honour:
  * CARD_PGOOD on a JB input-only pin; AGP_INTA_N (JA) and AGP_REQ_N (JB) on input-only pins only
    when those are at the slot's pin-1 end of the header (Rev 3.3)
  * CARD_PWR_EN on a free JB pin between AGP_CLK and the header end
  * AGP_CLK on a JB pin next to GND (10, 14, 28, 32) at the end nearest the slot's pin 1 end
  * 8 spare JA pins for the debug header

Two things are not known yet, so every combination is planned:
  * ja_header   which Nano header faces side A (depends on M1, M8)          -> 0 or 1
  * slot_pin1   which end of the Nano the slot's pin-1 (bracket) end is at   -> '+x' (USB end) or '-x'

Slot model (nominal, spec 2 and 7.1, NOT measured; M6 replaces it): slot centred between the
headers (y = 0), parallel to x, 1.0 mm finger pitch per side, pins 26..65 centred on the header
span. Side A pads sit on the JA side of the slot. Lengths are Manhattan estimates from the slot
pad centre to the socket pin, so they are a lower bound on real track length.

Outputs fpga/scenarios/<name>/{assignment.csv,pins.tcl} and fpga/scenarios/SUMMARY.md
"""
import csv
import json
import pathlib
import sys

import yaml

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import gen_nano_footprint as gnf  # noqa: E402  (geometry() is the single source of pin positions)

FPGA_T = {"FPGA", "FPGA+PU", "FPGA_IN+PU", "FPGA+PD1K", "FPGA_CLK"}
SLOT_PAD_Y = 2.5          # nominal: slot half-width ~0.95 + pullback + half a 2.8 mm pad
LIMIT_CLK = 60.0          # spec 7.2
LIMIT_BUS = 60.0
CLK_PINS = (10, 14, 28, 32)


def load():
    agp = list(csv.DictReader(open(ROOT / "spec/agp_pins.csv")))
    hdr = list(csv.DictReader(open(ROOT / "spec/de0nano_headers.csv")))
    return agp, hdr


def port_name(net):
    # AGP_CLK pad net is the card side of the series resistor; the FPGA pin drives AGP_CLK
    return "AGP_CLK" if net == "AGP_CLK_CARD" else net


def monotone_assign(sigs, pins):
    """Order-preserving min-cost matching. sigs: [(name, x)] sorted by x. pins: [(pin, x)] sorted by x."""
    n, m = len(sigs), len(pins)
    INF = float("inf")
    dp = [[INF] * (m + 1) for _ in range(n + 1)]
    for j in range(m + 1):
        dp[0][j] = 0.0
    for i in range(1, n + 1):
        for j in range(i, m + 1):
            dp[i][j] = min(dp[i][j - 1], dp[i - 1][j - 1] + abs(sigs[i - 1][1] - pins[j - 1][1]))
    out, i, j = {}, n, m
    while i > 0:
        if dp[i][j] == dp[i][j - 1] and j > i:
            j -= 1
        else:
            out[sigs[i - 1][0]] = pins[j - 1][0]
            i, j = i - 1, j - 1
    return out


def plan(g, agp, hdr, ja, slot_pin1, policy="rev3.3"):
    jb = 1 - ja
    pins = g["pins"]
    hx = [pins[(0, n)][0] for n in range(1, 41)]
    xc = (min(hx) + max(hx)) / 2
    sgn = 1 if slot_pin1 == "-x" else -1        # x increases with pin number if pin 1 is at -x
    slot_x = lambda p: xc + sgn * (p - 45.5) * 1.0
    side_y = {"A": pins[(ja, 1)][1], "B": pins[(jb, 1)][1]}
    pad_y = {s: SLOT_PAD_Y * (1 if side_y[s] > 0 else -1) for s in "AB"}
    kind = {(int(r["header"]), int(r["pin"])): r for r in hdr}

    result, problems = [], []
    for side, h in (("A", ja), ("B", jb)):
        sigs = [r for r in agp if r["side"] == side and r["treatment"] in FPGA_T]
        fixed = {}
        if side == "A":
            fixed["AGP_INTA_N"] = None      # one of pins 1/3
        else:
            fixed["AGP_REQ_N"] = None
            fixed["AGP_CLK_CARD"] = None
        # input-only pins: choose the IN pin nearest the signal
        in_pins = [1, 3]
        # "proposed" policy: an input-only pin is used for INTA#/REQ# only if it is at the slot's pin-1
        # end of the header (within 20 mm of the signal); otherwise the signal goes on a normal I/O pin
        # in order with the rest. CARD_PGOOD has no slot position and always keeps an input-only pin.
        def near(net, side_sigs):
            r = next(s for s in side_sigs if s["net"] == net)
            sx = slot_x(int(r["pin"]))
            p = min(in_pins, key=lambda q: abs(pins[(h, q)][0] - sx))
            return p, abs(pins[(h, p)][0] - sx)
        if side == "A":
            p, d = near("AGP_INTA_N", sigs)
            if policy == "rev3.2" or d < 20:
                fixed["AGP_INTA_N"] = p
            else:
                del fixed["AGP_INTA_N"]
        else:
            p, d = near("AGP_REQ_N", sigs)
            if policy == "rev3.2" or d < 20:
                fixed["AGP_REQ_N"] = p
            else:
                del fixed["AGP_REQ_N"]
            fixed["CARD_PGOOD"] = [q for q in in_pins if q != fixed.get("AGP_REQ_N")][0]
            # CLK: GND-adjacent pin nearest B7
            bx = slot_x(7)
            fixed["AGP_CLK_CARD"] = min(CLK_PINS, key=lambda p: abs(pins[(h, p)][0] - bx))
        used = set(fixed.values())
        clk_x = pins[(h, fixed["AGP_CLK_CARD"])][0] if side == "B" else None
        def allowed(n):
            if kind[(h, n)]["kind"] != "IO" or n in used:
                return False
            if policy == "rev3.3" and clk_x is not None:
                # keep bus signals off the pins between the CLK column and the header end nearest B7
                bx = slot_x(7)
                if abs(pins[(h, n)][0] - bx) < abs(clk_x - bx) - 0.01:
                    return False
            return True
        free_pins = sorted(
            [(n, pins[(h, n)][0]) for n in range(1, 41) if allowed(n)],
            key=lambda t: (t[1], abs(pins[(h, t[0])][1])))
        free_sigs = sorted([(s["net"], slot_x(int(s["pin"]))) for s in sigs if s["net"] not in fixed],
                           key=lambda t: t[1])
        amap = monotone_assign(free_sigs, free_pins)
        amap.update({k: v for k, v in fixed.items()})
        if side == "B":
            # CARD_PWR_EN (spec 4.7): slow output, on the free JB I/O pin nearest B7, i.e. in the zone
            # between AGP_CLK and the header end that rev3.3 keeps clear of bus signals
            bx = slot_x(7)
            cand = [n for n in range(1, 41) if kind[(h, n)]["kind"] == "IO" and n not in amap.values()]
            amap["CARD_PWR_EN"] = min(cand, key=lambda n: (abs(pins[(h, n)][0] - bx), -abs(pins[(h, n)][1])))
        spares = [n for n in range(1, 41) if kind[(h, n)]["kind"] == "IO" and n not in amap.values()]
        extra = [{"net": "CARD_PGOOD", "pin": None, "signal": "PGOOD (from power section)"},
                 {"net": "CARD_PWR_EN", "pin": None, "signal": "card power relay enable (to K1 driver)"}]
        for s in sigs + (extra if side == "B" else []):
            net = s["net"]
            n = amap[net]
            px, py = pins[(h, n)]
            if s["pin"] is None:
                L = None
                sx = None
            else:
                sx = slot_x(int(s["pin"]))
                L = abs(px - sx) + abs(py - pad_y[side])
            row = kind[(h, n)]
            result.append(dict(side=side, slot_pad=f"{side}{s['pin']}" if s["pin"] else "-", signal=s["signal"],
                               net=net, port=port_name(net), header=h, header_pin=n, fpga_pin=row["fpga_pin"],
                               pin_kind=row["kind"], slot_x=sx, pin_x=px, est_len=L))
        if side == "A":
            dbg = spares[:8]
            if len(dbg) < 8:
                problems.append(f"only {len(dbg)} spare JA pins for the debug header")
            for i, n in enumerate(dbg):
                row = kind[(h, n)]
                result.append(dict(side="A", slot_pad="-", signal=f"debug header {i}", net=f"DBG{i}", port=f"DBG{i}",
                                   header=h, header_pin=n, fpga_pin=row["fpga_pin"], pin_kind=row["kind"],
                                   slot_x=None, pin_x=pins[(h, n)][0], est_len=None))

    # checks
    for side in "AB":
        rs = [r for r in result if r["side"] == side and r["slot_x"] is not None]
        cross = []
        for i in range(len(rs)):
            for j in range(i + 1, len(rs)):
                a, b = rs[i], rs[j]
                if abs(a["pin_x"] - b["pin_x"]) < 0.01:
                    continue
                if (a["slot_x"] - b["slot_x"]) * (a["pin_x"] - b["pin_x"]) < 0:
                    cross.append((a["net"], b["net"]))
        involved = {}
        for a, b in cross:
            involved[a] = involved.get(a, 0) + 1
            involved[b] = involved.get(b, 0) + 1
        if cross:
            worst = sorted(involved.items(), key=lambda t: -t[1])[:4]
            problems.append(f"side {side}: {len(cross)} crossing pairs; nets involved most: "
                            + ", ".join(f"{k} ({v})" for k, v in worst))
    for r in result:
        if r["est_len"] is None:
            continue
        lim = LIMIT_CLK if r["net"] == "AGP_CLK_CARD" else LIMIT_BUS
        if r["est_len"] > lim:
            problems.append(f"{r['net']} estimated {r['est_len']:.1f} mm > {lim:.0f} mm limit")
    for r in result:
        if r["net"] in (("AGP_INTA_N", "AGP_REQ_N", "CARD_PGOOD") if policy == "rev3.2" else ("CARD_PGOOD",)) and r["pin_kind"] != "IN":
            problems.append(f"{r['net']} not on an input-only pin")
        if r["pin_kind"] == "IN" and r["net"] not in ("AGP_INTA_N", "AGP_REQ_N", "CARD_PGOOD"):
            problems.append(f"{r['net']} is on input-only pin {r['header_pin']} but must be driven")
    clk = next(r for r in result if r["net"] == "AGP_CLK_CARD")
    return result, problems, clk


def physically_possible(g, ja, slot_pin1):
    """Side A must be on -y when pin 1 is at -x (top view, KiCad axes); see the SUMMARY note."""
    hy = sum(g["pins"][(ja, n)][1] for n in range(1, 41)) / 40   # y of the header that faces side A
    a_side = "+y" if hy > 0 else "-y"
    return (a_side == "-y") == (slot_pin1 == "-x")


def main():
    meas = yaml.safe_load((ROOT / "mech/measurements.yaml").read_text())
    prov = None if (meas.get("M1") or {}).get("value") is not None else "rgb2vga"
    g = gnf.geometry(meas, prov)
    agp, hdr = load()
    out = ROOT.parent / "fpga" / "scenarios"
    out.mkdir(parents=True, exist_ok=True)
    summ = ["# Pin plan scenarios\n\n",
            f"Generated by `scripts/plan_pins.py`. Nano geometry: {g['sources']['M1']}. Slot geometry: nominal "
            "(1.0 mm pitch, pins 26..65 centred on the headers, y = 0); M6 not measured. Lengths are Manhattan "
            "estimates, slot pad to socket pin.\n\n",
            "Rules: spec Rev 3.3 section 6. INTA#/REQ# use an input-only pin only when it is at the slot's pin-1 "
            "end of the header; bus signals stay off JB pins between CLK and the header end; CARD_PWR_EN goes in "
            "that zone.\n\n",
            "| Scenario | Possible | JA = | Slot pin 1 at | CLK pin | CLK est. | Longest bus | Over 60 mm | Problems |\n",
            "|---|---|---|---|---|---|---|---|---|\n"]
    allres = {}
    for policy, ja, sp in [("rev3.3", j, x) for j in (0, 1) for x in ("+x", "-x")]:
        if True:
            name = f"ja{ja}_pin1{'usb' if sp == '+x' else 'far'}"
            res, probs, clk = plan(g, agp, hdr, ja, sp, policy)
            ok = physically_possible(g, ja, sp)
            allres[name] = dict(problems=probs)
            d = out / name
            d.mkdir(exist_ok=True)
            with open(d / "assignment.csv", "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(res[0].keys()))
                w.writeheader()
                for r in res:
                    w.writerow({k: (round(v, 2) if isinstance(v, float) else v) for k, v in r.items()})
            with open(d / "pins.tcl", "w") as f:
                f.write(f"# {name}: JA = GPIO-{ja}, slot pin 1 at {sp} end. Generated by scripts/plan_pins.py\n")
                for r in res:
                    f.write(f"set_location_assignment {r['fpga_pin']} -to {r['port']}\n")
            json.dump(dict(policy=policy, ja=ja, slot_pin1=sp, physically_possible=ok, problems=probs), open(d / "plan.json", "w"), indent=1)
            bus = [r for r in res if r["est_len"] is not None and r["net"] != "AGP_CLK_CARD"]
            lb = max(bus, key=lambda r: r["est_len"])
            over = sum(1 for r in bus if r["est_len"] > LIMIT_BUS)
            summ.append(f"| `{name}` | {'yes' if ok else '**no**'} | GPIO-{ja} | {sp} ({'USB end' if sp == '+x' else 'far end'}) | "
                        f"JB pin {clk['header_pin']} ({clk['fpga_pin']}) | {clk['est_len']:.1f} mm | "
                        f"{lb['net']} {lb['est_len']:.1f} mm | {over} | "
                        f"{'; '.join(probs) if probs else 'none'} |\n")
    summ.append(
        "\nNotes\n\n"
        "- **Possible** comes from the card's handedness (AGP 1.0 Fig 5-1, AGP 2.0 draft Fig 5-2; see "
        "`scripts/gen_agp_slot.py`). Looking at side B with the card edge down, pin 1 is on the left. With the card "
        "standing up through the carrier, side A on the -y side forces pin 1 to -x, and side A on +y forces "
        "pin 1 to +x. The other two scenarios would need a mirrored card. They are still generated so the "
        "Quartus check covers them, but nothing downstream should use them.\n"
        "- The crossing count is one-dimensional (order along x). A CLK/REQ# 'crossing' at the JB end is not a real "
        "crossing: CLK lands on the outer row (pin 10 or 32) and can be routed round the outside of the header, "
        "enclosing REQ#'s route to the inner-row input-only pin.\n"
        "- Rev 3.2's rule (input-only pins always) put one of INTA# or REQ# at about 77 to 79 mm in every "
        "orientation, because the Nano's two pin-1 corners are diagonally opposite. Run plan() with "
        "policy='rev3.2' to reproduce.\n")
    (out / "SUMMARY.md").write_text("".join(summ))
    print("".join(summ))


if __name__ == "__main__":
    main()
