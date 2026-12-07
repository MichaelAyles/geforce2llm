"""DE0-Nano and AGP card overlays for the placement page, with alignment checks.

The Nano and card are drawn from mech/measurements.yaml and the spec pin tables, through the same
geometry functions the footprint generators use (scripts/gen_nano_footprint.py, scripts/gen_agp_slot.py),
using whichever candidate the placed footprints were built from. They are then compared with the pads
actually on the board: position, pad layer vs finger row, and net vs spec/agp_pins.csv and the pin plan.
"""
import csv
import math
import pathlib
import re
import sys

import pcbnew
import yaml

HW = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HW / "scripts"))
import gen_agp_slot  # noqa: E402
import gen_nano_footprint  # noqa: E402
from gen_schematic import RETIRED_PORTS, SCENARIO  # noqa: E402

mm = pcbnew.ToMM
TOL = 0.01  # mm: pad vs model position


class Pose:
    """Footprint local frame -> board frame, checked against every pad of the footprint."""

    def __init__(self, fp):
        self.o = (mm(fp.GetPosition().x), mm(fp.GetPosition().y))
        t = math.radians(fp.GetOrientationDegrees())
        self.ex = (math.cos(t), -math.sin(t))
        self.ey = (math.sin(t), math.cos(t))
        if fp.IsFlipped():
            sys.exit(f"overlays: {fp.GetReference()} is flipped; the overlays assume it is on F.Cu")
        for p in fp.Pads():
            l = p.GetFPRelativePosition()
            bx, by = self.to_board(mm(l.x), mm(l.y))
            if abs(bx - mm(p.GetPosition().x)) > 1e-3 or abs(by - mm(p.GetPosition().y)) > 1e-3:
                sys.exit(f"overlays: rotation convention wrong for {fp.GetReference()}")

    def to_board(self, x, y):
        return (round(self.o[0] + x * self.ex[0] + y * self.ey[0], 4),
                round(self.o[1] + x * self.ex[1] + y * self.ey[1], 4))

    def to_local(self, bx, by):
        dx, dy = bx - self.o[0], by - self.o[1]
        return (dx * self.ex[0] + dy * self.ex[1], dx * self.ey[0] + dy * self.ey[1])


def net(p):
    return p.GetNetname().lstrip("/")


def unconnected_pin_name(n):
    m = re.match(r"unconnected-\([^-]+-(.*)-Pad[^)]*\)$", n)
    return m.group(1) if m else None


def candidate(descr, key, meas):
    """Which measurements.yaml candidate a PROVISIONAL footprint was generated from (None if from value)."""
    m = re.search(rf"{key}:? PROVISIONAL reference:(\w+)", descr)
    if m and m.group(1) in (meas[key].get("candidates") or {}):
        return m.group(1)
    for name, c in (meas[key].get("candidates") or {}).items():
        if c.get("source") and c["source"] in descr:
            return name
    return None


def nano_overlay(b, meas, checks):
    fp = b.FindFootprintByReference("NANO1")
    P = Pose(fp)
    cand = candidate(fp.GetLibDescription(), "M1", meas)
    g = gen_nano_footprint.geometry(meas, cand)
    W, H = g["outline"]
    poly = lambda pts: "M" + "L".join("%.3f,%.3f" % P.to_board(x, y) for x, y in pts) + "Z"  # noqa: E731
    rect = lambda x0, y0, x1, y1: poly([(x0, y0), (x1, y0), (x1, y1), (x0, y1)])  # noqa: E731

    spec = {(int(r["header"]), int(r["pin"])): r for r in csv.DictReader(open(HW / "spec/de0nano_headers.csv"))}
    plan = {}
    for r in csv.DictReader(open(HW.parent / "fpga/scenarios" / SCENARIO / "assignment.csv")):
        plan[(int(r["header"]), int(r["header_pin"]))] = r
    pads = {p.GetNumber(): p for p in fp.Pads() if p.GetNumber()}

    pins, worst, bad_pos, bad_net, n_net = [], 0.0, [], [], 0
    for (h, n), (x, y) in sorted(g["pins"].items()):
        bx, by = P.to_board(x, y)
        s = spec[(h, n)]
        pad = pads.get(f"{h}_{n}")
        d = math.hypot(mm(pad.GetPosition().x) - bx, mm(pad.GetPosition().y) - by) if pad else None
        nt = net(pad) if pad else ""
        a = plan.get((h, n))
        uname = unconnected_pin_name(nt)
        if a and a["port"] in RETIRED_PORTS:
            a = None   # port retired from the schematic: the pin is left unused (checked below)
        if a:
            # the Nano side of a net can be the FPGA port name when a series part sits between (R16 on CLK)
            expect = a["net"] if nt != a["port"] else a["port"]
            why = f"pin plan {SCENARIO}: " + (f"{a['slot_pad']} {a['signal']}" if a["slot_pad"] != "-" else a["signal"])
            if nt == a["port"] != a["net"]:
                why += f" (FPGA side of {a['net']})"
        elif s["kind"] == "GND":
            expect, why = "GND", "Nano ground pin"
        else:
            expect, why = None, None
        if expect is not None:
            n_net += 1
            ok_net = nt == expect
        elif uname is not None:
            # an unused pin: the symbol pin name KiCad put in the net name must be this header pin
            n_net += 1
            ok_net = uname.startswith(s["signal"])
            expect, why = "(unconnected)", f"symbol pin {uname}"
        else:
            ok_net = None
        if pad is None or d > TOL:
            bad_pos.append(f"{h}_{n}")
        if ok_net is False:
            bad_net.append(f"{h}_{n}")
        worst = max(worst, d or 0)
        pins.append(dict(id=f"{h}_{n}", h=h, n=n, x=bx, y=by, signal=s["signal"], fpga=s["fpga_pin"], kind=s["kind"],
                         net=nt, expect=expect, why=why, d=round(d, 4) if d is not None else None,
                         ok_pos=pad is not None and d <= TOL, ok_net=ok_net,
                         pin1=n == 1, slot=(a["slot_pad"] if a and a["slot_pad"] != "-" else None)))

    holes, hole_worst = [], 0.0
    npth = [p for p in fp.Pads() if p.GetAttribute() == pcbnew.PAD_ATTRIB_NPTH]
    for x, y in g["holes"]:
        bx, by = P.to_board(x, y)
        d = min((math.hypot(mm(p.GetPosition().x) - bx, mm(p.GetPosition().y) - by) for p in npth), default=99)
        hole_worst = max(hole_worst, d)
        holes.append([bx, by, g["hole_d"] / 2])

    env = []
    for nm, e in ((g["env"] or {}).get("parts") or {}).items():
        if nm.startswith("header_gpio"):
            continue
        env.append(dict(name=nm.replace("_", " "), d=rect(e["x"][0], e["y"][0], e["x"][1], e["y"][1]),
                        x=e["x"], y=e["y"], z=e["z"], under=e["z"][1] < 0.5))
    headers = []
    for h in (0, 1):
        x0, y0, x1, y1 = gen_nano_footprint.header_box(g["pins"], h)
        cy = (y0 + y1) / 2
        lab = P.to_board((x0 + x1) / 2, cy + (3.4 if cy > 0 else -3.4))
        headers.append(dict(h=h, d=rect(x0, y0, x1, y1), label=f"GPIO-{h} (JP{h + 1})", lx=lab[0], ly=lab[1],
                            box=[x0, y0, x1, y1]))
    usb = [P.to_board(W / 2 - 9, 0), P.to_board(W / 2 + 4, 0)]
    title = P.to_board(-W / 2, H / 2 + 4.2)   # below the GPIO-0 label, outside the Nano

    src = ", ".join(f"{k} {v}" for k, v in g["sources"].items())
    checks.append(dict(group="DE0-Nano headers", ok=not bad_pos,
                       text=f"{80 - len(bad_pos)}/80 header pins on their carrier pad (worst {worst:.3f} mm)",
                       refs=bad_pos))
    checks.append(dict(group="DE0-Nano headers", ok=hole_worst <= TOL,
                       text=f"4 Nano mounting holes on the carrier standoff holes (worst {hole_worst:.3f} mm)", refs=[]))
    checks.append(dict(group="DE0-Nano headers", ok=not bad_net,
                       text=f"{n_net - len(bad_net)}/{n_net} pin nets match the pin plan / pin table", refs=bad_net))
    return dict(cand=cand, src=src, provisional=cand is not None, outline=rect(-W / 2, -H / 2, W / 2, H / 2),
                size=[W, H], holes=holes, env=env, headers=headers, pins=pins, usb=usb, title=title,
                gap=g["gap"], socket_h=gen_nano_footprint.SOCKET_BODY_H, pcb_t=(g["env"] or {}).get("pcb_thickness", 1.6), header_top=((g["env"] or {}).get("parts", {}).get("header_gpio0") or {"z": [0, 8.59]})["z"][1],
                frame=dict(o=P.o, ex=P.ex, ey=P.ey))


def card_overlay(b, meas, checks):
    fp = b.FindFootprintByReference("J4")
    P = Pose(fp)
    descr = fp.GetLibDescription()
    cand = candidate(descr, "M6", meas)
    p = gen_agp_slot.params(cand, "retention extension" in descr)
    t = p["card_t"]
    carrier_t = gen_agp_slot.CARRIER_T
    rb = p["row_boundary"]
    z_bot, z_top = rb - carrier_t / 2, rb + carrier_t / 2   # carrier faces, height above the card edge

    rows = {(r["side"], int(r["pin"])): r for r in csv.DictReader(open(HW / "spec/agp_pins.csv"))}
    pads = {q.GetNumber(): q for q in fp.Pads()}
    fingers, bad_pos, bad_row, bad_net, worst = [], [], [], [], 0.0
    n_net = 0
    for (side, n), r in sorted(rows.items(), key=lambda kv: (kv[0][0], kv[0][1])):
        x = gen_agp_slot.x_of(p, n)
        upper = gen_agp_slot.is_upper(p, side, n)
        q = pads.get(r["pad"])
        f = dict(id=r["pad"], side=side, n=n, x=x, upper=upper, signal=r["signal"], treat=r["treatment"],
                 expect=r["net"] or None, wide=p["upper_row"] if upper else p["lower_row"])
        if q is None:
            f.update(pad=None, ok_pos=False, ok_row=False, ok_net=False)
            bad_pos.append(r["pad"])
        else:
            lx, ly = P.to_local(mm(q.GetPosition().x), mm(q.GetPosition().y))
            on_f = q.IsOnLayer(pcbnew.F_Cu)
            nt = net(q)
            d = abs(lx - x)
            worst = max(worst, d)
            ok_side = (ly < 0) == (side == "A")
            ok_row = on_f == upper
            if r["net"]:
                ok_net = nt == r["net"]
            else:
                ok_net = nt.startswith("unconnected-") or nt == ""
            n_net += 1
            f.update(pad=dict(lx=round(lx, 4), ly=round(ly, 4), layer="F.Cu" if on_f else "B.Cu",
                              w=round(mm(q.GetSize().x), 3), l=round(mm(q.GetSize().y), 3), net=nt,
                              bx=mm(q.GetPosition().x), by=mm(q.GetPosition().y)),
                     d=round(d, 4), ok_pos=d <= TOL and ok_side, ok_row=ok_row, ok_net=ok_net)
            if not f["ok_pos"]:
                bad_pos.append(r["pad"])
            if not ok_row:
                bad_row.append(r["pad"])
            if not ok_net:
                bad_net.append(r["pad"])
        fingers.append(f)

    # slot: the Edge.Cuts stadium in the footprint
    slot_w = None
    m = re.search(r"Slot ([\d.]+) x ([\d.]+) mm", descr)
    if m:
        slot_w, slot_l = float(m.group(1)), float(m.group(2))
    nf = len(fingers)
    checks.append(dict(group="AGP card fingers", ok=not bad_pos,
                       text=f"{nf - len(bad_pos)}/{nf} fingers have a carrier pad on the right face, centred "
                            f"(worst {worst:.3f} mm)", refs=bad_pos))
    checks.append(dict(group="AGP card fingers", ok=not bad_row,
                       text=f"{nf - len(bad_row)}/{nf} pads on the layer that meets their finger row "
                            f"(F.Cu = upper row: A {p['upper_parity']['A']}, B {p['upper_parity']['B']})",
                       refs=bad_row))
    checks.append(dict(group="AGP card fingers", ok=not bad_net,
                       text=f"{n_net - len(bad_net)}/{n_net} pad nets match spec/agp_pins.csv", refs=bad_net))
    lo, hi = p["lower_row"], p["upper_row"]
    stack = [
        (z_bot - lo[0] > 0.5, f"Lower finger row exposed {z_bot - lo[0]:.2f} mm below the carrier "
                              f"({lo[0]:.2f}..{z_bot:.2f} mm from the card edge) for the B.Cu fillet"),
        (hi[1] - z_top > 0.5, f"Upper finger row exposed {hi[1] - z_top:.2f} mm above the carrier "
                              f"({z_top:.2f}..{hi[1]:.2f} mm) for the F.Cu fillet"),
        (lo[1] >= z_bot and hi[0] <= z_top, "Carrier mid-plane sits where the rows overlap, so each face meets "
                                            "one row only"),
    ]
    if slot_w:
        tmax = p["card_t_max"]
        stack.append(((slot_w - tmax) / 2 >= 0.05,
                      f"Slot {slot_w:.2f} mm: {(slot_w - t) / 2:.2f} mm per side at nominal card {t:.2f} mm, "
                      f"{(slot_w - tmax) / 2:.2f} mm at max {tmax:.2f} mm (measure M5)"))
    for ok, txt in stack:
        checks.append(dict(group="Stack-up (side view)", ok=ok, text=txt, refs=[]))

    return dict(cand=cand, provisional=p["provisional"], src="; ".join(p["sources"]),
                frame=dict(o=P.o, ex=P.ex, ey=P.ey), t=t, t_max=p["card_t_max"], pitch=p["pitch"],
                finger_w=p["finger_w"], stem_w=p["stem_w"], lower=lo, upper=hi, rb=rb,
                tabs=[p["tab_x"]] + ([p["ext"]] if p["ext"] else []), keys=p["keys"], key_w=p["key_w"],
                key_depth=p["key_depth"], body_step=gen_agp_slot.CARD_BODY_STEP,
                body=[-89.69, 84.94],   # bracket face / short card end from datum W (gen_pcb.py, AGP Fig 5-1)
                carrier=dict(t=carrier_t, z_bot=z_bot, z_top=z_top), slot_w=slot_w,
                parity=p["upper_parity"], fingers=fingers)


def build(b, board_outline_pts):
    meas = yaml.safe_load((HW / "mech/measurements.yaml").read_text())
    checks = []
    nano = nano_overlay(b, meas, checks)
    card = card_overlay(b, meas, checks)

    # stack-up items that need both
    z_bot = card["carrier"]["z_bot"]
    nano_top = z_bot - nano["gap"]
    checks.append(dict(group="Stack-up (side view)", ok=nano["gap"] - z_bot > 3,
                       text=f"Card tab pokes {z_bot:.2f} mm below the carrier; {nano['gap'] - z_bot:.2f} mm left above "
                            f"the Nano top (M4 gap {nano['gap']:g} mm, M12 parts under the slot not measured)",
                       refs=[]))
    for e in nano["env"]:
        if not e["under"]:
            clear = nano["gap"] - e["z"][1]
            checks.append(dict(group="Stack-up (side view)", ok=clear >= 0.5,
                               warn=0 <= clear < 0.5,
                               text=f"Nano {e['name']} top is {e['z'][1]:.2f} mm up: {clear:.2f} mm under the "
                                    f"carrier bottom", refs=[]))
    # carrier extent along the card, for the side view
    ex, o = card["frame"]["ex"], card["frame"]["o"]
    xs = [(x - o[0]) * ex[0] + (y - o[1]) * ex[1] for x, y in board_outline_pts]
    card["carrier"]["x"] = [round(min(xs), 3), round(max(xs), 3)]
    card["nano_top"] = nano_top
    return dict(nano=nano, card=card, checks=checks)
