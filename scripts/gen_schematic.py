#!/usr/bin/env python3
"""Generate the carrier schematic (kicad/geforce2llm.kicad_sch) and project files from the spec data.

Inputs (all of them source-of-truth files, nothing hand-placed):
  spec/agp_pins.csv                 slot pads, signals, treatments, nets
  spec/de0nano_headers.csv          Nano header pins
  fpga/scenarios/<SCENARIO>/assignment.csv   which Nano pin each net uses (PROVISIONAL until M1/M8)
  spec/SPEC.md Rev 3.3              the circuit described in `circuit()` below, section by section

Connections are made with net labels placed exactly on pin ends (no drawn wires); every unused pin
gets a no-connect flag. The script is idempotent: UUIDs are derived from reference + pin, so
regenerating gives a stable diff.
"""
import csv
import json
import math
import pathlib
import sys
import uuid

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from kicad_lib import pins as lib_pins, raw_symbol  # noqa: E402

SCENARIO = "ja1_pin1far"
PROJECT = "geforce2llm"
KDIR = ROOT / "kicad"
SCH = KDIR / f"{PROJECT}.kicad_sch"
GRID = 2.54

FP = dict(
    R0603="Resistor_SMD:R_0603_1608Metric", R0805="Resistor_SMD:R_0805_2012Metric", R2512="Resistor_SMD:R_2512_6332Metric",
    C0603="Capacitor_SMD:C_0603_1608Metric", C0805="Capacitor_SMD:C_0805_2012Metric",
    C1206="Capacitor_SMD:C_1206_3216Metric", C1210="Capacitor_SMD:C_1210_3225Metric",
    CP8="Capacitor_THT:CP_Radial_D8.0mm_P3.50mm", RN4="Resistor_SMD:R_Array_Convex_4x0603",
    LED="LED_SMD:LED_0603_1608Metric", TO220="Package_TO_SOT_THT:TO-220-3_Vertical",
    SOT23="Package_TO_SOT_SMD:SOT-23", TSOT6="Package_TO_SOT_SMD:TSOT-23-6",
    L0630="Inductor_SMD:L_Changjiang_FXL0630", SMA="Diode_SMD:D_SMA", SMB="Diode_SMD:D_SMB", SOD123="Diode_SMD:D_SOD-123",
    RELAY="Relay_THT:Relay_SPST_SANYOU_SRD_Series_Form_A",
    SJ_OPEN="Jumper:SolderJumper-2_P1.3mm_Open_RoundedPad1.0x1.5mm",
    SJ_BRIDGED="Jumper:SolderJumper-2_P1.3mm_Bridged_RoundedPad1.0x1.5mm",
    HDR1x2="Connector_PinHeader_2.54mm:PinHeader_1x02_P2.54mm_Vertical",
    HDR2x5="Connector_PinHeader_2.54mm:PinHeader_2x05_P2.54mm_Vertical",
    JACK="Connector_BarrelJack:BarrelJack_Horizontal",
    FUSE="geforce2llm:Fuseholder_Clip-5x20mm_Littelfuse_100_Inline_P20.50x4.60mm_D1.30mm_Horizontal",
    XH2="Connector_JST:JST_XH_B2B-XH-A_1x02_P2.50mm_Vertical",
    TP_LOOP="TestPoint:TestPoint_Loop_D2.50mm_Drill1.0mm", TP_PAD="TestPoint:TestPoint_Pad_D1.0mm",
    M3="MountingHole:MountingHole_3.2mm_M3",
    NANO="geforce2llm:DE0-Nano_Carrier_PROVISIONAL", SLOT="geforce2llm:AGP_Slot_PROVISIONAL",
)


# ---------------------------------------------------------------- sourcing (JLCPCB / LCSC)
# Checked 2026-11-25 with scripts/lcsc_lookup.py. "basic" parts carry no JLC loading fee; each extended
# part type costs ~$3 to load. Keyed by (value, footprint) for passives, by ref for one-offs.
# (lcsc, manufacturer, mpn, jlc library type)
SRC = {
    ("100nF", FP["C0603"]): ("C14663", "YAGEO", "CC0603KRX7R9BB104", "basic"),
    ("100nF", FP["C0805"]): ("C49678", "YAGEO", "CC0805KRX7R9BB104", "basic"),
    ("10uF", FP["C0805"]): ("C15850", "Samsung", "CL21A106KAYNNNE", "basic"),
    ("22uF", FP["C1206"]): ("C12891", "Samsung", "CL31A226KAHNNNE", "basic"),
    ("100uF", FP["C1210"]): ("C49066", "Samsung", "CL32A107MQVNNNE", "extended"),   # 6.3 V, on 3.3 V
    ("100uF 25V", FP["CP8"]): ("C134705", "Lelon", "SG-101M1EBK-0807", "extended"),
    ("red", FP["LED"]): ("C2286", "Hubei KENTO", "KT-0603R", "basic"),
    ("4k7", FP["R0603"]): ("C23162", "UNI-ROYAL", "0603WAF4701T5E", "basic"),
    ("1k5", FP["R0603"]): ("C22843", "UNI-ROYAL", "0603WAF1501T5E", "basic"),
    ("680R", FP["R0603"]): ("C23228", "UNI-ROYAL", "0603WAF6800T5E", "basic"),
    ("100k", FP["R0603"]): ("C25803", "UNI-ROYAL", "0603WAF1003T5E", "basic"),
    ("33R", FP["R0603"]): ("C23140", "UNI-ROYAL", "0603WAF330JT5E", "basic"),
    ("54k9", FP["R0603"]): ("C23077", "UNI-ROYAL", "0603WAF5492T5E", "basic"),
    ("33k2", FP["R0603"]): ("C23003", "UNI-ROYAL", "0603WAF3322T5E", "basic"),
    ("TPS565208", FP["TSOT6"]): ("C2650336", "TI", "TPS565208DDCR", "extended"),
    ("3.3uH", FP["L0630"]): ("C167219", "Changjiang", "FXL0630-3R3-M", "extended"),
    ("AO3401A", FP["SOT23"]): ("C15127", "AOS", "AO3401A", "basic"),
    ("1uF", FP["C0603"]): ("C15849", "Samsung", "CL10A105KB8NNNC", "basic"),
    ("10mR", FP["R2512"]): ("C393072", "TA-I", "RLP25FEGMR010", "extended"),
    ("10k", FP["R0603"]): ("C25804", "UNI-ROYAL", "0603WAF1002T5E", "basic"),
    ("47k", FP["R0603"]): ("C25819", "UNI-ROYAL", "0603WAF4702T5E", "basic"),
    ("1k", FP["R0603"]): ("C21190", "UNI-ROYAL", "0603WAF1001T5E", "basic"),
    ("1k0", FP["R0603"]): ("C21190", "UNI-ROYAL", "0603WAF1001T5E", "basic"),
    ("470R", FP["R0805"]): ("C17710", "UNI-ROYAL", "0805W8F4700T5E", "basic"),
    ("8k2", FP["RN4"]): ("C728930", "YAGEO", "YC164-FR-078K2L", "extended"),
    ("SMBJ15A", FP["SMB"]): ("C113988", "MDD", "SMBJ15A", "extended"),
    ("SS14", FP["SMA"]): ("C2480", "MDD", "SS14", "basic"),
    ("1N4148W", FP["SOD123"]): ("C81598", "Semtech", "1N4148W", "basic"),
    ("2N7002", FP["SOT23"]): ("C8545", "CJ", "2N7002", "basic"),
    "J1": ("C381116", "XKB", "DC-005-5A-2.0", "extended"),
    "F1": ("C151074", "Littelfuse", "01000056Z", "extended"),
    "J2": ("C158012", "JST", "B2B-XH-A(LF)(SN)", "extended"),
    "JP3": ("C492401", "XFCN", "PZ254V-11-02P", "extended"),
    "J3": ("C492422", "XFCN", "PZ254V-12-10P", "extended"),
    "NANO1": ("C5124634", "BOOMELE", "2.54-2*20P", "extended"),                     # the 2x20 sockets
    FP["TP_LOOP"]: ("C238122", "Keystone", "5001", "extended"),
}
# Footprints that hold more than one of the ordered part, plus things bought with a part.
QTY = {"F1": 2, "NANO1": 2}
EXTRA = {"F1": "fuse: C63326 Xucheng 5T.3150210000R1, T3.15A 5x20 glass",
         "NANO1": "2x20 female sockets, 8.5 mm; the DE0-Nano itself is from Terasic",
         "J2": "mate: C144401 XHP-2 + 2x C140573 SXH-001T-P0.6; SW1 rocker e.g. C268222 HONGJU MR1-110-C5N-BB"}


def add_sourcing(P):
    """Attach LCSC / Manufacturer / MPN fields (hidden) from SRC. Parts with no entry get none, and
    jlc_export.py lists them as unsourced."""
    for p in P:
        s = SRC.get(p.ref) or SRC.get((p.value, p.fp)) or SRC.get(p.fp)
        if not s or p.dnp:
            continue
        lcsc, mfr, mpn, kind = s
        p.fields.update({"LCSC": lcsc, "Manufacturer": mfr, "MPN": mpn, "JLC": kind})
        if p.ref in QTY:
            p.fields["Qty"] = str(QTY[p.ref])
        if p.ref in EXTRA:
            p.fields["Order note"] = EXTRA[p.ref]


# ---------------------------------------------------------------- circuit description
class Part:
    def __init__(self, ref, lib_id, value, fp, nets, block, dnp=False, fields=None, unit=1):
        self.ref, self.lib_id, self.value, self.fp = ref, lib_id, value, fp
        self.nets = nets            # {pin_number: net or None}
        self.block, self.dnp, self.unit = block, dnp, unit
        self.fields = fields or {}


def circuit():
    agp = list(csv.DictReader(open(ROOT / "spec/agp_pins.csv")))
    hdr = list(csv.DictReader(open(ROOT / "spec/de0nano_headers.csv")))
    plan = json.load(open(ROOT / "fpga/scenarios" / SCENARIO / "plan.json"))
    if not plan.get("physically_possible", False):
        sys.exit(f"gen_schematic: scenario {SCENARIO} is not physically possible (see fpga/scenarios/SUMMARY.md)")
    asg = list(csv.DictReader(open(ROOT / "fpga/scenarios" / SCENARIO / "assignment.csv")))
    P = []
    n = {"R": 0, "C": 0, "D": 0, "TP": 0, "H": 0, "RN": 0, "FLG": 0}

    def ref(prefix):
        n[prefix] += 1
        return f"{prefix}{n[prefix]}"

    def R(a, b, val, block, fp=FP["R0603"], dnp=False, note=None):
        P.append(Part(ref("R"), "Device:R", val, fp, {"1": a, "2": b}, block, dnp,
                      {"Note": note} if note else None))

    def C(a, b, val, block, fp=FP["C0603"], pol=False, note=None):
        P.append(Part(ref("C"), "Device:C_Polarized" if pol else "Device:C", val, fp, {"1": a, "2": b}, block,
                      fields={"Note": note} if note else None))

    def LED(net, rval, block, colour="red"):
        mid = f"LED_{net.strip('+').replace('+', '')}"
        R(net, mid, rval, block)
        P.append(Part(ref("D"), "Device:LED", colour, FP["LED"], {"2": mid, "1": "GND"}, block))

    def TP(net, block, fp=FP["TP_LOOP"]):
        P.append(Part(ref("TP"), "Connector:TestPoint", net, fp, {"1": net}, block))

    def FLAG(net, block):
        P.append(Part(f"#FLG{n['FLG'] + 1:02d}", "power:PWR_FLAG", "PWR_FLAG", "", {"1": net}, block))
        n["FLG"] += 1

    # --- 4.2 input stage
    b = "Power input (spec 4.2)"
    P.append(Part("J1", "Connector:Barrel_Jack", "12V 5.5/2.1mm (M11)", FP["JACK"], {"1": "+12V_RAW", "2": "GND"}, b,
                  fields={"Note": "pin 1 = centre, centre positive: confirm against jack datasheet and M11; check DC-005 pins fit BarrelJack_Horizontal"}))
    P.append(Part("F1", "Device:Fuse", "T3.15A 5x20", FP["FUSE"], {"1": "+12V_RAW", "2": "+12V_FUSED"}, b))
    P.append(Part("J2", "Connector_Generic:Conn_01x02", "SW1 rocker, 3A @ 12V (off-board)", FP["XH2"],
                  {"1": "+12V_FUSED", "2": "+12V_IN"}, b))
    n["D"] += 1
    P.append(Part(f"D{n['D']}", "Device:D_Zener", "SMBJ15A", FP["SMB"], {"1": "+12V_IN", "2": "GND"}, b,
                  fields={"Note": "unidirectional TVS, also the reverse-polarity crowbar"}))
    C("+12V_IN", "GND", "100uF 25V", b, FP["CP8"], pol=True)
    LED("+12V_IN", "4k7", b)
    TP("+12V_IN", b)
    FLAG("+12V_IN", b)
    FLAG("GND", b)
    for _ in range(3):
        TP("GND", b)

    # --- 4.3 regulators
    b = "Regulators (spec 4.3)"
    def BUCK(u, l, vout, r1, en_from, en_note):
        """TPS565208 per TI SLVSD95 Fig 14 / Table 2: VOUT = 0.76 V x (1 + R1/R2), R2 = 10k."""
        sw, bst, fb, en = f"{u}_SW", f"{u}_BST", f"{u}_FB", f"{u}_EN"
        P.append(Part(u, "Regulator_Switching:TPS565208", "TPS565208", FP["TSOT6"],
                      {"1": "GND", "2": sw, "3": "+12V_IN", "4": fb, "5": en, "6": bst}, b,
                      fields={"Note": f"12V -> {vout.strip('+')}; VIN 4.5-17 V, 19 V abs max"}))
        P.append(Part(l, "Device:L", "3.3uH", FP["L0630"], {"1": sw, "2": vout}, b,
                      fields={"Note": "keep the SW copper small: pin 2 to here only"}))
        C("+12V_IN", "GND", "10uF", b, FP["C0805"], note=f"{u} input")
        C("+12V_IN", "GND", "10uF", b, FP["C0805"], note=f"{u} input")
        C("+12V_IN", "GND", "100nF", b, FP["C0805"], note=f"{u} input: tight across pins 3 and 1")
        C(bst, sw, "100nF", b, FP["C0805"], note=f"{u} bootstrap, VBST to SW")
        for _ in range(3):
            C(vout, "GND", "22uF", b, FP["C1206"], note=f"{u} output")
        R(en_from, en, "10k", b, note=en_note)
        R(vout, fb, r1, b, note=f"{u} VFB top; sense VOUT at the output caps")
        R(fb, "GND", "10k", b, note=f"{u} VFB bottom")

    BUCK("U1", "L1", "+5V", "54k9", "+12V_IN", "U1 EN pull-up (EN has ~245k internal pull-down)")
    BUCK("U2", "L2", "+3V3_REG", "33k2", "+5V_CARD",
         "U2 EN from +5V_CARD: Q2 switches the 3.3 V rail too (spec 4.7)")
    C("+5V_CARD", "GND", "10uF", b, FP["C0805"], note="card 5 V bulk")
    R("+3V3_REG", "+3V3_CARD", "10mR", b, FP["R2512"],
      note="card 3.3 V current shunt (M14): 10 mV/A; Kelvin-connect TP +3V3_REG and TP +3V3_CARD to its pads")
    R("+3V3_CARD", "GND", "470R", b, FP["R0805"], note="bleed, spec 4.5")
    LED("+5V", "1k5", b)
    LED("+5V_CARD", "1k5", b)
    LED("+3V3_CARD", "680R", b)
    for net in ("+5V", "+5V_CARD", "+3V3_CARD", "+3V3_REG", "NANO_VSYS", "+12V_CARD"):
        TP(net, b)
    FLAG("+5V_CARD", b)

    # --- 4.7 card 5 V switch (was relay K1)
    b = "Card power switch (spec 4.7)"
    P.append(Part("Q2", "Transistor_FET:AO3401A", "AO3401A", FP["SOT23"], {"1": "CARD5V_G", "2": "+5V", "3": "+5V_CARD"}, b,
                  fields={"Note": "high-side switch, +5V to +5V_CARD; ~60 mohm at Vgs -5 V"}))
    R("+5V", "CARD5V_G", "100k", b, note="Q2 gate pull-up: card off by default")
    C("CARD5V_G", "+5V", "1uF", b, note="Q2 soft start with the 10k: ~10 ms turn-on, limits card inrush")
    R("CARD5V_G", "CARD5V_PD", "10k", b, note="Q2 gate series, sets soft-start time")
    P.append(Part("Q1", "Transistor_FET:2N7002", "2N7002", FP["SOT23"],
                  {"1": "CARD_PWR_EN", "2": "GND", "3": "CARD5V_PD"}, b))
    R("CARD_PWR_EN", "GND", "100k", b, note="keeps the card off while the FPGA is unconfigured")
    P.append(Part("JP3", "Jumper:Jumper_2_Open", "Q2 bypass (bring-up)", FP["HDR1x2"], {"1": "+5V", "2": "+5V_CARD"}, b,
                  fields={"Note": "default open; pin header + jumper cap for ~3 A"}))

    # --- 4.1 / 4.4 12V card and Nano power
    b = "Nano power, card 12V (spec 4.1, 4.4)"
    P.append(Part("JP1", "Jumper:SolderJumper_2_Open", "+12V to card (default open)", FP["SJ_OPEN"],
                  {"1": "+12V_IN", "2": "+12V_CARD"}, b))
    n["D"] += 1
    P.append(Part(f"D{n['D']}", "Device:D_Schottky", "SS14", FP["SMA"], {"2": "+5V", "1": "NANO_VSYS_D"}, b,
                  fields={"Note": "D3 in spec: stops Nano USB back-feeding +5V"}))
    P.append(Part("JP2", "Jumper:SolderJumper_2_Bridged", "Nano VSYS (default closed)", FP["SJ_BRIDGED"],
                  {"1": "NANO_VSYS_D", "2": "NANO_VSYS"}, b))
    FLAG("NANO_VSYS", b)

    # --- Nano
    b = "DE0-Nano (spec 6)"
    by_pin = {(int(r["header"]), int(r["header_pin"])): r for r in asg}
    for h in (0, 1):
        nets = {}
        for r in (x for x in hdr if x["header"] == str(h)):
            p = int(r["pin"])
            num = f"{h}_{p}"
            if r["kind"] == "PWR_IN":
                nets[num] = "NANO_VSYS"
            elif r["kind"] == "GND":
                nets[num] = "GND"
            elif r["kind"] == "PWR_OUT":
                nets[num] = None            # pin 29: Nano 3.3 V, deliberately unconnected
            elif (h, p) in by_pin:
                nets[num] = by_pin[(h, p)]["port"]
            else:
                nets[num] = None
        P.append(Part("NANO1", "geforce2llm:DE0-Nano", "DE0-Nano", FP["NANO"], nets, b, unit=h + 1,
                      fields={"Note": f"pin plan {SCENARIO} (PROVISIONAL until M1/M8)"}))
    R("AGP_CLK", "AGP_CLK_CARD", "33R", b, note="within 5 mm of the Nano pin (spec 7.3)")
    R("+3V3_CARD", "CARD_PGOOD", "10k", b, note="CARD_PGOOD series (spec 4.5)")
    R("CARD_PGOOD", "GND", "47k", b, note="CARD_PGOOD pull-down (spec 4.5)")
    dbg = sorted((r for r in asg if r["port"].startswith("DBG")), key=lambda r: r["port"])
    jn = {str(i + 1): r["port"] for i, r in enumerate(dbg)}
    jn.update({"9": "GND", "10": "GND"})
    P.append(Part("J3", "Connector_Generic:Conn_02x05_Odd_Even", "Debug (8 x JA spare)", FP["HDR2x5"], jn, b))
    for r in dbg:
        R(r["port"], f"LED_{r['port']}", "1k", b, note=f"{r['port']} activity LED; ~1.3 mA load on the debug pin")
        P.append(Part(ref("D"), "Device:LED", "red", FP["LED"], {"2": f"LED_{r['port']}", "1": "GND"}, b))

    # --- AGP slot
    b = "AGP slot (spec 5)"
    for u, side in ((1, "A"), (2, "B")):
        nets = {r["pad"]: (r["net"] or None) for r in agp if r["side"] == side}
        P.append(Part("J4", "geforce2llm:AGP_Slot", "MS-8816 card edge", FP["SLOT"], nets, b, unit=u,
                      fields={"Note": "slot footprint PROVISIONAL until M5-M7"}))
    b = "Slot pull-ups and terminations (spec 5.1)"
    pu = {"B": [], "A": []}
    for r in agp:
        if r["treatment"] in ("PU", "FPGA+PU", "FPGA_IN+PU"):
            pu[r["side"]].append(r)
    for side in ("B", "A"):
        rs = sorted(pu[side], key=lambda r: int(r["pin"]))
        for i in range(0, len(rs), 4):
            grp = rs[i:i + 4]
            nets = {}
            for k, r in enumerate(grp, start=1):
                nets[str(k)] = r["net"]
                nets[str(9 - k)] = "+3V3_CARD"
            P.append(Part(ref("RN"), "Device:R_Pack04", "8k2", FP["RN4"], nets, b,
                          fields={"Note": f"side {side} pull-ups: " + ", ".join(r['pad'] for r in grp)}))
    for r in agp:
        if r["treatment"] == "FPGA+PD1K":
            R(r["net"], "GND", "1k", b, note=f"{r['pad']} {r['signal']} pull-down (spec 5.1)")
        if r["treatment"] == "NC+DNP_PD":
            R(r["net"], "GND", "DNP", b, dnp=True, note=f"{r['pad']} {r['signal']}: fit per section 12.2 diff")
        if r["treatment"] == "VREF":
            R("+3V3_CARD", r["net"], "1k5", b, note="Vref divider top")
            R(r["net"], "GND", "1k0", b, note="Vref divider bottom, 1.32 V")
            C(r["net"], "GND", "100nF", b)
        if r["treatment"] == "TP":
            TP(r["net"], b, FP["TP_PAD"])
    b = "Slot decoupling (spec 7.4)"
    for pos in (9, 16, 28, 34, 40, 47, 52, 58, 64):
        C("+3V3_CARD", "GND", "100nF", b, note=f"at slot position {pos}")
    C("+5V_CARD", "GND", "100nF", b, note="at B2/B3")
    C("+12V_CARD", "GND", "100nF", b, FP["C0805"], note="at A1")
    C("+3V3_CARD", "GND", "100uF", b, FP["C1210"], note="bulk within 20 mm of the slot")

    b = "Mechanical (spec 7.5)"
    for note in ("leg", "leg", "leg", "leg", "card support bracket (M9)"):
        n["H"] += 1
        P.append(Part(f"H{n['H']}", "Mechanical:MountingHole", "M3", FP["M3"], {}, b, fields={"Note": note}))
    add_sourcing(P)
    return P


# ---------------------------------------------------------------- writer
def U(*parts):
    return str(uuid.uuid5(uuid.NAMESPACE_URL, "geforce2llm-sch/" + "/".join(map(str, parts))))


def q(s):
    return '"' + str(s).replace("\\", "\\\\").replace('"', '\\"') + '"'


def snap(v):
    return round(v / 1.27) * 1.27


def text_len(s):
    return len(s) * 1.27 * 0.75 + 2.0


class Placed:
    def __init__(self, part, pins):
        self.part, self.pins = part, pins
        xs = [p["x"] for p in pins] or [0]
        ys = [p["y"] for p in pins] or [0]
        lab = {0: 0.0, 180: 0.0, 90: 0.0, 270: 0.0}
        for p in pins:
            net = part.nets.get(p["number"])
            if net:
                lab[int(p["angle"])] = max(lab[int(p["angle"])], text_len(net))
        # bbox in symbol coords (+y up), padded for body and labels
        self.x0 = min(min(xs), -2.54) - lab[0] - 2
        self.x1 = max(max(xs), 2.54) + lab[180] + 2
        self.y0 = min(min(ys), -2.54) - lab[90] - 4
        self.y1 = max(max(ys), 2.54) + lab[270] + 4
        # Reference/Value are centred on the origin: make room for the wider of the two
        half = max(text_len(part.value), text_len(part.ref)) / 2 + 1
        self.x0, self.x1 = min(self.x0, -half), max(self.x1, half)
        self.w, self.h = self.x1 - self.x0, self.y1 - self.y0
        self.at = (0.0, 0.0)


def layout(parts):
    blocks = []
    for p in parts:
        if not blocks or blocks[-1][0] != p.block:
            blocks.append((p.block, []))
        blocks[-1][1].append(p)
    placed, texts = [], []
    # big parts (Nano, slot) get their own columns; the rest flow in columns of fixed width
    col_x, col_top, max_h = 20.0, 30.0, 0.0
    PAGE_H = 560.0
    x, y = col_x, col_top
    col_w = 0.0
    for name, ps in blocks:
        items = []
        for p in ps:
            pins = [pp for pp in lib_pins(p.lib_id) if pp["unit"] in (0, p.unit)]
            items.append(Placed(p, pins))
        # block: lay items in rows of width <= 150 mm
        row_w_max = max(150.0, max(i.w for i in items) + 2)
        rows, cur, cw = [], [], 0.0
        for it in items:
            if cur and cw + it.w > row_w_max:
                rows.append(cur)
                cur, cw = [], 0.0
            cur.append(it)
            cw += it.w
        if cur:
            rows.append(cur)
        bh = 10 + sum(max(i.h for i in r) for r in rows)
        bw = max(sum(i.w for i in r) for r in rows)
        if y + bh > PAGE_H and y > col_top:
            x += col_w + 15
            y, col_w = col_top, 0.0
        texts.append((name, x, y + 4))
        yy = y + 10
        for r in rows:
            xx = x
            rh = max(i.h for i in r)
            for it in r:
                # symbol origin so that bbox top-left sits at (xx, yy); schematic y = origin_y - sym_y
                ox = snap(xx - it.x0)
                oy = snap(yy + it.y1)
                it.at = (ox, oy)
                placed.append(it)
                xx += it.w
            yy += rh
        y = yy + 12
        col_w = max(col_w, bw)
    width = x + col_w + 20
    return placed, texts, width


def label_for(px, py, ang, net, uid):
    # pin angle = direction from connection point towards the body; label points away from it
    la = {0: 180, 180: 0, 90: 270, 270: 90}[int(ang) % 360]
    just = "right" if la in (180, 270) else "left"
    return (f'\t(label {q(net)} (at {px:.2f} {py:.2f} {la}) (fields_autoplaced yes)\n'
            f'\t\t(effects (font (size 1.27 1.27)) (justify {just} bottom)) (uuid "{uid}"))\n')


def write(parts):
    placed, texts, width = layout(parts)
    root = U("root")
    paper = "A0" if width > 841 else "A1"
    lib_ids = sorted({p.lib_id for p in parts})
    out = [f'(kicad_sch (version 20250114) (generator "gen_schematic") (generator_version "10.0")\n'
           f'\t(uuid "{root}")\n\t(paper "{paper}")\n'
           f'\t(title_block (title "DE0-Nano AGP carrier") (rev "A-draft") (company "geforce2llm")\n'
           f'\t\t(comment 1 "Generated by scripts/gen_schematic.py from spec Rev 3.3. Do not edit by hand.")\n'
           f'\t\t(comment 2 "Pin plan {SCENARIO}: PROVISIONAL until M1/M8. Slot and Nano footprints PROVISIONAL."))\n',
           "\t(lib_symbols\n"]
    for lid in lib_ids:
        out.append("\t\t" + raw_symbol(lid).replace("\n", "\n\t\t") + "\n")
    out.append("\t)\n")
    for name, x, y in texts:
        out.append(f'\t(text {q(name)} (exclude_from_sim no) (at {x:.2f} {y:.2f} 0)\n'
                   f'\t\t(effects (font (size 2.54 2.54) (bold yes)) (justify left bottom)) (uuid "{U("t", name)}"))\n')
    for it in placed:
        p = it.part
        ox, oy = it.at
        ref_y = oy - it.y1 + 4 - 1.27
        val_y = oy - it.y0 - 4 + 2.54
        out.append(f'\t(symbol (lib_id {q(p.lib_id)}) (at {ox:.2f} {oy:.2f} 0) (unit {p.unit})\n'
                   f'\t\t(exclude_from_sim no) (in_bom {"no" if p.ref.startswith(("#", "H")) or p.fp in (FP["TP_PAD"], FP["SLOT"]) or p.dnp or p.lib_id.startswith("Jumper:SolderJumper") else "yes"})'
                   f' (on_board {"no" if p.ref.startswith("#") else "yes"}) (dnp {"yes" if p.dnp else "no"})\n'
                   f'\t\t(uuid "{U(p.ref, p.unit)}")\n')
        hide_ref = " (hide yes)" if p.ref.startswith("#") else ""
        out.append(f'\t\t(property "Reference" {q(p.ref)} (at {ox:.2f} {ref_y:.2f} 0) (effects (font (size 1.27 1.27)){hide_ref}))\n')
        out.append(f'\t\t(property "Value" {q(p.value)} (at {ox:.2f} {val_y:.2f} 0) (effects (font (size 1.27 1.27))))\n')
        out.append(f'\t\t(property "Footprint" {q(p.fp)} (at {ox:.2f} {oy:.2f} 0) (effects (font (size 1.27 1.27)) (hide yes)))\n')
        out.append(f'\t\t(property "Datasheet" "" (at {ox:.2f} {oy:.2f} 0) (effects (font (size 1.27 1.27)) (hide yes)))\n')
        for k, v in p.fields.items():
            out.append(f'\t\t(property {q(k)} {q(v)} (at {ox:.2f} {oy:.2f} 0) (effects (font (size 1.27 1.27)) (hide yes)))\n')
        for pp in it.pins:
            out.append(f'\t\t(pin {q(pp["number"])} (uuid "{U(p.ref, p.unit, "pin", pp["number"])}"))\n')
        out.append(f'\t\t(instances (project {q(PROJECT)} (path "/{root}" (reference {q(p.ref)}) (unit {p.unit}))))\n\t)\n')
        for pp in it.pins:
            px, py = ox + pp["x"], oy - pp["y"]
            net = p.nets.get(pp["number"])
            if net:
                out.append(label_for(px, py, pp["angle"], net, U(p.ref, p.unit, "lab", pp["number"])))
            elif pp["type"] != "no_connect" and not pp["hidden"]:
                out.append(f'\t(no_connect (at {px:.2f} {py:.2f}) (uuid "{U(p.ref, p.unit, "nc", pp["number"])}"))\n')
    out.append('\t(sheet_instances (path "/" (page "1")))\n)\n')
    SCH.write_text("".join(out))
    return paper, len(placed)


def write_project():
    """Write/merge the .kicad_pro: only meta and sheets are ours; keep everything else (net classes and
    rules from gen_pcb.py, settings KiCad adds when the project is opened)."""
    path = KDIR / f"{PROJECT}.kicad_pro"
    pro = json.loads(path.read_text()) if path.exists() else {}
    pro.setdefault("meta", {})["filename"] = f"{PROJECT}.kicad_pro"
    pro["meta"].setdefault("version", 3)
    pro["sheets"] = [[U("root"), "Root"]]
    pro.setdefault("boards", [])
    pro.setdefault("text_variables", {})
    path.write_text(json.dumps(pro, indent=2) + "\n")
    (KDIR / "sym-lib-table").write_text(
        '(sym_lib_table\n  (version 7)\n  (lib (name "geforce2llm")(type "KiCad")(uri "${KIPRJMOD}/lib/geforce2llm.kicad_sym")(options "")(descr "project symbols, generated"))\n)\n')
    (KDIR / "fp-lib-table").write_text(
        '(fp_lib_table\n  (version 7)\n  (lib (name "geforce2llm")(type "KiCad")(uri "${KIPRJMOD}/lib/geforce2llm.pretty")(options "")(descr "project footprints, generated"))\n)\n')


def main():
    parts = circuit()
    write_project()
    paper, count = write(parts)
    print(f"wrote {SCH.relative_to(ROOT)}: {count} symbol units, paper {paper}")


if __name__ == "__main__":
    main()
