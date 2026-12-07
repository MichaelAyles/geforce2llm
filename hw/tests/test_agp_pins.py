"""Count checks on spec/agp_pins.csv (spec section 9, Claude Code item 2).

Run: python3 tests/test_agp_pins.py   (or pytest)
"""
import csv
import pathlib

CSV = pathlib.Path(__file__).resolve().parents[1] / "spec" / "agp_pins.csv"

FPGA_TREATMENTS = {"FPGA", "FPGA+PU", "FPGA_IN+PU", "FPGA+PD1K", "FPGA_CLK"}
PU_TREATMENTS = {"PU", "FPGA+PU", "FPGA_IN+PU"}
ALL_TREATMENTS = FPGA_TREATMENTS | PU_TREATMENTS | {"PWR", "NC", "TP", "NC+DNP_PD", "VREF"}


def rows():
    with open(CSV, newline="") as f:
        return list(csv.DictReader(f))


def test_treatments_known():
    for r in rows():
        assert r["treatment"] in ALL_TREATMENTS, r


def test_fpga_counts():
    rs = rows()
    a = [r for r in rs if r["side"] == "A" and r["treatment"] in FPGA_TREATMENTS]
    b = [r for r in rs if r["side"] == "B" and r["treatment"] in FPGA_TREATMENTS]
    assert len(a) == 25, len(a)
    assert len(b) == 24, len(b)


def test_power_counts():
    rs = rows()
    count = lambda net: sum(1 for r in rs if r["net"] == net)
    assert count("+3V3_CARD") == 17
    assert count("+5V") == 2          # B2/B3 straight off the 5 V buck (Rev 3.6, no card switch)
    assert count("+12V_CARD") == 1
    assert count("GND") == 16


def test_no_pads_in_notches():
    for r in rows():
        assert not (22 <= int(r["pin"]) <= 25 or 42 <= int(r["pin"]) <= 45), r


def test_every_position_present():
    rs = rows()
    want = {f"{s}{p}" for s in "AB" for p in range(1, 67) if not (22 <= p <= 25 or 42 <= p <= 45)}
    assert {r["pad"] for r in rs} == want
    assert len(rs) == len(want) == 116


def test_pullups():
    rs = rows()
    pu = [r for r in rs if r["treatment"] in PU_TREATMENTS]
    assert len(pu) == 20, len(pu)
    assert sum(1 for r in pu if r["side"] == "B") == 12
    assert sum(1 for r in pu if r["side"] == "A") == 8


def test_signal_nets_unique():
    rs = rows()
    nets = [r["net"] for r in rs if r["net"] and r["treatment"] not in ("PWR",)]
    assert len(nets) == len(set(nets)), "duplicate signal net"


if __name__ == "__main__":
    import sys
    fails = 0
    for name, fn in sorted(globals().items()):
        if name.startswith("test_"):
            try:
                fn()
                print("PASS", name)
            except AssertionError as e:
                fails += 1
                print("FAIL", name, e)
    sys.exit(1 if fails else 0)
