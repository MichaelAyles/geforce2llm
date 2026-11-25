#!/usr/bin/env python3
"""Look up JLCPCB/LCSC parts: basic vs extended, stock, package, description.

  python3 scripts/lcsc_lookup.py C25804 C14663 ...        check specific part numbers
  python3 scripts/lcsc_lookup.py -s "8.2k 0603 array" ...  keyword search, basic parts first

Uses JLCPCB's public parts-search endpoint (the one behind jlcpcb.com/parts). Only part numbers or
search keywords are sent.
"""
import json
import sys
import urllib.request

URL = "https://jlcpcb.com/api/overseas-pcb-order/v1/shoppingCart/smtGood/selectSmtComponentList"


def query(keyword, n=10):
    req = urllib.request.Request(URL, data=json.dumps({"keyword": keyword, "currentPage": 1, "pageSize": n}).encode(),
                                 headers={"Content-Type": "application/json", "User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=30) as r:
        d = json.load(r)
    return ((d.get("data") or {}).get("componentPageInfo") or {}).get("list") or []


def row(c):
    return dict(lcsc=c.get("componentCode"), type="basic" if c.get("componentLibraryType") == "base" else
                ("preferred" if c.get("preferredComponentFlag") else "extended"),
                stock=c.get("stockCount"), mpn=c.get("componentModelEn"), pkg=c.get("componentSpecificationEn"),
                mfr=c.get("componentBrandEn"), desc=(c.get("describe") or "")[:90])


def lookup(code):
    for c in query(code, 5):
        if c.get("componentCode") == code:
            return row(c)
    return None


def fmt(r):
    return f"{r['lcsc']:>9} {r['type']:9} stock {r['stock']:>9} {r['mfr'][:14]:14} {r['mpn'][:28]:28} {r['pkg'][:12]:12} {r['desc']}"


def main():
    args = sys.argv[1:]
    if args and args[0] == "-s":
        for kw in args[1:]:
            print(f"== {kw}")
            rs = sorted((row(c) for c in query(kw, 25)), key=lambda r: (r["type"] != "basic", r["type"] != "preferred",
                                                                         -(r["stock"] or 0)))
            for r in rs[:8]:
                print("  " + fmt(r))
    else:
        for code in args:
            r = lookup(code)
            print(fmt(r) if r else f"{code:>9} NOT FOUND")


if __name__ == "__main__":
    main()
