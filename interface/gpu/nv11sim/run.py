#!/usr/bin/env python3
"""Run an unmodified host script against the simulated NV11 instead of the card.

  nv11sim/run.py [options] SCRIPT [script args ...]

  --hazards raise|record|emulate   what to do on a known card failure mode (default raise; see common.py)
  --mode 0x101                     VBE mode the simulated VBIOS left (CRTC/DAC geometry for scanout); 0 = none
  --frame out.png                  at exit, save the picture the CRTC scans out
  --report                         at exit, print the simulator's summary (hazards, unverified features used)

The script's `import teensy` gets a stand-in module (link.install) whose TeensyLink / TeensyAgp drive one shared
Nv11Sim; nv11.Nv11 then does its real bring-up against it. Examples:
  nv11sim/run.py nv11.py --teensy                           the bring-up self test
  nv11sim/run.py exec/run_mz.py --card --check --tokens 8   Minueza, simulator vs SimCard in lockstep
  nv11sim/run.py --hazards emulate jump_trick.py --only barrier
"""
import argparse
import atexit
import os
import runpy
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--hazards", default=None, choices=["raise", "record", "emulate"])
    ap.add_argument("--mode", type=lambda v: int(v, 0), default=0x101)
    ap.add_argument("--frame")
    ap.add_argument("--report", action="store_true")
    ap.add_argument("script")
    ap.add_argument("args", nargs=argparse.REMAINDER)
    a = ap.parse_args()
    import link
    card = link.install(hazards=a.hazards, mode=a.mode)

    def at_exit():
        if a.frame:
            from PIL import Image
            Image.fromarray(card.frame()).save(a.frame)
            print(f"[nv11sim] scanout saved to {a.frame}", file=sys.stderr)
        if a.report:
            s = card.summary()
            print(f"[nv11sim] {s}", file=sys.stderr)
            for kind, msg, _ in card.policy.events[:10]:
                print(f"[nv11sim] hazard {kind}: {msg}", file=sys.stderr)
    atexit.register(at_exit)
    script = os.path.abspath(a.script)
    sys.argv = [script] + a.args
    sys.path.insert(0, os.path.dirname(script))
    runpy.run_path(script, run_name="__main__")


if __name__ == "__main__":
    main()
