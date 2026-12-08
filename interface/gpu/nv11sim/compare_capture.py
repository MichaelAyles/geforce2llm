"""Compare the simulator's scanout with a frame from the capture chain (VGA -> HDMI converter -> MS2130, 1920x1080).

    compare_capture.py SIM.png CAPTURE.png|URL [--map AX BX AY BY] [--fit] [--tol 48] [--out diff.png]

SIM.png: what the simulated CRTC scans out (nv11sim/run.py --frame SIM.png SCRIPT ...), screen resolution.
CAPTURE: a saved capture frame, or the live grabber (http://127.0.0.1:8090/frame.png).
The screen -> capture geometry is capture = a * screen + b per axis: crtc.CAPTURE_MAPS by default (MEASURED for
1600x1200: 1.2271 x + 0.2, 0.8996 y + 0.4, no letterbox, right ~36 columns cropped; ASSUMED for 640x480), or
--map, or --fit (search a, b per axis on row / column brightness profiles, starting from the default).
Colours go through the analog DAC and the converter, so they are compared with a tolerance (--tol, max channel
difference), and the report gives, for each distinct simulated colour, the mean captured colour (a calibration
table for the analog chain). Pixels near an edge of the resampled image (one capture pixel either side) are left
out of the count: the converter's scaler blurs them.
"""
import argparse
import io
import os
import sys
import urllib.request

import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from crtc import CAPTURE_MAPS, to_capture  # noqa: E402


def load(src):
    if src.startswith("http://") or src.startswith("https://"):
        with urllib.request.urlopen(src, timeout=10) as r:
            return np.array(Image.open(io.BytesIO(r.read())).convert("RGB"))
    return np.array(Image.open(src).convert("RGB"))


def profile_fit(sim_prof, cap_prof, a0, b0, n_cap):
    """1-D: find a, b with cap_prof[a * i + b] ~ sim_prof[i] (normalised correlation), around (a0, b0)"""
    s = (sim_prof - sim_prof.mean()) / (sim_prof.std() + 1e-9)
    c = (cap_prof - cap_prof.mean()) / (cap_prof.std() + 1e-9)
    best = (-1e9, a0, b0)
    X = np.arange(n_cap)
    for a in np.linspace(a0 * 0.97, a0 * 1.03, 121):
        for b in np.arange(b0 - 30, b0 + 30.01, 0.5):
            idx = np.floor((X + 0.5 - b) / a).astype(np.int64)
            ok = (idx >= 0) & (idx < len(s))
            if ok.sum() < n_cap * 0.3:
                continue
            score = float(np.mean(s[idx[ok]] * c[ok]))
            if score > best[0]:
                best = (score, a, b)
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("sim")
    ap.add_argument("capture")
    ap.add_argument("--map", type=float, nargs=4, metavar=("AX", "BX", "AY", "BY"))
    ap.add_argument("--fit", action="store_true")
    ap.add_argument("--tol", type=int, default=48)
    ap.add_argument("--out")
    a = ap.parse_args()
    sim = load(a.sim)
    cap = load(a.capture)
    h, w = sim.shape[:2]
    H, W = cap.shape[:2]
    amap = tuple(a.map) if a.map else CAPTURE_MAPS.get((w, h))
    if amap is None:
        amap = (H / h * 4 / 3 * h / w, (W - H * 4 / 3) / 2, H / h, 0.0)
        print(f"no capture map for {w}x{h}: assuming a 4:3 letterbox {amap}")
    if a.fit:
        lum_s = sim.astype(np.float64).mean(2)
        lum_c = cap.astype(np.float64).mean(2)
        sx, ax, bx = profile_fit(lum_s.mean(0), lum_c.mean(0), amap[0], amap[1], W)
        sy, ay, by = profile_fit(lum_s.mean(1), lum_c.mean(1), amap[2], amap[3], H)
        print(f"fit: capture_x = {ax:.4f} * x + {bx:.2f} (corr {sx:.3f}); capture_y = {ay:.4f} * y + {by:.2f} "
              f"(corr {sy:.3f})")
        amap = (ax, bx, ay, by)
    exp, mask = to_capture(sim, W, H, amap)
    # interior: the expected colour is the same one capture pixel left/right/up/down (no scaler blur there)
    interior = mask.copy()
    interior[0, :] = interior[-1, :] = interior[:, 0] = interior[:, -1] = False
    e = exp.astype(np.int16)
    for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
        interior &= np.all(e == np.roll(np.roll(e, dy, 0), dx, 1), axis=2)
    d = np.abs(exp.astype(np.int16) - cap.astype(np.int16)).max(2)
    bad = interior & (d > a.tol)
    n_int = int(interior.sum())
    print(f"screen {w}x{h} -> capture {W}x{H} with map x {amap[0]:.4f}*x+{amap[1]:.2f}, y {amap[2]:.4f}*y+{amap[3]:.2f}")
    print(f"screen visible in the capture: {int(mask.sum())} capture pixels; compared (interior) {n_int}; "
          f"outside tolerance {a.tol}: {int(bad.sum())} ({100.0 * bad.sum() / max(n_int, 1):.2f}%)")
    print(f"mean |difference| on the interior: {d[interior].mean():.1f} levels (max channel)")
    # calibration: simulated colour -> captured colour
    flat = exp[interior].reshape(-1, 3)
    capf = cap[interior].reshape(-1, 3)
    keys, inv, counts = np.unique(flat, axis=0, return_inverse=True, return_counts=True)
    order = np.argsort(-counts)[:16]
    print("simulated RGB -> mean captured RGB (pixels):")
    for k in order:
        m = capf[inv.ravel() == k].mean(0)
        print(f"  {tuple(int(v) for v in keys[k])} -> ({m[0]:.0f}, {m[1]:.0f}, {m[2]:.0f})  [{counts[k]}]")
    if a.out:
        out = cap.copy() // 2
        out[bad] = (255, 0, 255)
        out[~mask] = (0, 64, 0)
        Image.fromarray(out).save(a.out)
        print(f"diff image: {a.out} (magenta: outside tolerance; green: no screen pixel there)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
