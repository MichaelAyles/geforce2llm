#!/usr/bin/env python3
"""Measure where the card's screen lands in the capture frame, and give the result to capture_server's overlay.

  calibrate_map.py [--w 1600 --h 1200] [--pitch 2048] [--start 0] [--server http://127.0.0.1:8090] [--dry]

Draws a test pattern into the visible framebuffer: S8 bytes in the diverging palette, 128 (black) everywhere,
red bars (255) 4 pixels wide at unevenly spaced columns, blue bars (0) at unevenly spaced rows. Then it grabs a
fresh frame from capture_server, finds the bars, fits capture_x = ax x + bx and capture_y = ay y + by (x, y in
screen-pixel edge coordinates, as the overlay uses them), and POSTs the map to /map.

Why: the VGA-to-HDMI converter re-locks its horizontal position whenever the signal comes back (power cycle, mode
set), and the picture can move by tens of pixels. mz_loop.py calls calibrate() itself, after the mode set and
before the model load overwrites the pattern. Standalone, it needs the bridge firmware and a POSTed card in the
mode to measure (it sets the palette, pitch and start, not the mode).
"""
import argparse
import os
import io
import json
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

BAR1 = 0xD0000000
XS = (24, 190, 430, 700, 1010, 1330, 1540)    # bar columns at 1600 wide (scaled for other widths); uneven on purpose
YS = (16, 300, 610, 900, 1170)                # bar rows at 1200 high
BAR = 4


def bars(w, h):
    xs = sorted({int(round(x * w / 1600)) for x in XS if x * w / 1600 + BAR <= w})
    ys = sorted({int(round(y * h / 1200)) for y in YS if y * h / 1200 + BAR <= h})
    return xs, ys


def pattern(w, h, pitch):
    xs, ys = bars(w, h)
    img = np.full((h, pitch), 128, np.uint8)
    for y in ys:
        img[y:y + BAR, :w] = 0                # blue
    for x in xs:
        img[:, x:x + BAR] = 255               # red, drawn over the blue rows
    return img


def draw(agp, w, h, pitch, start=0):
    words = pattern(w, h, pitch).view("<u4").ravel()
    agp.burst32(BAR1 + start, [int(v) for v in words])
    agp.flush()


def frame(server):
    from PIL import Image
    with urllib.request.urlopen(server + "/frame.png?fresh=1", timeout=10) as r:
        return np.asarray(Image.open(io.BytesIO(r.read())).convert("RGB")).astype(int)


def centres(profile, min_frac=0.35):
    """centres (pixel-edge coordinates) of the runs where profile is above min_frac of its maximum"""
    if profile.max() <= 0:
        return []
    on = profile > min_frac * profile.max()
    out, i = [], 0
    while i < len(on):
        if on[i]:
            j = i
            while j < len(on) and on[j]:
                j += 1
            c = np.arange(i, j)
            out.append(float((c * profile[i:j]).sum() / profile[i:j].sum()) + 0.5)
            i = j
        else:
            i += 1
    return out


def fit(expected, found):
    """match the found bar centres to a consecutive run of the expected bars (either end may be cropped) and fit a
    line; -> (a, b, rms) or None"""
    best = None
    n = len(found)
    if n < 3:
        return None
    for k in range(len(expected) - n + 1):
        e = np.array(expected[k:k + n], float) + BAR / 2
        a, b = np.polyfit(e, found, 1)
        rms = float(np.sqrt(np.mean((a * e + b - np.array(found)) ** 2)))
        if a > 0 and (best is None or rms < best[2]):
            best = (float(a), float(b), rms)
    return best


def measure(img, w, h):
    """-> ([ax, bx, ay, by], report) from a capture frame of the pattern"""
    r, g, b = img[..., 0], img[..., 1], img[..., 2]
    red = ((r > 90) & (r > 2 * b + 30)).astype(float)
    blue = ((b > 90) & (b > 2 * r + 30)).astype(float)
    xs, ys = bars(w, h)
    fx = fit(xs, centres(red.sum(axis=0)))
    fy = fit(ys, centres(blue.sum(axis=1)))
    if fx is None or fy is None:
        raise RuntimeError(f"pattern not found in the capture (columns {fx}, rows {fy})")
    m = [round(fx[0], 4), round(fx[1], 1), round(fy[0], 4), round(fy[1], 1)]
    return m, f"map {m}: rms {fx[2]:.2f} px across, {fy[2]:.2f} px down"


def post_map(server, m):
    req = urllib.request.Request(server + "/map", data=json.dumps({"map": m}).encode(),
                                 headers={"Content-Type": "application/json"}, method="POST")
    urllib.request.urlopen(req, timeout=5).read()


def calibrate(agp, w, h, pitch, start=0, server=None, timeout=15.0, post=True):
    """draw the pattern, measure it in the capture, post the map; -> (map, report). The caller has set the mode,
    palette (diverging), pitch and start. Right after a mode set the converter shows black or blue for 5+ s while
    it re-locks, so frames are tried until the pattern is found or timeout s pass (then the last error is raised,
    and the last frame is kept in ~/.cache/geforce2llm/calibrate_fail.png)."""
    server = server or os.environ.get("GF2_CAPTURE", "http://127.0.0.1:8090")
    draw(agp, w, h, pitch, start)
    t0, err, img = time.time(), None, None
    while time.time() - t0 < timeout:
        time.sleep(0.5)
        try:
            img = frame(server)
            m, rep = measure(img, w, h)
            break
        except (RuntimeError, OSError) as e:
            err = e
    else:
        if img is not None:
            from PIL import Image
            out = Path.home() / ".cache" / "geforce2llm" / "calibrate_fail.png"
            out.parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(img.astype(np.uint8)).save(out)
        raise RuntimeError(f"{err} after {timeout:g} s")
    if post:
        post_map(server, m)
    return m, rep + f" (after {time.time() - t0:.1f} s)"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--w", type=int, default=1600)
    ap.add_argument("--h", type=int, default=1200)
    ap.add_argument("--pitch", type=int, default=None, help="default: --w")
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--server", default=os.environ.get("GF2_CAPTURE", "http://127.0.0.1:8090"))
    ap.add_argument("--dry", action="store_true", help="measure and print, don't post the map")
    a = ap.parse_args()
    import scanout
    import teensy
    link = teensy.TeensyLink()
    if not link.enable(True) & 2:
        sys.exit("Teensy link would not enable")
    agp = teensy.TeensyAgp(link)
    pitch = a.pitch or a.w
    scanout.palette(agp, "diverging")
    scanout.set_pitch(agp, pitch)
    scanout.set_start(agp, a.start)
    m, rep = calibrate(agp, a.w, a.h, pitch, a.start, a.server, post=not a.dry)
    print(rep + ("" if a.dry else f" -> posted to {a.server}/map"))
    link.close()


if __name__ == "__main__":
    main()
