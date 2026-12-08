#!/usr/bin/env python3
"""Grab one frame from the USB capture card (MacroSilicon MS2130, "USB3 Video") to a PNG.

  grab.py [out.png] [--device /dev/videoN] [--size 1920x1080]
  grab.py clip.mp4 --video 5          a 5 s video (needs capture_server.py)

If capture_server.py is running (the live view), the frame comes from it: the newest frame after the request,
no warm-up. Otherwise the device is opened here.

The card's VGA output reaches the capture card's HDMI input through a VGA-to-HDMI converter. A black frame
means no signal, or a grab taken before the capture card re-locked (see --warmup).
"""
import argparse
import os
import glob
import subprocess
import sys
import urllib.error
import urllib.request
from pathlib import Path


def find_device():
    for d in sorted(glob.glob("/sys/class/video4linux/video*")):
        name = Path(d, "name").read_text().strip()
        if "USB3 Video" in name:
            idx = Path(d, "index").read_text().strip() if Path(d, "index").exists() else "0"
            if idx == "0":
                return "/dev/" + Path(d).name
    return None


SERVER = os.environ.get("GF2_CAPTURE", "http://127.0.0.1:8090")   # capture_server.py; GF2_CAPTURE elsewhere (the Precision: :8097)


def from_server(out, video=None):
    """Grab through capture_server.py; False if it isn't running."""
    try:
        if video:
            url = f"{SERVER}/record?seconds={video}&out={Path(out).resolve()}"
            urllib.request.urlopen(url, timeout=video + 60).read()
        else:
            data = urllib.request.urlopen(f"{SERVER}/frame.png", timeout=10).read()
            Path(out).write_bytes(data)
        return True
    except (urllib.error.URLError, ConnectionError):
        return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out", nargs="?", default="frame.png")
    ap.add_argument("--device")
    ap.add_argument("--size", default="1920x1080")
    ap.add_argument("--warmup", type=float, default=5.0,
                    help="seconds to let the capture card re-handshake on HDMI after the stream opens (it needs ~3 s)")
    ap.add_argument("--video", type=float, help="record this many seconds to out (.mp4) instead (server only)")
    ap.add_argument("--direct", action="store_true", help="open the device even if capture_server.py runs")
    a = ap.parse_args()
    if not a.direct and from_server(a.out, a.video):
        print(f"{SERVER} -> {a.out}")
        return
    if a.video:
        sys.exit("--video needs capture_server.py running")
    dev = a.device or find_device()
    if not dev:
        sys.exit("capture card not found (looking for a V4L2 device named 'USB3 Video')")
    # opening the stream makes the MS2130 restart its HDMI link (hot-plug), so the source has to re-handshake:
    # frames are black for ~3 s (measured 2026-12-07). Take the first frame after the warm-up.
    subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-f", "v4l2", "-input_format", "yuyv422",
                    "-video_size", a.size, "-i", dev, "-vf", f"setpts=PTS-STARTPTS,select=gte(t\\,{a.warmup})",
                    "-frames:v", "1", "-y", a.out], check=True, timeout=30 + a.warmup)
    print(f"{dev} -> {a.out}")


if __name__ == "__main__":
    main()
