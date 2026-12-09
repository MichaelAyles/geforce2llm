#!/usr/bin/env python3
"""Publish a 1920x1080 video source to a WHIP endpoint (Cloudflare Stream WebRTC input).

  whip_publish.py --url-file ~/.config/geforce2llm/whip-raw.url --mjpeg http://127.0.0.1:8097/stream
  whip_publish.py --url-file ~/.config/geforce2llm/whip-overlay.url --x11-title "GeForce2 stream"

The WHIP URL carries the input's secret, so it is read from a file (keep it mode 600), never
given on the command line. ffmpeg turns the source into raw yuv420p frames; aiortc encodes them
as H.264 constrained baseline (what Cloudflare's WHIP accepts) and sends them. Nothing is
recorded: WebRTC inputs are not recordable, so they use no Stream storage, only delivery minutes
while someone watches. Reconnects on its own if the source, the connection or the endpoint drops.
"""
import argparse
import asyncio
import fractions
import os
import subprocess
import threading
import time

import aiohttp
import av
import numpy as np
from yarl import URL
from aiortc import RTCPeerConnection, RTCRtpSender, RTCSessionDescription, VideoStreamTrack
from aiortc.codecs import h264

W, H = 1920, 1080


class FfmpegSource:
    """Keeps the newest frame from an ffmpeg rawvideo pipe; restarts ffmpeg if it exits."""

    def __init__(self, cmd, env=None, title=None):
        self.cmd, self.env, self.title = cmd, env, title
        self.frame, self.n = None, 0
        self.cv = threading.Condition()
        threading.Thread(target=self.run, daemon=True).start()

    def run(self):
        size = W * H * 3 // 2
        while True:
            cmd = self.cmd
            if self.title:  # find the window afresh each time: it changes if the browser restarts
                wid = find_window(self.title, self.env)
                if not wid:
                    print(f"no window titled {self.title!r}; retrying", flush=True)
                    time.sleep(5)
                    continue
                cmd = [wid if c == "{wid}" else c for c in cmd]
            p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, env=self.env)
            while True:
                buf = p.stdout.read(size)
                if not buf or len(buf) < size:
                    break
                with self.cv:
                    self.frame, self.n = buf, self.n + 1
                    self.cv.notify_all()
            p.kill()
            p.wait()
            print("source ended; restarting in 2 s", flush=True)
            time.sleep(2)


def find_window(title, env):
    out = subprocess.run(["xwininfo", "-root", "-tree"], capture_output=True, text=True, env=env).stdout
    for line in out.splitlines():
        parts = line.split()
        if parts and parts[0].startswith("0x") and title in line and "1920x" in line:
            return parts[0]
    return None


class SourceTrack(VideoStreamTrack):
    def __init__(self, src, fps):
        super().__init__()
        self.src, self.fps, self.t0, self.i = src, fps, None, 0

    async def recv(self):
        if self.t0 is None:
            self.t0 = time.monotonic()
        self.i += 1
        due = self.t0 + self.i / self.fps
        delay = due - time.monotonic()
        if delay > 0:
            await asyncio.sleep(delay)
        elif delay < -1:  # fell behind (e.g. a stall): don't try to catch up
            self.t0, self.i = time.monotonic(), 0
        buf = self.src.frame
        if buf is None:
            arr = np.zeros((H * 3 // 2, W), np.uint8)
            arr[H:] = 128
        else:
            arr = np.frombuffer(buf, np.uint8).reshape(H * 3 // 2, W)
        f = av.VideoFrame.from_ndarray(arr, format="yuv420p")
        f.pts = int((time.monotonic() - (self.t0 or 0)) * 90000)
        f.time_base = fractions.Fraction(1, 90000)
        return f


async def publish_once(url, track):
    pc = RTCPeerConnection()
    tr = pc.addTransceiver(track, direction="sendonly")
    caps = RTCRtpSender.getCapabilities("video").codecs
    h = [c for c in caps if c.mimeType == "video/H264" and "42e01f" in str(c.parameters.get("profile-level-id", ""))]
    tr.setCodecPreferences(h + [c for c in caps if c.mimeType == "video/rtx"])
    await pc.setLocalDescription(await pc.createOffer())
    done = asyncio.Event()

    @pc.on("connectionstatechange")
    async def _():
        print("connection:", pc.connectionState, flush=True)
        if pc.connectionState in ("failed", "closed"):
            done.set()

    resource = None
    async with aiohttp.ClientSession() as s:
        async with s.post(url, data=pc.localDescription.sdp, headers={"Content-Type": "application/sdp"}) as r:
            body = await r.text()
            if r.status not in (200, 201):
                await pc.close()
                raise RuntimeError(f"WHIP POST {r.status}: {body[:200]}")
            resource = r.headers.get("Location")
        await pc.setRemoteDescription(RTCSessionDescription(sdp=body, type="answer"))
        try:
            await done.wait()
        finally:
            await pc.close()
            if resource:
                try:
                    await s.delete(URL(url).join(URL(resource)))
                except Exception:
                    pass


class _Ctx:
    """Wraps aiortc's libx264 context so extra x264 options are added when aiortc sets its own."""

    extra = {}

    def __init__(self, c):
        object.__setattr__(self, "_c", c)

    def __getattr__(self, k):
        return getattr(self._c, k)

    def __setattr__(self, k, v):
        if k == "options":
            v = {**v, **self.extra}
        setattr(self._c, k, v)


class _Av:
    """Stands in for the av module inside aiortc.codecs.h264, to hand out wrapped encoder contexts."""

    class CodecContext:
        @staticmethod
        def create(name, mode):
            return _Ctx(av.CodecContext.create(name, mode))

    def __getattr__(self, k):
        return getattr(av, k)


def tune_h264(kbps):
    # aiortc caps H.264 at 3 Mbit/s, too little for 1080p of fine detail. It also tears down and rebuilds the
    # encoder (a fresh keyframe, a visible pulse) whenever the receiver's bandwidth estimate moves by 10%, so
    # pin the rate. And without VBV a 1080p keyframe leaves as one big burst that loses packets on the way:
    # cap the rate over half a second so keyframes are spread out.
    h264.DEFAULT_BITRATE = h264.MIN_BITRATE = h264.MAX_BITRATE = kbps * 1000
    # and aiortc leaves x264 on its default "medium" preset: ~3 cores per 1080p30 stream, enough with two of them to
    # hold a 12-thread desktop at its thermal limit. veryfast is a fraction of that for a small loss at this bitrate.
    _Ctx.extra = {"preset": "veryfast", "x264-params": f"vbv-maxrate={kbps}:vbv-bufsize={kbps // 2}"}
    h264.av = _Av()


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url-file", required=True)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--mjpeg", help="multipart MJPEG URL, e.g. capture_server's /stream")
    g.add_argument("--x11-window", help="X window id to grab (top 1920x1080 of it)")
    g.add_argument("--x11-title", help="grab the 1920-wide window whose title contains this")
    ap.add_argument("--display", default=os.environ.get("DISPLAY", ":1"))
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--kbps", type=int, default=6000)
    a = ap.parse_args()

    tune_h264(a.kbps)

    url = open(os.path.expanduser(a.url_file)).read().strip()
    out = ["-f", "rawvideo", "-pix_fmt", "yuv420p", "-"]
    if a.mjpeg:
        cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-f", "mpjpeg", "-i", a.mjpeg,
               "-vf", f"scale={W}:{H}", *out]
        src = FfmpegSource(cmd)
    else:
        cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-f", "x11grab", "-framerate", str(a.fps),
               "-window_id", a.x11_window or "{wid}", "-i", a.display, "-vf", f"crop={W}:{H}:0:0", *out]
        src = FfmpegSource(cmd, dict(os.environ, DISPLAY=a.display, LANG="C.UTF-8"), a.x11_title)
    track = SourceTrack(src, a.fps)
    while True:
        try:
            await publish_once(url, track)
        except Exception as e:
            print("publish error:", e, flush=True)
        await asyncio.sleep(3)


if __name__ == "__main__":
    asyncio.run(main())
