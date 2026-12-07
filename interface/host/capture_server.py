#!/usr/bin/env python3
"""Live view of the USB capture card in a browser, with frame and video grabs from the same stream.

  capture_server.py [--port 8090] [--device /dev/videoN] [--size 1920x1080] [--fps 30]

then open http://127.0.0.1:8090/ . One ffmpeg process owns the capture card and passes its MJPEG frames through
unchanged; every viewer and every grab is served from them, so the card is opened once (no 3 s re-handshake per
grab) and nothing else has to open the device. grab.py uses this server when it is running.

  /                      the live page
  /stream                multipart MJPEG (what the page shows)
  /frame.jpg             the newest frame as the card sent it
  /frame.png             the next frame after the request, as PNG (?fresh=0: the newest one, no wait)
  /record?seconds=5&out=/path/clip.mp4   record from now, H.264; answers when the file is written
  /status                JSON: device, frames, fps, viewers

Listens on 127.0.0.1 only. If the card goes away, ffmpeg is restarted every 2 s until it comes back.
"""
import argparse
import io
import json
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

sys.path.insert(0, str(Path(__file__).resolve().parent))
import grab  # noqa: E402

PAGE = b"""<!DOCTYPE html>
<html><head><meta charset="utf-8"><title>GeForce2 capture</title>
<style>
html,body{margin:0;height:100%;background:#111;color:#bbb;font:13px system-ui,sans-serif}
#v{position:absolute;inset:0 0 24px 0;width:100%;height:calc(100% - 24px);object-fit:contain}
#s{position:absolute;left:0;right:0;bottom:0;height:24px;line-height:24px;padding:0 10px;background:#1b1b1b}
a{color:#8ab4f8}
</style></head><body>
<img id="v" src="/stream" alt="capture">
<div id="s">connecting...</div>
<script>
const s = document.getElementById('s'), v = document.getElementById('v');
v.onerror = () => setTimeout(() => { v.src = '/stream?' + Date.now(); }, 1000);
async function tick() {
  try {
    const r = await (await fetch('/status')).json();
    s.innerHTML = `${r.device} &middot; ${r.size} &middot; ${r.fps.toFixed(1)} fps &middot; frame ${r.frames}` +
      (r.recording ? ' &middot; <b style="color:#f66">recording</b>' : '') +
      ` &middot; <a href="/frame.png" target="_blank">snapshot</a>`;
  } catch (e) { s.textContent = 'server not answering'; }
}
setInterval(tick, 1000); tick();
</script></body></html>"""


class Capture:
    def __init__(self, device, size, fps):
        self.device, self.size, self.fps = device, size, fps
        self.cv = threading.Condition()
        self.frame, self.n = None, 0
        self.times = []
        self.recorders = []                 # lists that collect frames while a recording runs
        threading.Thread(target=self.run, daemon=True).start()

    def run(self):
        while True:
            dev = self.device or grab.find_device()
            if not dev:
                time.sleep(2)
                continue
            p = subprocess.Popen(["ffmpeg", "-hide_banner", "-loglevel", "error", "-f", "v4l2", "-input_format",
                                  "mjpeg", "-video_size", self.size, "-framerate", str(self.fps), "-i", dev,
                                  "-c", "copy", "-f", "mjpeg", "pipe:1"], stdout=subprocess.PIPE)
            self.cur_dev = dev
            buf = b""
            while True:
                chunk = p.stdout.read(1 << 16)
                if not chunk:
                    break
                buf += chunk
                # frames are whole JPEGs back to back: split at end-of-image followed by start-of-image
                while True:
                    i = buf.find(b"\xff\xd9\xff\xd8")
                    if i < 0:
                        break
                    self.publish(buf[:i + 2])
                    buf = buf[i + 2:]
            p.wait()
            time.sleep(2)

    def publish(self, jpg):
        now = time.time()
        with self.cv:
            self.frame, self.n = jpg, self.n + 1
            self.times = [t for t in self.times if now - t < 2] + [now]
            for r in self.recorders:
                r.append(jpg)
            self.cv.notify_all()

    def next_frame(self, after, timeout=5):
        with self.cv:
            self.cv.wait_for(lambda: self.n > after, timeout)
            return self.n, self.frame


class Handler(BaseHTTPRequestHandler):
    cap = None
    viewers = 0

    def log_message(self, *a):
        pass

    def send(self, code, ctype, body):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        u = urlparse(self.path)
        q = {k: v[0] for k, v in parse_qs(u.query).items()}
        c = self.cap
        if u.path == "/":
            return self.send(200, "text/html; charset=utf-8", PAGE)
        if u.path == "/status":
            fps = (len(c.times) - 1) / (c.times[-1] - c.times[0]) if len(c.times) > 1 else 0.0
            return self.send(200, "application/json", json.dumps(dict(
                device=getattr(c, "cur_dev", None), size=c.size, frames=c.n, fps=fps,
                viewers=Handler.viewers, recording=bool(c.recorders))).encode())
        if u.path == "/stream":
            self.send_response(200)
            self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            Handler.viewers += 1
            try:
                n = 0
                while True:
                    n, jpg = c.next_frame(n)
                    if jpg is None:
                        continue
                    self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: " +
                                     str(len(jpg)).encode() + b"\r\n\r\n" + jpg + b"\r\n")
            except (BrokenPipeError, ConnectionResetError):
                pass
            finally:
                Handler.viewers -= 1
            return
        if u.path in ("/frame.jpg", "/frame.png"):
            fresh = q.get("fresh", "1" if u.path == "/frame.png" else "0") != "0"
            n, jpg = c.next_frame(c.n if fresh else c.n - 1)
            if jpg is None:
                return self.send(503, "text/plain", b"no frame from the capture card yet\n")
            if u.path == "/frame.jpg":
                return self.send(200, "image/jpeg", jpg)
            from PIL import Image
            out = io.BytesIO()
            Image.open(io.BytesIO(jpg)).save(out, "PNG")
            return self.send(200, "image/png", out.getvalue())
        if u.path == "/record":
            secs, out = float(q.get("seconds", "5")), q.get("out")
            if not out:
                return self.send(400, "text/plain", b"out=/path/clip.mp4 needed\n")
            frames = []
            with c.cv:
                c.recorders.append(frames)
            time.sleep(secs)
            with c.cv:
                c.recorders.remove(frames)
            fps = len(frames) / secs if secs else c.fps
            r = subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-f", "mjpeg", "-framerate",
                                f"{fps:.3f}", "-i", "pipe:0", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-y", out],
                               input=b"".join(frames), capture_output=True)
            if r.returncode:
                return self.send(500, "text/plain", r.stderr)
            return self.send(200, "text/plain", f"{len(frames)} frames, {secs:g} s -> {out}\n".encode())
        self.send(404, "text/plain", b"not found\n")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", type=int, default=8090)
    ap.add_argument("--device")
    ap.add_argument("--size", default="1920x1080")
    ap.add_argument("--fps", type=int, default=30)
    a = ap.parse_args()
    Handler.cap = Capture(a.device, a.size, a.fps)
    srv = ThreadingHTTPServer(("127.0.0.1", a.port), Handler)
    srv.daemon_threads = True
    print(f"live view: http://127.0.0.1:{a.port}/", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
