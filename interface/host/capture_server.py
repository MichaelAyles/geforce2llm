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
  /status                JSON: device, frames, fps, viewers, keys
  /key?d=CODE / ?u=CODE  a Doom key pressed / released (the page sends these): to the Teensy's Doom firmware

Keys: with "keys to Doom" ticked, keys pressed on the page go to the Teensy as real press/release events, in
Doom's key codes (teensy/src/doom, protocol as host/doom_keys.py). The Teensy's serial port is opened on the first
key and let go after 20 s without one, so teensy.py and friends can use it in between.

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

KEY_IDLE_S = 20


class Keys:
    """The Teensy's serial port, for key events; open only while keys are being sent."""

    def __init__(self):
        self.lock = threading.Lock()
        self.s = None
        self.last = 0.0
        self.stat = ""
        self.port = None
        threading.Thread(target=self.idle, daemon=True).start()

    def open(self):
        import serial
        from serial.tools import list_ports
        ports = [p.device for p in list_ports.comports() if p.vid == 0x16C0 and p.pid in (0x0483, 0x0489)]
        if not ports:
            raise IOError("Teensy not found")
        self.s = serial.Serial(ports[0], timeout=0.2)
        self.port = ports[0]
        threading.Thread(target=self.reader, args=(self.s,), daemon=True).start()

    def reader(self, s):
        try:
            while s.is_open:
                line = s.readline().decode(errors="replace").strip()
                if line.startswith("@STAT"):
                    self.stat = line[6:]
        except Exception:
            pass

    def send(self, down, code):
        with self.lock:
            try:
                if self.s is None:
                    self.open()
                self.s.write(bytes([0xA5, ord("D" if down else "U"), code & 0xFF]))
                self.last = time.time()
                return True
            except Exception as e:
                self.close()
                self.stat = f"keys: {e}"
                return False

    def close(self):
        if self.s is not None:
            try:
                self.s.close()
            except Exception:
                pass
        self.s = None

    def idle(self):
        while True:
            time.sleep(1)
            with self.lock:
                if self.s is not None and time.time() - self.last > KEY_IDLE_S:
                    self.close()

PAGE = b"""<!DOCTYPE html>
<html><head><meta charset="utf-8"><title>GeForce2 capture</title>
<style>
html,body{margin:0;height:100%;background:#111;color:#bbb;font:13px system-ui,sans-serif}
#v{position:absolute;inset:0 0 24px 0;width:100%;height:calc(100% - 24px);object-fit:contain}
#s{position:absolute;left:0;right:0;bottom:0;height:24px;line-height:24px;padding:0 10px;background:#1b1b1b}
a{color:#8ab4f8}
#k{position:absolute;right:10px;bottom:0;height:24px;line-height:24px;user-select:none}
body.keys #v{outline:2px solid #4a8;outline-offset:-2px}
</style></head><body>
<img id="v" src="/stream" alt="capture">
<div id="s">connecting...</div>
<label id="k"><input type="checkbox" id="kc"> keys to Doom</label>
<script>
const s = document.getElementById('s'), v = document.getElementById('v');
v.onerror = () => setTimeout(() => { v.src = '/stream?' + Date.now(); }, 1000);
async function tick() {
  try {
    const r = await (await fetch('/status')).json();
    s.innerHTML = `${r.device} &middot; ${r.size} &middot; ${r.fps.toFixed(1)} fps &middot; frame ${r.frames}` +
      (r.recording ? ' &middot; <b style="color:#f66">recording</b>' : '') +
      (r.keys ? ` &middot; Teensy ${r.keys}` : '') +
      ` &middot; <a href="/frame.png" target="_blank">snapshot</a>`;
  } catch (e) { s.textContent = 'server not answering'; }
}
setInterval(tick, 1000); tick();

// Doom key codes (doomkeys.h), by KeyboardEvent.code
const DK = {ArrowRight:0xAE, ArrowLeft:0xAC, ArrowUp:0xAD, ArrowDown:0xAF, ControlLeft:0xA3, ControlRight:0xA3,
  Space:0xA2, AltLeft:0xB8, AltRight:0xB8, ShiftLeft:0xB6, ShiftRight:0xB6, Escape:27, Enter:13, NumpadEnter:13,
  Tab:9, Backspace:0x7F, Minus:0x2D, Equal:0x3D, Comma:44, Period:46, Pause:0xFF};
for (let i = 0; i < 26; i++) DK['Key' + String.fromCharCode(65 + i)] = 97 + i;
for (let i = 0; i < 10; i++) DK['Digit' + i] = 48 + i;
for (let i = 0; i < 10; i++) DK['F' + (i + 1)] = 0x80 + 0x3B + i;
DK.F11 = 0x80 + 0x57; DK.F12 = 0x80 + 0x58;
const kc = document.getElementById('kc'), held = new Set();
function on() { return kc.checked; }
function key(down, code) { fetch((down ? '/key?d=' : '/key?u=') + code, {method: 'POST', keepalive: true}); }
function releaseAll() { for (const c of held) key(false, c); held.clear(); }
kc.onchange = () => { document.body.classList.toggle('keys', on()); if (!on()) releaseAll(); kc.blur(); };
v.onclick = () => { kc.checked = true; kc.onchange(); };
document.addEventListener('keydown', e => {
  if (!on() || !(e.code in DK)) return;
  e.preventDefault();
  if (e.repeat) return;
  const c = DK[e.code]; held.add(c); key(true, c);
});
document.addEventListener('keyup', e => {
  if (!on() || !(e.code in DK)) return;
  e.preventDefault();
  const c = DK[e.code]; held.delete(c); key(false, c);
});
window.addEventListener('blur', releaseAll);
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
    keys = None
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

    def do_POST(self):
        u = urlparse(self.path)
        q = {k: v[0] for k, v in parse_qs(u.query).items()}
        if u.path == "/key" and ("d" in q or "u" in q):
            ok = Handler.keys.send("d" in q, int(q.get("d", q.get("u"))))
            return self.send(200 if ok else 503, "text/plain", b"ok\n" if ok else b"no Teensy\n")
        self.send(404, "text/plain", b"not found\n")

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
                viewers=Handler.viewers, recording=bool(c.recorders), keys=Handler.keys.stat)).encode())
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
    Handler.keys = Keys()
    srv = ThreadingHTTPServer(("127.0.0.1", a.port), Handler)
    srv.daemon_threads = True
    print(f"live view: http://127.0.0.1:{a.port}/", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
