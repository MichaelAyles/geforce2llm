#!/usr/bin/env python3
"""A stand-in for the rig, to develop and test public_server.py (and the blog widget) with no hardware.

  fake_feed.py [--port 8097] [--server http://127.0.0.1:8096] [--tok-s 8] [--no-loop] [--no-video]

Two parts, either can be left out:
  - a fake capture_server on --port: /status (a moving frame counter), /frame.jpg (a generated 1920x1080 frame:
    diverging-palette noise like the scanout of the working set, with a clock), /stream, and POST /chat/event and
    /layout that are accepted and dropped
  - a fake chat loop: questions from chat_queue (visitors first, then its own list), canned answers posted to
    --server as q / tok / end events at about --tok-s tokens a second, the same events mz_loop.py posts

Then: public_server.py --upstream http://127.0.0.1:8097 (and --no-strict-origin to ask with curl).
"""
import argparse
import io
import json
import random
import sys
import threading
import time
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import chat_queue  # noqa: E402

OWN = ["What is the capital of France?", "Why is the sky blue?", "What is a GPU?", "What do bees make?"]
ANSWERS = ["The capital of France is Paris, France, with its capital and largest city.",
           "The sky is blue because the light from the sun is scattered by the air, and blue light scatters most.",
           "A GPU is a graphics processing unit, a chip that draws pictures very quickly.",
           "Bees make honey, which they store in their hives for the winter."]


class Frames:
    def __init__(self):
        self.n = 0
        self.jpg = None
        threading.Thread(target=self.run, daemon=True).start()

    def run(self):
        from PIL import Image, ImageDraw
        import numpy as np
        rng = np.random.default_rng(0)
        while True:
            a = rng.normal(0, 1, (270, 480))
            rgb = np.zeros((270, 480, 3), np.uint8)
            rgb[..., 0] = np.clip(a * 120, 0, 255)
            rgb[..., 2] = np.clip(-a * 120, 0, 255)
            im = Image.fromarray(rgb).resize((1920, 1080), Image.NEAREST)
            ImageDraw.Draw(im).text((30, 30), "fake_feed " + time.strftime("%H:%M:%S"), fill=(255, 255, 255))
            out = io.BytesIO()
            im.save(out, "JPEG", quality=80)
            self.jpg, self.n = out.getvalue(), self.n + 1
            time.sleep(0.2)


class H(BaseHTTPRequestHandler):
    frames = None

    def log_message(self, *a):
        pass

    def send(self, code, ctype, body):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        f = self.frames
        if self.path.startswith("/status"):
            return self.send(200, "application/json", json.dumps({"frames": f.n, "fps": 5.0}).encode())
        if self.path.startswith("/frame.jpg"):
            return self.send(200, "image/jpeg", f.jpg) if f.jpg else self.send(503, "text/plain", b"none\n")
        if self.path.startswith("/stream"):
            self.send_response(200)
            self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
            self.end_headers()
            try:
                while True:
                    j = f.jpg
                    self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: " +
                                     str(len(j)).encode() + b"\r\n\r\n" + j + b"\r\n")
                    time.sleep(0.2)
            except (BrokenPipeError, ConnectionResetError):
                return
        self.send(404, "text/plain", b"not found\n")

    def do_POST(self):
        self.rfile.read(int(self.headers.get("Content-Length") or 0))
        self.send(200, "text/plain", b"ok\n")


def post(server, ev):
    req = urllib.request.Request(server + "/chat/event", data=json.dumps(ev).encode(), method="POST",
                                 headers={"Content-Type": "application/json"})
    try:
        urllib.request.urlopen(req, timeout=5).read()
    except OSError as e:
        print(f"(post: {e})", file=sys.stderr)


def loop(server, tok_s, pause):
    post(server, {"type": "info", "text": "fake_feed: no card here, canned answers"})
    for q in chat_queue.questions(OWN, server):
        post(server, {"type": "q", "text": q})
        ans = ANSWERS[OWN.index(q)] if q in OWN else random.choice(ANSWERS)
        words = ans.split(" ")
        t0 = time.time()
        for i, w in enumerate(words):
            time.sleep(1 / tok_s)
            post(server, {"type": "tok", "text": (" " if i else "") + w})
        dt = time.time() - t0
        post(server, {"type": "end", "text": f"fake model on no card: {len(words)} tokens, {len(words) / dt:.2f} tok/s"})
        time.sleep(pause)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", type=int, default=8097)
    ap.add_argument("--server", default="http://127.0.0.1:8096")
    ap.add_argument("--tok-s", type=float, default=8)
    ap.add_argument("--pause", type=float, default=3)
    ap.add_argument("--no-loop", action="store_true")
    ap.add_argument("--no-video", action="store_true")
    a = ap.parse_args()
    if not a.no_video:
        H.frames = Frames()
        srv = ThreadingHTTPServer(("127.0.0.1", a.port), H)
        srv.daemon_threads = True
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        print(f"fake capture_server: http://127.0.0.1:{a.port}/", flush=True)
    if a.no_loop:
        threading.Event().wait()
    loop(a.server, a.tok_s, a.pause)


if __name__ == "__main__":
    main()
