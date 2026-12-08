#!/usr/bin/env python3
"""The public face of the GeForce2 LLM: a read-only live view, the chat transcript, and a question queue.

  public_server.py [--port 8095] [--private-port 8096] [--upstream http://127.0.0.1:8090]

capture_server.py must never be exposed: it takes Doom keys and an unauthenticated POST /chat/event. This server
is the only thing the Cloudflare tunnel points at. It reads frames from capture_server (never the capture card),
and it is the chat loop's --server, so the transcript passes through it on the way to capture_server's page.

Two listeners, both on 127.0.0.1:

  public port (8095), the tunnel's ingress; everything here is safe for strangers
    GET  /                 a standalone page (live frame, transcript, ask box)
    GET  /live.jpg         the newest capture frame, downscaled (--width) and re-encoded, refreshed at --fps.
                           Cache-Control max-age=1, so Cloudflare can serve a crowd from its edge; the page asks
                           for /live.jpg?t=<second> so everyone in the same second shares one fetch. 503 when stale.
    GET  /live.mjpg        the same frames as multipart MJPEG at --mjpeg-fps, at most --max-mjpeg viewers
    GET  /api/state        JSON: online flags, now answering, the queue, the recent transcript, rates
    GET  /api/events       server-sent events: a snapshot, then q / tok / end / info / queue / status events
    POST /api/ask          JSON {"q": question, "name": optional nickname} -> {ok, id, position, eta_s} or
                           {ok: false, error}. Length limits, a word filter, per-visitor rate limits, a queue cap
    GET  /healthz          "ok"

  private port (8096), never in the tunnel: the chat loop, OBS and you
    GET  /queue/next       the next visitor question as JSON {id, text, name}, or 204 when nobody is waiting
                           (chat_queue.py calls this between answers)
    POST /chat/event       the chat loop's events (same format as capture_server's); forwarded to --upstream
    POST /layout           forwarded to --upstream (the memory-map overlay)
    GET  /overlay          a transparent chat overlay for an OBS browser source
    GET  /obs              a 1920x1080 scene page: the capture (from --upstream /stream) with the chat beside it
    GET  /admin            JSON: queue with hashed visitor keys, bans, counters
    POST /admin/drop?id=N  remove a queued question        POST /admin/ban?key=K[&hours=24]  ban a visitor key
    POST /admin/close, /admin/open   stop / start taking questions     POST /admin/clear   empty the queue
    plus the public routes, so the overlay pages can use /api/* and /live.jpg on the same origin

A visitor is keyed by the CF-Connecting-IP header Cloudflare sets (the tunnel connects from 127.0.0.1), or the
socket address when there is no tunnel. Keys are held in memory only and logged as a salted hash.

Run the chat loop against the private port, with the queue turned on:
  mz_loop.py --server http://127.0.0.1:8096 --queue
"""
import argparse
import collections
import hashlib
import io
import json
import os
import queue
import re
import threading
import time
import unicodedata
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

SALT = os.urandom(8)
DEFAULT_ORIGINS = "https://www.mikeayles.com,https://mikeayles.com,http://localhost:4321,http://127.0.0.1:4321"

# A deliberately small filter: the model is a 32M-parameter toy and the queue is visible to everyone, so the aim
# is to keep the obvious stuff off the screen, not to moderate. Add your own with --blocklist (one regex a line).
BLOCK = [r"f+u+c+k", r"\bcunts?\b", r"\bn+[i1]+g+[gae3]+", r"\bf+[a@]+g+s?\b", r"\bf+[a@]+g+[o0]+t", r"\br+a+p+e",
         r"\bk+y+s+\b", r"kill\s+(your|ur)\s*self", r"\bh+i+t+l+e+r", r"\bn+a+z+i", r"\bretard", r"\bwh+o+r+e",
         r"\bsl+u+t", r"\bp+o+r+n", r"\bc+o+c+k", r"\bd+i+c+k+s?\b", r"\bp+u+s+s+y", r"\bs+h+[i1]+t",
         r"\bb+[i1]+t+c+h", r"\bt+w+a+t", r"\bw+a+n+k", r"\bs+e+x+y?\b", r"\bn+u+d+e"]
LINK = re.compile(r"(https?:|www\.|\b[\w-]+\.(com|net|org|io|xyz|ru|gg|ly|co|uk|me|app|dev|link|site|tk)\b|@\w+\.)",
                  re.I)


def now():
    return time.monotonic()


class Filter:
    def __init__(self, extra_file=None):
        pats = list(BLOCK)
        if extra_file:
            with open(extra_file) as f:
                pats += [ln.strip() for ln in f if ln.strip() and not ln.startswith("#")]
        self.block = re.compile("|".join(f"(?:{p})" for p in pats), re.I)

    @staticmethod
    def normalise(s):
        s = unicodedata.normalize("NFKC", str(s))
        s = "".join(ch for ch in s if unicodedata.category(ch)[0] != "C" and ch not in "<>|")
        return re.sub(r"\s+", " ", s).strip()

    def bad(self, s):
        squashed = re.sub(r"[^a-z0-9 ]", "", s.lower().replace("0", "o").replace("1", "i").replace("3", "e")
                          .replace("4", "a").replace("5", "s").replace("$", "s").replace("@", "a"))
        return bool(self.block.search(s) or self.block.search(squashed) or self.block.search(squashed.replace(" ", "")))

    def question(self, raw, min_len, max_len):
        """(clean text, None) or (None, reason)"""
        q = self.normalise(raw)
        if len(q) < min_len:
            return None, "a question, please"
        if len(q) > max_len:
            return None, f"keep it under {max_len} characters (the model has a 256-token memory)"
        if LINK.search(q):
            return None, "no links"
        if re.search(r"(.)\1{7,}", q):
            return None, "too repetitive"
        letters = sum(ch.isalpha() for ch in q)
        if letters < max(2, len(q) * 0.4):
            return None, "that doesn't look like a question"
        if self.bad(q):
            return None, "the filter didn't like that one"
        return q, None

    def name(self, raw):
        n = re.sub(r"[^A-Za-z0-9 _.-]", "", self.normalise(raw or ""))[:20].strip()
        if not n or self.bad(n) or LINK.search(n):
            return "anon"
        return n


class Visitor:
    __slots__ = ("last_ok", "asks", "strikes", "banned_until")

    def __init__(self):
        self.last_ok = -1e9
        self.asks = collections.deque()      # times of accepted questions in the last hour
        self.strikes = collections.deque()   # times of filtered questions in the last 10 minutes
        self.banned_until = 0.0


class Hub:
    """Queue, transcript and the event fan-out."""

    def __init__(self, a, filt):
        self.a, self.filt = a, filt
        self.lock = threading.Lock()
        self.cv = threading.Condition(self.lock)
        self.events = collections.deque(maxlen=2000)   # (seq, bytes) for SSE
        self.seq = 0
        self.queue = []                    # [{id, text, name, key, t}]
        self.next_id = 1
        self.answering = None              # the queue item handed to the loop, until its "q" event arrives
        self.transcript = collections.deque(maxlen=a.history)   # {who, q, a, info, done, stats}
        self.cur = None                    # the transcript entry being answered
        self.visitors = {}
        self.open = True
        self.last_event = -1e9             # the loop posted something
        self.last_poll = -1e9              # the loop asked /queue/next
        self.answer_s = 20.0               # running mean of an answer's length, for the ETA
        self.tok_s = None
        self.t_q = None
        self.counts = collections.Counter()

    # ---- events
    def _emit(self, ev):
        self.seq += 1
        self.events.append((self.seq, json.dumps(ev).encode()))
        self.cv.notify_all()

    def emit(self, ev):
        with self.lock:
            self._emit(ev)

    def since(self, i, timeout=15):
        with self.cv:
            self.cv.wait_for(lambda: self.seq > i, timeout)
            return [e for k, e in self.events if k > i], self.seq

    # ---- from the chat loop
    def on_event(self, ev):
        typ, text = ev.get("type"), str(ev.get("text", ""))
        with self.lock:
            self.last_event = now()
            if typ == "q":
                item = self.answering
                who = item["name"] if item and item["text"] == text else None
                self.answering = None
                self.cur = {"who": who, "q": text, "a": "", "done": False}
                self.transcript.append(self.cur)
                self.t_q = now()
                self._emit({"type": "q", "text": text, "who": who})
                self._emit(self._queue_ev())
            elif typ == "tok":
                if self.cur is not None:
                    self.cur["a"] += text
                self._emit({"type": "tok", "text": text})
            elif typ == "end":
                if self.cur is not None:
                    self.cur.update(done=True, stats=text)
                    self.cur = None
                if self.t_q is not None:
                    self.answer_s = 0.7 * self.answer_s + 0.3 * (now() - self.t_q + self.a.pause)
                    self.t_q = None
                m = re.search(r"([\d.]+) tok/s", text)
                if m:
                    self.tok_s = float(m.group(1))
                self._emit({"type": "end", "text": text})
            elif typ == "info":
                self.transcript.append({"info": text})
                self._emit({"type": "info", "text": text})

    def pop(self):
        with self.lock:
            self.last_poll = now()
            if not self.queue or not self.open:
                return None
            item = self.queue.pop(0)
            self.answering = item
            self._emit(self._queue_ev())
            return {"id": item["id"], "text": item["text"], "name": item["name"]}

    # ---- from visitors
    def ask(self, key, raw_q, raw_name):
        t = now()
        a = self.a
        with self.lock:
            v = self.visitors.setdefault(key, Visitor())
            while v.asks and t - v.asks[0] > 3600:
                v.asks.popleft()
            while v.strikes and t - v.strikes[0] > 600:
                v.strikes.popleft()
            if v.banned_until > t:
                self.counts["banned"] += 1
                return 403, {"ok": False, "error": "you can't ask questions right now"}
            if not self.open:
                return 503, {"ok": False, "error": "questions are closed for now"}
            if t - self.last_poll > a.loop_timeout:
                return 503, {"ok": False, "error": "the GeForce isn't taking questions right now (it may be off)"}
            if any(it["key"] == key for it in self.queue):
                return 429, {"ok": False, "error": "you already have a question waiting"}
            wait = a.cooldown - (t - v.last_ok)
            if wait > 0:
                return 429, {"ok": False, "error": f"one question every {a.cooldown:g} s: try again in {wait:.0f} s"}
            if len(v.asks) >= a.per_hour:
                return 429, {"ok": False, "error": f"that's {a.per_hour} questions this hour, give someone else a go"}
            if len(self.queue) >= a.max_queue:
                return 503, {"ok": False, "error": "the queue is full, try again in a minute"}
        q, why = self.filt.question(raw_q, a.min_len, a.max_len)
        name = self.filt.name(raw_name)
        with self.lock:
            if q is None:
                self.counts["rejected"] += 1
                if why == "the filter didn't like that one":
                    v.strikes.append(t)
                    if len(v.strikes) >= 3:
                        v.banned_until = t + 3600
                        print(f"[public] {self.h(key)} banned for an hour (3 filtered questions)", flush=True)
                return 400, {"ok": False, "error": why}
            v.last_ok = t
            v.asks.append(t)
            item = {"id": self.next_id, "text": q, "name": name, "key": key, "t": time.time()}
            self.next_id += 1
            self.queue.append(item)
            self.counts["accepted"] += 1
            pos = len(self.queue)
            eta = (pos - 1 + (1 if self.cur or self.answering else 0.5)) * self.answer_s
            self._emit(self._queue_ev())
        print(f"[public] q{item['id']} from {self.h(key)} ({name}): {q!r}", flush=True)
        return 200, {"ok": True, "id": item["id"], "position": pos, "eta_s": round(eta), "text": q, "name": name}

    @staticmethod
    def h(key):
        return hashlib.sha256(SALT + key.encode()).hexdigest()[:10]

    # ---- views
    def _queue_ev(self):
        return {"type": "queue", "queue": [{"id": it["id"], "who": it["name"], "q": it["text"]} for it in self.queue],
                "next": ({"who": self.answering["name"], "q": self.answering["text"]} if self.answering else None)}

    def model_ok(self):
        return now() - max(self.last_event, self.last_poll) < self.a.loop_timeout

    def state(self, video):
        with self.lock:
            return {
                "online": self.model_ok() or video.ok(), "model_ok": self.model_ok(), "video_ok": video.ok(),
                "open": self.open and now() - self.last_poll < self.a.loop_timeout,
                "answering": ({"who": self.cur["who"], "q": self.cur["q"], "a": self.cur["a"]} if self.cur else None),
                **{k: v for k, v in self._queue_ev().items() if k != "type"},
                "transcript": list(self.transcript),
                "answer_s": round(self.answer_s, 1), "tok_s": self.tok_s,
                "limits": {"max_len": self.a.max_len, "cooldown_s": self.a.cooldown},
                "youtube": self.a.youtube or None,
            }

    def status_loop(self, video):
        while True:
            time.sleep(5)
            with self.lock:
                t = now()
                for k in [k for k, v in self.visitors.items()
                          if v.banned_until < t and t - v.last_ok > 3600 and not v.strikes]:
                    del self.visitors[k]
                self._emit({"type": "status", "model_ok": self.model_ok(), "video_ok": video.ok(),
                            "open": self.open and now() - self.last_poll < self.a.loop_timeout,
                            "tok_s": self.tok_s, "answer_s": round(self.answer_s, 1)})


class Video:
    """Frames from capture_server, downscaled for the public. Never opens the capture card itself."""

    def __init__(self, a):
        self.a = a
        self.cv = threading.Condition()
        self.jpg, self.n, self.t = None, 0, -1e9
        self.offline_jpg = self._card("no picture: the rig is probably powered off")
        self.mjpeg_viewers = 0
        threading.Thread(target=self.run, daemon=True).start()

    def ok(self):
        return now() - self.t < self.a.stale

    def _card(self, text):
        try:
            from PIL import Image, ImageDraw
        except ImportError:
            return None
        w = self.a.width
        im = Image.new("RGB", (w, w * 9 // 16), (17, 17, 17))
        ImageDraw.Draw(im).text((20, 20), text, fill=(160, 160, 160))
        out = io.BytesIO()
        im.save(out, "JPEG", quality=70)
        return out.getvalue()

    def _shrink(self, jpg):
        try:
            from PIL import Image
        except ImportError:
            return jpg
        im = Image.open(io.BytesIO(jpg))
        if im.width > self.a.width:
            im = im.convert("RGB").resize((self.a.width, round(im.height * self.a.width / im.width)),
                                          Image.BILINEAR)
            out = io.BytesIO()
            im.save(out, "JPEG", quality=self.a.quality)
            return out.getvalue()
        return jpg

    def run(self):
        up = self.a.upstream.rstrip("/")
        frames_seen, advanced = None, -1e9
        last_status = -1e9
        while True:
            t0 = now()
            try:
                # capture_server keeps its last frame when the card goes away, so a frame counter that stops
                # moving means stale video even though /frame.jpg still answers
                if t0 - last_status > 2:
                    st = json.loads(urllib.request.urlopen(up + "/status", timeout=3).read())
                    last_status = t0
                    if st.get("frames") != frames_seen:
                        frames_seen, advanced = st.get("frames"), t0
                if t0 - advanced < self.a.stale:
                    jpg = urllib.request.urlopen(up + "/frame.jpg?fresh=0", timeout=3).read()
                    small = self._shrink(jpg)
                    with self.cv:
                        self.jpg, self.n, self.t = small, self.n + 1, now()
                        self.cv.notify_all()
            except (OSError, ValueError) as e:
                if not isinstance(e, urllib.error.HTTPError) or e.code != 503:
                    time.sleep(2)
            time.sleep(max(0.05, 1 / self.a.fps - (now() - t0)))

    def latest(self):
        with self.cv:
            return (self.jpg if self.ok() else None), self.n

    def wait(self, after, timeout=5):
        with self.cv:
            self.cv.wait_for(lambda: self.n > after, timeout)
            return (self.jpg if self.ok() else None), self.n


class Forwarder:
    """Chat events and layouts on to capture_server, in order, without holding up the loop."""

    def __init__(self, upstream):
        self.up = upstream.rstrip("/") if upstream else None
        self.q = queue.Queue(maxsize=5000)
        threading.Thread(target=self.run, daemon=True).start()

    def put(self, path, body):
        if self.up:
            try:
                self.q.put_nowait((path, body))
            except queue.Full:
                pass

    def run(self):
        while True:
            path, body = self.q.get()
            req = urllib.request.Request(self.up + path, data=body, method="POST",
                                         headers={"Content-Type": "application/json"})
            try:
                urllib.request.urlopen(req, timeout=3).read()
            except OSError:
                pass


PAGE_CSS = """
:root{--bg:#111;--fg:#ddd;--dim:#888;--acc:#f0782e;--q:#8ab4f8;--panel:#181818;--line:#2a2a2a}
*{box-sizing:border-box} body{margin:0;background:var(--bg);color:var(--fg);font:15px/1.45 ui-monospace,monospace}
.q{color:var(--q)} .q:before{content:"> "} .who{color:var(--acc);font-size:12px;margin-left:6px}
.a{white-space:pre-wrap} .a.live:after{content:"\\2588";color:#4a8;animation:b 1s steps(1) infinite}
.i{color:var(--dim);font-size:12px} @keyframes b{50%{opacity:0}}
"""

PAGE_JS = """
const $ = s => document.querySelector(s);
const API = location.origin;
let live = null, sseOk = false;
function esc(s) { const d = document.createElement('div'); d.textContent = s; return d.innerHTML; }
function add(cls, text, who) {
  const box = $('#log'), d = document.createElement('div'); d.className = cls; d.textContent = text;
  if (who) { const w = document.createElement('span'); w.className = 'who'; w.textContent = 'asked by ' + who; d.appendChild(w); }
  box.appendChild(d); while (box.children.length > 300) box.removeChild(box.firstChild);
  return d;
}
function ev(e) {
  const box = $('#log'), near = box.scrollHeight - box.scrollTop - box.clientHeight < 80;
  if (e.type === 'snapshot') { box.replaceChildren(); for (const t of e.state.transcript) {
      if (t.info) add('i', t.info); else { add('q', t.q, t.who); const a = add('a' + (t.done ? '' : ' live'), t.a);
        if (!t.done) live = a; else if (t.stats) add('i', t.stats); } }
    status(e.state); queue(e.state); }
  else if (e.type === 'q') { if (live) live.classList.remove('live'); add('q', e.text, e.who); live = add('a live', ''); }
  else if (e.type === 'tok') { if (!live) live = add('a live', ''); live.textContent += e.text; }
  else if (e.type === 'end') { if (live) live.classList.remove('live'); live = null; if (e.text) add('i', e.text); }
  else if (e.type === 'info') add('i', e.text);
  else if (e.type === 'queue') queue(e);
  else if (e.type === 'status') status(e);
  if (near) box.scrollTop = box.scrollHeight;
}
function queue(e) {
  const el = $('#queue'); if (!el) return;
  const items = (e.next ? [Object.assign({next: true}, e.next)] : []).concat(e.queue || []);
  el.innerHTML = items.length ? items.map((it, i) => `<div>${it.next ? 'next' : i + (e.next ? 0 : 1)}. <b>${esc(it.who)}</b>: ${esc(it.q)}</div>`).join('')
                              : '<div class="i">nobody waiting: the card is answering its own questions</div>';
}
function status(s) {
  const el = $('#status'); if (!el) return;
  el.textContent = s.model_ok ? (s.tok_s ? `live: ${s.tok_s} tok/s on the GeForce2 MX` : 'live')
                              : (s.video_ok ? 'the card is not answering right now' : 'offline: the rig is probably powered off');
  el.className = s.model_ok ? 'ok' : 'off';
}
function connect() {
  const es = new EventSource(API + '/api/events');
  es.onmessage = m => { sseOk = true; ev(JSON.parse(m.data)); };
  es.onerror = () => { es.close(); sseOk = false; status({model_ok: false, video_ok: false}); setTimeout(connect, 5000); };
}
connect();
"""

PUBLIC_PAGE = """<!DOCTYPE html><html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>An LLM on a GeForce2 MX, live</title><style>""" + PAGE_CSS + """
main{max-width:980px;margin:0 auto;padding:14px} h1{font-size:18px;margin:0 0 4px}
#frame{width:100%;aspect-ratio:16/9;background:#000;display:block;border:1px solid var(--line);object-fit:contain}
#status{font-size:13px} #status.ok{color:#4a8} #status.off{color:#e66}
#log{height:340px;overflow-y:auto;background:var(--panel);border:1px solid var(--line);padding:8px 12px;margin-top:10px}
#queue{font-size:13px;margin:8px 0;color:#bbb} form{display:flex;gap:6px;flex-wrap:wrap}
input{background:#1d1d1d;color:var(--fg);border:1px solid #333;padding:8px;font:inherit}
#q{flex:1;min-width:220px} #name{width:120px} button{background:var(--acc);border:0;color:#111;padding:8px 14px;font:inherit;cursor:pointer}
#msg{font-size:13px;color:var(--dim);min-height:1.4em} a{color:var(--q)}
</style></head><body><main>
<h1>A 32M-parameter chat model on a GeForce2 MX (2000)</h1>
<div id="status">connecting...</div>
<img id="frame" alt="the GeForce's VRAM, live: the model's working set">
<div id="log"></div>
<div id="queue"></div>
<form id="f"><input id="q" maxlength="200" placeholder="ask it something short" autocomplete="off">
<input id="name" maxlength="20" placeholder="name (optional)"><button>ask</button></form>
<div id="msg"></div>
<p class="i">Every multiply, sum, exp and argmax of the answer happens in the card's fixed-function 3D engine.
The picture is the card's memory, scanned out raw. It's a tiny model: expect confident nonsense.</p>
</main><script>""" + PAGE_JS + """
const img = $('#frame');
function frame() { const t = Math.floor(Date.now() / 1000); const n = new Image();
  n.onload = () => { img.src = n.src; setTimeout(frame, 1000); }; n.onerror = () => setTimeout(frame, 5000);
  n.src = API + '/live.jpg?t=' + t; }
frame();
$('#name').value = localStorage.getItem('gf2name') || '';
$('#f').onsubmit = async e => {
  e.preventDefault(); const q = $('#q').value.trim(); if (!q) return;
  localStorage.setItem('gf2name', $('#name').value);
  try {
    const r = await (await fetch(API + '/api/ask', {method: 'POST', headers: {'Content-Type': 'application/json'},
                                                     body: JSON.stringify({q, name: $('#name').value})})).json();
    $('#msg').textContent = r.ok ? `queued at position ${r.position}, about ${Math.max(5, r.eta_s)} s` : r.error;
    if (r.ok) $('#q').value = '';
  } catch (err) { $('#msg').textContent = 'could not reach the server'; }
};
</script></body></html>"""

OVERLAY_PAGE = """<!DOCTYPE html><html><head><meta charset="utf-8"><title>overlay</title><style>""" + PAGE_CSS + """
body{background:transparent;font-size:22px;overflow:hidden}
#wrap{position:absolute;right:24px;bottom:24px;width:720px;background:rgba(10,10,10,.82);border:1px solid #333;
      border-radius:8px;padding:14px 18px}
#log{max-height:420px;overflow:hidden} #queue{font-size:17px;color:#bbb;margin-top:10px;border-top:1px solid #333;padding-top:8px}
#status{font-size:15px;color:var(--dim)} .who{font-size:16px} .i{font-size:15px}
#cta{font-size:17px;color:var(--acc);margin-bottom:6px}
</style></head><body><div id="wrap"><div id="cta">CTA</div><div id="status"></div><div id="log"></div><div id="queue"></div></div>
<script>""" + PAGE_JS + """
const box = $('#log'); new MutationObserver(() => { box.scrollTop = box.scrollHeight; }).observe(box, {childList: true, subtree: true, characterData: true});
</script></body></html>"""

OBS_PAGE = """<!DOCTYPE html><html><head><meta charset="utf-8"><title>obs scene</title><style>""" + PAGE_CSS + """
body{width:1920px;height:1080px;overflow:hidden;background:#000}
#v{position:absolute;left:0;top:0;width:1440px;height:1080px;object-fit:fill}
#side{position:absolute;left:1440px;top:0;width:480px;height:1080px;background:#0d0d0d;border-left:1px solid #222;
      padding:18px;font-size:19px;display:flex;flex-direction:column}
#log{flex:1;overflow:hidden} #queue{font-size:16px;color:#bbb;border-top:1px solid #333;padding-top:8px;max-height:260px;overflow:hidden}
h2{font-size:20px;margin:0 0 4px;color:#fff} #cta{font-size:16px;color:var(--acc);margin-bottom:8px} #status{font-size:15px;color:var(--dim)}
</style></head><body><img id="v" src="UPSTREAM/stream"><div id="side"><h2>An LLM on a GeForce2 MX</h2><div id="cta">CTA</div>
<div id="status"></div><div id="log"></div><div id="queue"></div></div>
<script>""" + PAGE_JS + """
const box = $('#log'); new MutationObserver(() => { box.scrollTop = box.scrollHeight; }).observe(box, {childList: true, subtree: true, characterData: true});
$('#v').onerror = () => setTimeout(() => { $('#v').src = 'UPSTREAM/stream?' + Date.now(); }, 2000);
</script></body></html>"""


class Handler(BaseHTTPRequestHandler):
    hub = video = fwd = args = None
    private = False
    sse_clients = 0
    count_lock = threading.Lock()
    protocol_version = "HTTP/1.1"

    def log_message(self, *a):
        pass

    # ---- helpers
    def origin_ok(self):
        o = self.headers.get("Origin")
        return o if o and o in self.args.origins else None

    def cors(self, allow_any=False):
        o = self.origin_ok()
        if allow_any:
            self.send_header("Access-Control-Allow-Origin", "*")
        elif o:
            self.send_header("Access-Control-Allow-Origin", o)
            self.send_header("Vary", "Origin")

    def send(self, code, ctype, body, cache="no-store", allow_any=False, extra=()):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", cache)
        self.send_header("X-Content-Type-Options", "nosniff")
        for k, v in extra:
            self.send_header(k, v)
        self.cors(allow_any)
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def json(self, code, obj, **kw):
        self.send(code, "application/json", json.dumps(obj).encode(), **kw)

    def key(self):
        ip = self.client_address[0]
        cf = self.headers.get("CF-Connecting-IP")
        if cf and ip in ("127.0.0.1", "::1"):
            return cf.strip()
        return ip

    def body(self, limit=2048):
        n = int(self.headers.get("Content-Length") or 0)
        if n > limit:
            self.close_connection = True      # the unread body would be parsed as the next request
            raise ValueError("too big")
        return self.rfile.read(n)

    def slot(self, name, cap, delta):
        with Handler.count_lock:
            cur = getattr(Handler, name)
            if delta > 0 and cur >= cap:
                return False
            setattr(Handler, name, cur + delta)
            return True

    # ---- verbs
    def do_OPTIONS(self):
        self.send_response(204)
        o = self.origin_ok()
        if o:
            self.send_header("Access-Control-Allow-Origin", o)
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
            self.send_header("Access-Control-Allow-Headers", "Content-Type")
            self.send_header("Access-Control-Max-Age", "86400")
            self.send_header("Vary", "Origin")
        self.send_header("Content-Length", "0")
        self.end_headers()

    def do_HEAD(self):
        self.do_GET()

    def do_GET(self):
        u = urlparse(self.path)
        q = {k: v[0] for k, v in parse_qs(u.query).items()}
        hub, video = self.hub, self.video
        if u.path == "/healthz":
            return self.send(200, "text/plain", b"ok\n")
        if u.path == "/":
            return self.send(200, "text/html; charset=utf-8", PUBLIC_PAGE.encode(), cache="no-cache")
        if u.path == "/live.jpg":
            jpg, _ = video.latest()
            if jpg is None:
                return self.send(503, "image/jpeg", video.offline_jpg or b"", cache="no-store", allow_any=True)
            return self.send(200, "image/jpeg", jpg, cache="public, max-age=1", allow_any=True)
        if u.path == "/live.mjpg":
            return self.mjpeg()
        if u.path == "/api/state":
            return self.json(200, hub.state(video))
        if u.path == "/api/events":
            return self.sse()
        if self.private:
            if u.path == "/queue/next":
                item = hub.pop()
                if item is None:
                    self.send_response(204)
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return
                return self.json(200, item)
            cta = self.args.cta.replace("&", "&amp;").replace("<", "&lt;")
            if u.path == "/overlay":
                return self.send(200, "text/html; charset=utf-8", OVERLAY_PAGE.replace("CTA", cta).encode())
            if u.path == "/obs":
                page = OBS_PAGE.replace("UPSTREAM", self.args.upstream.rstrip("/")).replace("CTA", cta)
                return self.send(200, "text/html; charset=utf-8", page.encode())
            if u.path == "/admin":
                with hub.lock:
                    st = {"open": hub.open, "queue": [dict(it, key=hub.h(it["key"])) for it in hub.queue],
                          "counts": dict(hub.counts), "sse_clients": Handler.sse_clients,
                          "mjpeg_viewers": video.mjpeg_viewers,
                          "banned": [hub.h(k) for k, v in hub.visitors.items() if v.banned_until > now()],
                          "model_ok": hub.model_ok(), "video_ok": video.ok()}
                return self.json(200, st)
        self.send(404, "text/plain", b"not found\n")

    def do_POST(self):
        u = urlparse(self.path)
        q = {k: v[0] for k, v in parse_qs(u.query).items()}
        hub = self.hub
        if u.path == "/api/ask":
            if self.args.strict_origin and not self.origin_ok():
                return self.json(403, {"ok": False, "error": "ask from the blog page"})
            try:
                d = json.loads(self.body() or b"{}")
                assert isinstance(d, dict)
            except (ValueError, AssertionError):
                return self.json(400, {"ok": False, "error": "JSON body {q, name}"})
            code, out = hub.ask(self.key(), d.get("q", ""), d.get("name", ""))
            return self.json(code, out)
        if self.private:
            if u.path == "/chat/event":
                raw = self.body(1 << 16)
                try:
                    ev = json.loads(raw)
                    assert isinstance(ev, dict)
                except (ValueError, AssertionError):
                    return self.send(400, "text/plain", b"JSON body: {type: q|tok|end|info, text}\n")
                hub.on_event(ev)
                self.fwd.put("/chat/event", raw)
                return self.send(200, "text/plain", b"ok\n")
            if u.path == "/layout":
                self.fwd.put("/layout", self.body(1 << 22))
                return self.send(200, "text/plain", b"forwarded\n")
            if u.path.startswith("/admin/"):
                what = u.path[7:]
                with hub.lock:
                    if what == "drop":
                        hub.queue = [it for it in hub.queue if str(it["id"]) != q.get("id")]
                    elif what == "clear":
                        hub.queue = []
                    elif what in ("close", "open"):
                        hub.open = what == "open"
                    elif what == "ban":
                        hrs = float(q.get("hours", 24))
                        for k, v in hub.visitors.items():
                            if hub.h(k) == q.get("key"):
                                v.banned_until = now() + hrs * 3600
                                hub.queue = [it for it in hub.queue if it["key"] != k]
                    else:
                        return self.send(404, "text/plain", b"drop|clear|close|open|ban\n")
                    hub._emit(hub._queue_ev())
                return self.send(200, "text/plain", b"ok\n")
        self.send(404, "text/plain", b"not found\n")

    # ---- streams
    def sse(self):
        if not self.slot("sse_clients", self.args.max_sse, 1):
            return self.send(503, "text/plain", b"busy, try again shortly\n", extra=[("Retry-After", "10")])
        try:
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("X-Accel-Buffering", "no")
            self.cors()
            self.end_headers()
            with self.hub.lock:
                i = self.hub.seq
            snap = json.dumps({"type": "snapshot", "state": self.hub.state(self.video)}).encode()
            self.wfile.write(b"retry: 5000\ndata: " + snap + b"\n\n")
            self.wfile.flush()
            while True:
                evs, i = self.hub.since(i)
                self.wfile.write(b"".join(b"data: " + e + b"\n\n" for e in evs) or b": keepalive\n\n")
                self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError, TimeoutError):
            pass
        finally:
            self.slot("sse_clients", 0, -1)
            self.close_connection = True

    def mjpeg(self):
        v = self.video
        with v.cv:
            if v.mjpeg_viewers >= self.args.max_mjpeg:
                full = True
            else:
                full = False
                v.mjpeg_viewers += 1
        if full:
            return self.send(503, "text/plain", b"too many viewers: use /live.jpg\n", extra=[("Retry-After", "30")])
        try:
            self.send_response(200)
            self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
            self.send_header("Cache-Control", "no-store")
            self.cors(allow_any=True)
            self.end_headers()
            n, gap = 0, 1 / self.args.mjpeg_fps
            while True:
                t0 = now()
                jpg, n = v.wait(n)
                jpg = jpg or v.offline_jpg
                if jpg:
                    self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: " +
                                     str(len(jpg)).encode() + b"\r\n\r\n" + jpg + b"\r\n")
                    self.wfile.flush()
                time.sleep(max(0, gap - (now() - t0)))
        except (BrokenPipeError, ConnectionResetError, TimeoutError):
            pass
        finally:
            with v.cv:
                v.mjpeg_viewers -= 1
            self.close_connection = True


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", type=int, default=8095, help="public listener (the tunnel's ingress)")
    ap.add_argument("--private-port", type=int, default=8096, help="loop / OBS / admin listener, never tunnelled")
    ap.add_argument("--upstream", default=os.environ.get("GF2_CAPTURE", "http://127.0.0.1:8090"), help="capture_server.py (env GF2_CAPTURE)")
    ap.add_argument("--width", type=int, default=960, help="public frame width (the capture is 1920x1080)")
    ap.add_argument("--quality", type=int, default=72)
    ap.add_argument("--fps", type=float, default=2, help="how often a new public frame is taken from upstream")
    ap.add_argument("--mjpeg-fps", type=float, default=2)
    ap.add_argument("--max-mjpeg", type=int, default=20)
    ap.add_argument("--max-sse", type=int, default=400)
    ap.add_argument("--stale", type=float, default=10, help="seconds without a new frame before the video is offline")
    ap.add_argument("--loop-timeout", type=float, default=90,
                    help="seconds without the chat loop before questions are refused and the model shows offline")
    ap.add_argument("--min-len", type=int, default=3)
    ap.add_argument("--max-len", type=int, default=160)
    ap.add_argument("--cooldown", type=float, default=45, help="seconds between one visitor's questions")
    ap.add_argument("--per-hour", type=int, default=10, help="questions per visitor per hour")
    ap.add_argument("--max-queue", type=int, default=15)
    ap.add_argument("--pause", type=float, default=3, help="the loop's pause after an answer (for the ETA)")
    ap.add_argument("--history", type=int, default=40, help="transcript entries kept for late joiners")
    ap.add_argument("--blocklist", help="more filter patterns, one regex a line")
    ap.add_argument("--origins", default=DEFAULT_ORIGINS, help="pages allowed to POST /api/ask and read /api/*")
    ap.add_argument("--no-strict-origin", dest="strict_origin", action="store_false",
                    help="accept /api/ask without an allowed Origin header (testing with curl)")
    ap.add_argument("--youtube", default="", help="YouTube live video id, passed to pages in /api/state")
    ap.add_argument("--cta", default="Ask it a question: mikeayles.com", help="the call to action on the OBS pages")
    a = ap.parse_args()
    a.origins = {o.strip() for o in a.origins.split(",") if o.strip()} | {f"http://127.0.0.1:{a.port}",
                                                                             f"http://localhost:{a.port}"}
    hub = Hub(a, Filter(a.blocklist))
    video = Video(a)
    fwd = Forwarder(a.upstream)
    threading.Thread(target=hub.status_loop, args=(video,), daemon=True).start()

    def serve(port, private):
        h = type("PrivateHandler" if private else "PublicHandler", (Handler,),
                 dict(hub=hub, video=video, fwd=fwd, args=a, private=private))
        srv = ThreadingHTTPServer(("127.0.0.1", port), h)
        srv.daemon_threads = True
        return srv

    pub, priv = serve(a.port, False), serve(a.private_port, True)
    threading.Thread(target=priv.serve_forever, daemon=True).start()
    print(f"public:  http://127.0.0.1:{a.port}/   (tunnel this one only)", flush=True)
    print(f"private: http://127.0.0.1:{a.private_port}/overlay /obs /admin, loop: --server "
          f"http://127.0.0.1:{a.private_port} --queue", flush=True)
    pub.serve_forever()


if __name__ == "__main__":
    main()
