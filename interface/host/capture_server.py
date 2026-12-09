#!/usr/bin/env python3
"""Live view of the USB capture card in a browser, with frame and video grabs from the same stream.

  capture_server.py [--port 8090] [--device /dev/videoN] [--size 1920x1080] [--fps 30]

then open http://127.0.0.1:8090/ . One ffmpeg process owns the capture card and passes its MJPEG frames through
unchanged; every viewer and every grab is served from them, so the card is opened once (no 3 s re-handshake per
grab) and nothing else has to open the device. grab.py uses this server when it is running.

  /obs                   a 1920x1080 stream overlay page (OBS browser source): screen + memory map + chat
  /                      the live page
  /stream                multipart MJPEG (what the page shows)
  /frame.jpg             the newest frame as the card sent it
  /frame.png             the next frame after the request, as PNG (?fresh=0: the newest one, no wait)
  /record?seconds=5&out=/path/clip.mp4   record from now, H.264; answers when the file is written
  /status                JSON: device, frames, fps, viewers, keys
  /chat/stream           server-sent events: the chat feed the page shows under the video
  POST /chat/event       JSON {"type": "q"|"tok"|"end"|"info", "text": ...} from the model runner; {"type": "cur",
                         "pos", "id", "piece", "rects": [[x, y, w, h, kind]]}: the token cursor (mz_loop), drawn
                         in yellow over the video: what this position writes in the K/V caches, the chosen logit
  /key?d=CODE / ?u=CODE  a Doom key pressed / released (the page sends these): to the Teensy's Doom firmware
  POST /mode?m=doom|chat what the panel under the video shows: Doom's controls, or the chat feed. A chat question
                         (POST /chat/event type q) switches back to chat; ticking "keys to Doom" switches to doom
  POST /layout           JSON layout map of the scanout window from the model runner (compiler_mz.layout_map):
                         {model, screen: {w, h}, regions: [{name, addr, x, y, w, h, descr, group}]}; kept in
                         ~/.cache/geforce2llm/layout.json across restarts
  GET /layout            that map, plus "video": where the screen lands in the capture frame
  POST /map              JSON {"map": [ax, bx, ay, by]}: screen -> capture pixels, measured by calibrate_map.py (mz_loop
                         runs it after every mode set); kept in ~/.cache/geforce2llm/map.json across restarts

Memory map overlay ("memory map" on the page): the layout's regions drawn over the video as outlined boxes with
labels and a hover tooltip (name, VRAM address, description). Screen pixels map to capture pixels by
--map ax,bx,ay,by (capture_x = ax x + bx, capture_y = ay y + by), measured from a test pattern for VBE 145h
1600x1200 through the HDMI converter: no letterbox, rows fill the 1080 lines, columns stretch 1.2271x (the right
~36 screen columns are cropped). The overlay is an SVG whose viewBox is the capture frame with the same
contain-fit as the video, so it stays registered when the window resizes.

Keys: with "keys to Doom" ticked, keys pressed on the page go to the Teensy as real press/release events, in
Doom's key codes (teensy/src/doom, protocol as host/doom_keys.py). The Teensy's serial port is opened on the first
key and let go after 20 s without one, so teensy.py and friends can use it in between.

Listens on 127.0.0.1 only. If the card goes away, ffmpeg is restarted every 2 s until it comes back.
"""
import argparse
import os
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
LAYOUT_FILE = Path.home() / ".cache" / "geforce2llm" / "layout.json"
MAP_FILE = Path.home() / ".cache" / "geforce2llm" / "map.json"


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
#v,#ov{position:absolute;left:0;right:0;top:0;width:100%;height:calc(64% - 12px);object-fit:contain}
#ov{pointer-events:none;display:none;overflow:hidden} body.map #ov{display:block}
#cu{position:absolute;left:0;right:0;top:0;width:100%;height:calc(64% - 12px);pointer-events:none;overflow:hidden}
#cu .t{fill:#fff;opacity:.9} #cu .o{fill:none;stroke:#fff;stroke-opacity:.35;stroke-width:1}
#cu .ring{fill:none;stroke:#fff;stroke-width:2}
#cu text{font:20px ui-monospace,monospace;fill:#eee;paint-order:stroke;stroke:#000;stroke-width:3px}
#ov rect{fill:transparent;stroke-width:1.5;pointer-events:all;cursor:crosshair}
#ov rect:hover{fill:rgba(255,255,255,.18);stroke-width:3}
#ov text{font:13px ui-monospace,monospace;paint-order:stroke;stroke:#000;stroke-width:3px;pointer-events:none}
#tip{position:fixed;display:none;max-width:420px;padding:6px 8px;background:rgba(20,20,20,.95);color:#eee;
     border:1px solid #555;font:12px ui-monospace,monospace;pointer-events:none;z-index:5;white-space:pre-wrap}
#m{position:absolute;right:130px;bottom:0;height:24px;line-height:24px;user-select:none}
#c{position:absolute;left:0;right:0;top:64%;bottom:24px;overflow-y:auto;padding:8px 14px;background:#151515;
   border-top:1px solid #2a2a2a;font:15px ui-monospace,monospace;color:#ddd}
#c .q{color:#8ab4f8;margin-top:10px} #c .q:before{content:"> "}
#c .a{color:#e8e8e8;white-space:pre-wrap} #c .a.live:after{content:"\2588";color:#4a8;animation:b 1s steps(1) infinite}
#c .i{color:#777;font-size:12px} @keyframes b{50%{opacity:0}}
#d{position:absolute;left:0;right:0;top:64%;bottom:24px;overflow-y:auto;padding:10px 18px;background:#151515;
   border-top:1px solid #2a2a2a;font:15px ui-monospace,monospace;color:#ddd;display:none}
body.doom #d{display:block} body.doom #c{display:none}
#d h3{margin:0 0 8px;font:600 15px system-ui,sans-serif;color:#eee} #d h3 small{color:#888;font-weight:400}
#d .g{display:grid;grid-template-columns:repeat(auto-fill,minmax(250px,1fr));gap:4px 28px}
#d .r{display:flex;gap:10px;align-items:baseline}
#d kbd{display:inline-block;min-width:22px;padding:1px 6px;border:1px solid #555;border-bottom-width:3px;
       border-radius:4px;background:#222;color:#fff;font:13px ui-monospace,monospace;text-align:center}
#d .n{color:#aaa} #d .hint{margin-top:10px;color:#777;font-size:12px}
body.keys #d h3:after{content:" \2014 keys go to Doom";color:#4a8;font-weight:400}
#s{position:absolute;left:0;right:0;bottom:0;height:24px;line-height:24px;padding:0 10px;background:#1b1b1b}
a{color:#8ab4f8}
#k{position:absolute;right:10px;bottom:0;height:24px;line-height:24px;user-select:none}
body.keys #v{outline:2px solid #4a8;outline-offset:-2px}
</style></head><body>
<img id="v" src="/stream" alt="capture">
<svg id="ov" viewBox="0 0 1920 1080" preserveAspectRatio="xMidYMid meet"></svg>
<svg id="cu" viewBox="0 0 1920 1080" preserveAspectRatio="xMidYMid meet"></svg>
<div id="tip"></div>
<div id="c"><div class="i">chat: answers appear here as the card produces them, token by token</div></div>
<div id="d"><h3>Doom on the GeForce2 MX <small>the 3D engine draws every wall, floor and sprite</small></h3>
<div class="g">
<div class="r"><span><kbd>&uarr;</kbd> <kbd>&darr;</kbd></span><span class="n">move forward / back</span></div>
<div class="r"><span><kbd>&larr;</kbd> <kbd>&rarr;</kbd></span><span class="n">turn</span></div>
<div class="r"><span><kbd>Alt</kbd> + <kbd>&larr;</kbd><kbd>&rarr;</kbd></span><span class="n">strafe</span></div>
<div class="r"><span><kbd>,</kbd> <kbd>.</kbd></span><span class="n">strafe left / right</span></div>
<div class="r"><span><kbd>Ctrl</kbd></span><span class="n">fire</span></div>
<div class="r"><span><kbd>Space</kbd></span><span class="n">use / open doors</span></div>
<div class="r"><span><kbd>Shift</kbd></span><span class="n">run</span></div>
<div class="r"><span><kbd>1</kbd>&ndash;<kbd>7</kbd></span><span class="n">weapons</span></div>
<div class="r"><span><kbd>Tab</kbd></span><span class="n">automap</span></div>
<div class="r"><span><kbd>Esc</kbd></span><span class="n">menu</span></div>
<div class="r"><span><kbd>Enter</kbd></span><span class="n">select</span></div>
<div class="r"><span><kbd>Y</kbd> <kbd>N</kbd></span><span class="n">answer prompts</span></div>
<div class="r"><span><kbd>-</kbd> <kbd>=</kbd></span><span class="n">view size</span></div>
<div class="r"><span><kbd>F1</kbd>&ndash;<kbd>F12</kbd></span><span class="n">help, save, load, ...</span></div>
</div>
<div class="hint">Click the video (or tick "keys to Doom") to play from this page; untick it to give the keyboard back.
New game: Esc, Enter, Enter, Enter.</div></div>
<div id="s">connecting...</div>
<label id="m"><input type="checkbox" id="mc"> memory map</label>
<label id="k"><input type="checkbox" id="kc"> keys to Doom</label>
<script>
const s = document.getElementById('s'), v = document.getElementById('v');
v.onerror = () => setTimeout(() => { v.src = '/stream?' + Date.now(); }, 1000);
async function tick() {
  try {
    const r = await (await fetch('/status')).json();
    document.body.classList.toggle('doom', r.mode === 'doom');
    s.innerHTML = `${r.device} &middot; ${r.size} &middot; ${r.fps.toFixed(1)} fps &middot; frame ${r.frames}` +
      (r.recording ? ' &middot; <b style="color:#f66">recording</b>' : '') +
      (r.keys ? ` &middot; Teensy ${r.keys}` : '') +
      (r.mode ? ` &middot; ${r.mode}` : '') +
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
kc.onchange = () => {
  document.body.classList.toggle('keys', on()); if (!on()) releaseAll(); kc.blur();
  if (on()) { document.body.classList.add('doom'); fetch('/mode?m=doom', {method: 'POST'}); }
};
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

// chat feed: question / token / end / info events from the model runner (POST /chat/event)
const cbox = document.getElementById('c');
let live = null;
function line(cls, text) {
  const d = document.createElement('div'); d.className = cls; d.textContent = text; cbox.appendChild(d);
  while (cbox.children.length > 400) cbox.removeChild(cbox.firstChild);
  return d;
}
function chatEvent(e) {
  if (e.type === 'cur') return cursor(e);
  const near = cbox.scrollHeight - cbox.scrollTop - cbox.clientHeight < 60;
  if (e.type === 'q') document.body.classList.remove('doom');
  if (e.type === 'q') { if (live) live.classList.remove('live'); line('q', e.text); live = line('a live', ''); }
  else if (e.type === 'tok') { if (!live) live = line('a live', ''); live.textContent += e.text; }
  else if (e.type === 'end') { if (live) { live.classList.remove('live'); if (e.text) line('i', e.text); } live = null; }
  else if (e.type === 'info') line('i', e.text);
  if (near) cbox.scrollTop = cbox.scrollHeight;
}
const es = new EventSource('/chat/stream');
es.onmessage = m => chatEvent(JSON.parse(m.data));

// memory map overlay: the layout the model runner posted (GET /layout), drawn in capture-frame coordinates
const ov = document.getElementById('ov'), tip = document.getElementById('tip'), mc = document.getElementById('mc');
const GROUP = {vector: '#4dd0e1', attention: '#ffd54f', logits: '#f06292', products: '#81c784', cache: '#e0e0e0'};
const SVGNS = 'http://www.w3.org/2000/svg';
let layoutStamp = null;
function el(n, a) { const e = document.createElementNS(SVGNS, n); for (const k in a) e.setAttribute(k, a[k]); return e; }
async function loadLayout() {
  let L;
  try { L = await (await fetch('/layout')).json(); } catch (e) { return; }
  if (!L.regions || L.stamp === layoutStamp) return;
  layoutStamp = L.stamp;
  const [ax, bx, ay, by] = L.video.map;
  ov.replaceChildren();
  // the screen's outline, then big regions first so small ones stay on top (hover reaches them)
  ov.appendChild(el('rect', {x: bx, y: by, width: ax * L.screen.w, height: ay * L.screen.h, stroke: '#666',
                             'stroke-dasharray': '6 4', style: 'pointer-events:none'}));
  const regs = L.regions.slice().sort((a, b) => b.w * b.h - a.w * a.h);
  for (const r of regs) {
    const X = ax * r.x + bx, Y = ay * r.y + by, W = Math.max(ax * r.w, 2), H = Math.max(ay * r.h, 2);
    const c = GROUP[r.group] || '#fff';
    const rc = el('rect', {x: X, y: Y, width: W, height: H, stroke: c});
    if (r.group === 'products' && r.name !== 'products') rc.setAttribute('stroke-dasharray', '4 3');
    rc.onmousemove = e => {
      tip.style.display = 'block';
      tip.style.left = Math.min(e.clientX + 14, innerWidth - 440) + 'px';
      tip.style.top = Math.min(e.clientY + 14, innerHeight - 90) + 'px';
      tip.textContent = `${r.name}\nVRAM 0x${r.addr.toString(16).padStart(7, '0')}  ${r.w} x ${r.h} at (${r.x}, ${r.y})` +
                        `\n${r.descr}`;
    };
    rc.onmouseleave = () => { tip.style.display = 'none'; };
    rc.onclick = () => v.onclick();
    ov.appendChild(rc);
    const sub = r.group === 'products' && r.name !== 'products';
    if (!sub && H >= 12 && W >= 60) {
      const t = el('text', {x: X + 4, y: Y + 13, fill: c}); t.textContent = r.name; ov.appendChild(t);
    }
  }
  if (L.model) { const t = el('text', {x: bx + 6, y: by + ay * L.screen.h - 8, fill: '#aaa'});
                 t.textContent = L.model + ': working set, live'; ov.appendChild(t); }
}
// token cursor: the rectangles this position writes (K/V caches) and the chosen token's logit, in screen pixels
const cu = document.getElementById('cu');
let vmap = null;
async function loadMap() { try { vmap = (await (await fetch('/layout')).json()).video.map; } catch (e) {} }
loadMap(); setInterval(loadMap, 5000);
function cursor(e) {
  // quiet marks: a white tick outside each cache at this position's column (V) or row (K), a faint outline over
  // it, and a ring on the chosen token's logit with a label
  if (!vmap) return;
  const [ax, bx, ay, by] = vmap;
  cu.replaceChildren();
  let lab = null;
  for (const [x, y, w, h, kind] of e.rects) {
    const X = ax * x + bx, Y = ay * y + by;
    const W = Math.min(Math.max(ax * w, 1), 1920 - X), H = Math.min(Math.max(ay * h, 1), 1080 - Y);
    if (kind === 'logit') {
      cu.appendChild(el('circle', {cx: X + W / 2, cy: Y + H / 2, r: 9, class: 'ring'}));
      lab = [X + W / 2 + 14, Y + 7];
    } else if (kind === 'v') {            // tick above the column, outline down it
      cu.appendChild(el('path', {d: `M${X + W / 2 - 5} ${Y - 9} h10 l-5 7 z`, class: 't'}));
      cu.appendChild(el('rect', {x: X - 1, y: Y, width: W + 2, height: H, class: 'o'}));
    } else if (kind === 'k') {            // tick left of the row, outline along it
      cu.appendChild(el('path', {d: `M${Math.max(X - 9, 0)} ${Y + H / 2 - 5} v10 l7 -5 z`, class: 't'}));
      cu.appendChild(el('rect', {x: X, y: Y - 1, width: W, height: H + 2, class: 'o'}));
    }
  }
  if (lab) { const t = el('text', {x: lab[0], y: lab[1]});
             t.textContent = `pos ${e.pos}: ${JSON.stringify(e.piece)}`; cu.appendChild(t); }
}

mc.onchange = () => { document.body.classList.toggle('map', mc.checked); if (mc.checked) loadLayout(); mc.blur(); };
setInterval(() => { if (mc.checked) loadLayout(); }, 5000);
</script></body></html>"""

# /obs: a 1920x1080 page for a stream (OBS browser source). Left, the card's screen undistorted back to its own
# aspect, with the memory map drawn over it and one region at a time spotlighted with its description; right, the
# question being answered, the answer as it streams, the last few answers and a legend. Doom mode shows the screen
# and Doom's controls instead.
OBS_PAGE = r"""<!DOCTYPE html>
<html><head><meta charset="utf-8"><title>GeForce2 stream</title>
<style>
html,body{margin:0;width:1920px;height:1080px;overflow:hidden;background:#0c0c0c;color:#ddd;font:20px system-ui,sans-serif}
#cv{position:absolute;left:0;top:0;width:1440px;height:1080px;z-index:1;background:#000;transition:opacity .5s}
#cv.fade{opacity:0}
#side{position:absolute;left:1440px;top:0;width:480px;height:1080px;box-sizing:border-box;padding:26px 26px 20px;
      display:flex;flex-direction:column;gap:16px;background:#111;border-left:1px solid #2a2a2a;z-index:2}
h1{flex:none;margin:0;font:700 28px/1.15 system-ui,sans-serif;color:#fff} h1 small{display:block;margin-top:8px;font:400 16px/1.35 system-ui,sans-serif;color:#9a9a9a}
.lab{font:600 13px system-ui,sans-serif;letter-spacing:.08em;text-transform:uppercase;color:#777;margin-bottom:6px}
#now{flex:none;height:255px;display:flex;flex-direction:column;overflow:hidden}
#now .q{flex:none;max-height:55px;overflow:hidden;font:600 21px/1.3 system-ui,sans-serif;color:#8ab4f8}
#now .a{flex:1;min-height:0;margin-top:8px;font:22px/1.35 ui-monospace,monospace;color:#f2f2f2;white-space:pre-wrap;overflow:hidden}
#now .q.live:after,#now .a.live:after{content:"\2588";color:#4a8;animation:b 1s steps(1) infinite} @keyframes b{50%{opacity:0}}
#now .st{flex:none;height:38px;margin-top:6px;overflow:hidden;font:14px/1.35 ui-monospace,monospace;color:#888}
#ex{flex:none;height:305px;box-sizing:border-box;display:flex;flex-direction:column;overflow:hidden;padding:12px 14px;border:1px solid #333;border-radius:8px;background:#161616}
#ex .d{flex:1;min-height:0;overflow:hidden}
#ex .n{font:600 19px system-ui,sans-serif;color:#fff} #ex .d{margin-top:6px;font:16px/1.4 system-ui,sans-serif;color:#bbb}
#ex .d b{color:#eee;font-weight:600}
#spot .n{font:600 17px ui-monospace,monospace} #spot .d{margin-top:4px;font:15px/1.35 system-ui,sans-serif;color:#bbb}
#leg{flex:none;display:grid;grid-template-columns:1fr 1fr;gap:3px 12px;font:14px system-ui,sans-serif;color:#aaa}
#leg i{display:inline-block;width:12px;height:12px;margin-right:7px;border-radius:2px;vertical-align:-1px}
#prev{flex:1;overflow:hidden;min-height:0} #prev .e{margin-bottom:10px;font:15px/1.35 system-ui,sans-serif}
#prev .e .q{color:#6f93c8} #prev .e .a{color:#aaa;font-family:ui-monospace,monospace}
#foot{flex:none;font:17px/1.35 system-ui,sans-serif;color:#ccc;border-top:1px solid #2a2a2a;padding-top:12px} #foot b{color:#fff}
#dots{flex:none;display:flex;gap:6px;margin-top:10px} #dots span{flex:1;height:4px;border-radius:2px;background:#333} #dots span.on{background:#8ab4f8}
#llm,#doom{display:flex;flex-direction:column;gap:16px;flex:1;min-height:0}
body:not(.doom) #doom{display:none} body.doom #llm{display:none}
#doom .r{display:flex;gap:12px;font:17px system-ui,sans-serif;color:#bbb;margin:3px 0}
#doom kbd{min-width:24px;padding:1px 7px;border:1px solid #555;border-bottom-width:3px;border-radius:4px;background:#222;color:#fff;font:15px ui-monospace,monospace;text-align:center}
</style></head><body>
<canvas id="cv" width="1440" height="1080"></canvas>
<div id="side">
<h1>A language model on a GeForce2 MX<small>A graphics card from 2000: no shaders, no CUDA, no PC. Every multiply happens in its fixed-function 3D engine. The picture is its video memory, live.</small></h1>
<div id="llm">
  <div id="now"><div class="lab" id="nl">Now answering</div><div class="q" id="nq">waiting for a question</div><div class="a" id="na"></div><div class="st" id="ns"></div></div>
  <div id="ex"><div class="lab" id="exl">On screen</div><div class="n" id="exn"></div><div class="d" id="exd"></div><div id="dots"></div></div>
  <div id="leg">
    <span><i style="background:#4dd0e1"></i>vectors</span><span><i style="background:#81c784"></i>matrix products</span>
    <span><i style="background:#ffd54f"></i>attention</span><span><i style="background:#e0e0e0"></i>key/value cache</span>
    <span><i style="background:#f06292"></i>logits</span><span>red +, blue &minus;, black 0</span>
  </div>
  <div id="prev"><div class="lab">Earlier</div></div>
</div>
<div id="doom"><div class="lab">Now playing</div>
  <div style="font:600 22px system-ui,sans-serif;color:#fff">Doom, drawn by the GeForce's own 3D engine</div>
  <div style="font:16px/1.4 system-ui,sans-serif;color:#aaa">Doom runs on a Teensy 4.1 microcontroller, which sends walls, floors and sprites to the card as textured polygons.</div>
  <div><div class="r"><span><kbd>&uarr;</kbd><kbd>&darr;</kbd></span>move</div><div class="r"><span><kbd>&larr;</kbd><kbd>&rarr;</kbd></span>turn</div>
  <div class="r"><span><kbd>Ctrl</kbd></span>fire</div><div class="r"><span><kbd>Space</kbd></span>open doors</div></div>
</div>
<div id="foot">Ask it something: <b>mikeayles.com/blog/geforce2-llm</b></div>
</div>
<script>
const cv = document.getElementById('cv'), g = cv.getContext('2d');
// The capture frames: read /stream ourselves and decode each JPEG, rather than a hidden <img src=/stream>.
// Firefox stops advancing a multipart <img> it never paints (it sat under the canvas), which froze the picture
// for seconds at a time. v is the newest decoded frame (an ImageBitmap); a frame is drawn as soon as it decodes,
// and frames that arrive while one is still decoding are skipped, so it never falls behind.
let v = {naturalWidth: 0};
async function pump() {
  const dec = new TextDecoder();
  for (;;) {
    try {
      const rd = (await fetch('/stream?' + Date.now(), {cache: 'no-store'})).body.getReader();
      let buf = new Uint8Array(0), busy = false;
      for (;;) {
        const {value, done} = await rd.read();
        if (done) break;
        const nb = new Uint8Array(buf.length + value.length); nb.set(buf); nb.set(value, buf.length); buf = nb;
        for (;;) {
          // header: --frame\r\nContent-Type: image/jpeg\r\nContent-Length: N\r\n\r\n
          let he = -1;
          for (let i = 0; i + 3 < buf.length && i < 400; i++)
            if (buf[i] === 13 && buf[i + 1] === 10 && buf[i + 2] === 13 && buf[i + 3] === 10) { he = i; break; }
          if (he < 0) break;
          const m = /Content-Length: *(\d+)/i.exec(dec.decode(buf.subarray(0, he)));
          if (!m) { buf = buf.subarray(he + 4); continue; }
          const n = +m[1], start = he + 4;
          if (buf.length < start + n + 2) break;
          const jpg = buf.slice(start, start + n); buf = buf.subarray(start + n + 2);
          if (busy) continue;
          busy = true;
          createImageBitmap(new Blob([jpg], {type: 'image/jpeg'})).then(b => {
            const old = v; v = b; v.naturalWidth = b.width; if (old.close) old.close(); busy = false; frameDrawn = false;
          }, () => { busy = false; });
        }
      }
    } catch (e) {}
    await new Promise(r => setTimeout(r, 1000));
  }
}
let frameDrawn = true;
pump();
const GROUP = {vector: '#4dd0e1', attention: '#ffd54f', logits: '#f06292', products: '#81c784', cache: '#e0e0e0'};
let L = null, cur = null, curMarks = null, spotIdx = 0, spotR = null;

// ---- scenes: each is a list of panels {src: [x, y, w, h] in screen pixels, dst: [x, y, w, h] on the canvas,
// rows: draw screen row by row (each row its own capture line), title}, plus the sidebar text
const SCENES = {
  full: {secs: 45, name: 'The whole working set',
    text: 'Everything the model is working on, scanned straight out of VRAM as it computes. Every rectangle is a tensor at its real shape. The highlighted box moves around to show what each one is.',
    panels: () => [{src: [0, 0, 1600, 1200], dst: [0, 0, 1440, 1080]}], spot: true},
  cache: {secs: 25, name: 'The key/value cache',
    text: 'Every word read or written leaves a <b>key</b> and a <b>value</b> here in each of the 8 layers, so later words can look back at it. There is room for 128 words; this zooms in on the part filled so far. Top: keys, 4 words to a row. Bottom: values, a column per word. White ticks: where this word goes.',
    panels: cachePanels},
  products: {secs: 25, name: 'Matrix multiplies',
    text: 'About 90% of the work. The weights sit in VRAM as textures. Each pass draws a rectangle where every pixel is <b>4 multiply-adds</b>, done by the register combiners. Then reduction passes add the left half to the right half, halving the width again and again until one column is left: the output vector. The shapes are the layers: q (512 wide), the feed-forward layer (1408 wide), attention.',
    panels: () => [{src: [0, 36, 800, 512], dst: [0, 80, 1440, 922], title: 'products zone, left half, 1.8x'}]},
  top: {secs: 30, name: 'The coloured rows at the top',
    text: 'Each thin row is a vector: <b>one byte per number</b>, red positive, blue negative, black zero. Rows 0-7: the model\'s working vectors (the residual stream, query, key, value, the 1408-wide feed-forward layer). Rows 8-31: attention, a row per head. Rows 32-35: the <b>logits</b>, one byte for each of 4096 words, then the same with random noise added. The brightest pixel there is the next word.',
    panels: () => [{src: [0, 0, 800, 36], dst: [0, 60, 1440, 432], rows: true, title: 'columns 0-799, every row 12x'},
                   {src: [800, 0, 800, 36], dst: [0, 560, 1440, 432], rows: true, title: 'columns 800-1599'}]},
};
// the cache has room for 128 positions but a question and its answer use ~20, and it is cleared for each
// question: show only the filled part (at least 16 positions, in steps of 8), brightened since the values are small
let usedPos = 0;
function cachePanels() {
  const n = Math.min(128, Math.max(16, Math.ceil((usedPos + 2) / 8) * 8)), kr = n / 4, out = [];
  const kh = 56, vw = 172, gap = 8, vy = 40 + 8 * kh + 70, vh = 1070 - vy;
  for (let l = 0; l < 8; l++) {
    out.push({src: [0, 548 + 32 * l, 1600, kr], dst: [0, 40 + l * kh, 1440, kh - 4], rows: true, gain: 2.5,
              title: l ? null : `keys, 8 layers: the first ${n} of 128 positions, 4 to a row (brightness x2.5)`});
    out.push({src: [128 * l, 804, n, 396], dst: [l * (vw + gap) + 4, vy, vw, vh], gain: 2.5,
              title: l ? null : `values, 8 layers: one column per position, ${n} of 128 shown`});
  }
  return out;
}
const ORDER = ['full', 'cache', 'products', 'top'];
let pinned = 'auto', scene = 'full', sceneT0 = performance.now();
const dots = document.getElementById('dots');
for (const k of ORDER) { const d = document.createElement('span'); d.dataset.k = k; dots.appendChild(d); }
function setScene(k) {
  if (k === scene) return;
  cv.classList.add('fade');
  setTimeout(() => { scene = k; sceneT0 = performance.now(); sidebar(); cv.classList.remove('fade'); }, 500);
}
function sidebar() {
  const S = SCENES[scene];
  document.getElementById('exn').textContent = S.name;
  document.getElementById('exd').innerHTML = S.text + (S.spot && spotR ? `<div id="spot" style="margin-top:10px"><div class="n" style="color:${GROUP[spotR.group] || '#fff'}">${spotR.name}</div><div class="d">${spotR.descr}</div></div>` : '');
  for (const d of dots.children) d.classList.toggle('on', d.dataset.k === scene);
}
setInterval(() => {
  if (pinned !== 'auto') { if (SCENES[pinned]) setScene(pinned); return; }
  if ((performance.now() - sceneT0) / 1000 > SCENES[scene].secs) setScene(ORDER[(ORDER.indexOf(scene) + 1) % ORDER.length]);
}, 500);

// ---- drawing: capture pixel = a * screen pixel + b (the measured map)
function cap(x, y) { const [ax, bx, ay, by] = L.video.map; return [ax * x + bx, ay * y + by]; }
function draw() {
  g.fillStyle = '#000'; g.fillRect(0, 0, 1440, 1080);
  g.imageSmoothingEnabled = false;
  const doom = document.body.classList.contains('doom');
  if (!L || !L.screen || doom || !v.naturalWidth) { if (v.naturalWidth) g.drawImage(v, 0, 0, 1440, 1080); return; }
  for (const P of SCENES[scene].panels()) panel(P);
}
function panel(P) {
  const [x, y, w, h] = P.src, [dx, dy, dw, dh] = P.dst, [ax, , ay] = L.video.map;
  g.filter = P.gain ? `brightness(${P.gain})` : 'none';
  if (P.rows) {
    const rh = dh / h;
    for (let r = 0; r < h; r++) {
      const [cx, cy] = cap(x, y + r + 0.5);
      g.drawImage(v, cx, Math.floor(cy), ax * w, 1, dx, dy + r * rh, dw, rh);
    }
  } else {
    const [cx, cy] = cap(x, y); g.drawImage(v, cx, cy, ax * w, ay * h, dx, dy, dw, dh);
  }
  g.filter = 'none';
  const sx = dw / w, sy = dh / h;
  const map = (r) => [dx + (r.x - x) * sx, dy + (r.y - y) * sy, r.w * sx, r.h * sy];
  g.save(); g.beginPath(); g.rect(dx, dy, dw, dh); g.clip();
  // region outlines and names
  g.lineWidth = 1.5; g.font = '15px ui-monospace,monospace'; g.textBaseline = 'top';
  for (const r of L.regions) {
    if (r.x >= x + w || r.x + r.w <= x || r.y >= y + h || r.y + r.h <= y) continue;
    const sub = r.group === 'products' && r.name !== 'products';
    const [X, Y, W, H] = map(r), c = GROUP[r.group] || '#fff';
    g.globalAlpha = sub ? .45 : .6; g.strokeStyle = c; g.setLineDash(sub ? [5, 4] : []);
    g.strokeRect(X + .5, Y + .5, Math.max(W - 1, 1), Math.max(H - 1, 1));
    if (!sub && H >= 9 && W >= 60) {
      // the label fits its row: thin rows (the top band at 12 px a row) get a smaller font
      const fs = Math.min(15, Math.floor(H - 2)), fy = Y + (H < 20 ? (H - fs) / 2 : 3);
      g.font = fs + 'px ui-monospace,monospace';
      g.globalAlpha = 1; g.setLineDash([]); g.lineWidth = fs < 12 ? 3 : 4; g.strokeStyle = '#000';
      g.strokeText(r.name, X + 5, fy); g.fillStyle = c; g.fillText(r.name, X + 5, fy); g.lineWidth = 1.5;
    }
  }
  g.setLineDash([]); g.globalAlpha = 1;
  // spotlight (full scene)
  if (SCENES[scene].spot && spotR) {
    const [X, Y, W, H] = map(spotR), p = 7;
    g.lineWidth = 3; g.strokeStyle = GROUP[spotR.group] || '#fff'; g.fillStyle = 'rgba(255,255,255,.08)';
    g.fillRect(X - p, Y - p, W + 2 * p, H + 2 * p); g.strokeRect(X - p, Y - p, W + 2 * p, H + 2 * p);
  }
  // token cursor
  if (curMarks) {
    g.fillStyle = '#fff'; g.strokeStyle = 'rgba(255,255,255,.55)'; g.lineWidth = 1.5;
    for (const [rx, ry, rw, rhh, kind] of curMarks.rects) {
      if (rx >= x + w || rx + rw <= x || ry >= y + h || ry + rhh <= y) continue;
      const [X, Y, W, H] = map({x: rx, y: ry, w: rw, h: rhh});
      if (kind === 'logit') {
        g.lineWidth = 3; g.strokeStyle = '#fff'; g.beginPath(); g.arc(X + W / 2, Y + H / 2, 11, 0, 7); g.stroke();
        g.font = '22px ui-monospace,monospace'; g.lineWidth = 5; g.strokeStyle = '#000';
        const t = JSON.stringify(curMarks.piece); g.strokeText(t, X + W / 2 + 16, Y - 2); g.fillStyle = '#fff'; g.fillText(t, X + W / 2 + 16, Y - 2);
        g.lineWidth = 1.5; g.strokeStyle = 'rgba(255,255,255,.55)'; g.fillStyle = '#fff';
      } else if (kind === 'v') {
        g.beginPath(); g.moveTo(X + W / 2 - 6, Y - 11); g.lineTo(X + W / 2 + 6, Y - 11); g.lineTo(X + W / 2, Y - 3); g.fill();
        g.strokeRect(X - 1, Y, W + 2, H);
      } else if (kind === 'k') {
        g.beginPath(); g.moveTo(Math.max(X - 11, 0), Y + H / 2 - 6); g.lineTo(Math.max(X - 11, 0), Y + H / 2 + 6); g.lineTo(Math.max(X - 3, 8), Y + H / 2); g.fill();
        g.strokeRect(X, Y - 1, W, H + 2);
      }
    }
  }
  g.restore();
  if (P.title) {
    g.font = '600 17px system-ui,sans-serif'; g.textBaseline = 'bottom'; g.fillStyle = '#9a9a9a';
    g.fillText(P.title, dx + 4, dy - 8);
  }
}
// redraw on every new frame, and at least 5 times a second for the overlays; a timer rather than
// requestAnimationFrame, which a browser may pause for a window it thinks nobody is looking at
let last = 0;
setInterval(() => {
  const t = performance.now();
  if (!frameDrawn || t - last > 200) { frameDrawn = true; last = t; try { draw(); } catch (e) {} }
}, 15);

// ---- layout, mode, scene pin
async function loadLayout() { try { L = await (await fetch('/layout')).json(); } catch (e) {} }
loadLayout(); setInterval(loadLayout, 5000);
let spotList = [];
setInterval(() => {
  if (!L || !L.regions) return;
  spotList = L.regions.filter(r => !(r.group === 'products' && r.name !== 'products')).sort((a, b) => a.addr - b.addr);
  spotR = spotList[spotIdx++ % spotList.length]; if (scene === 'full') sidebar();
}, 6000);
async function tick() {
  try { const r = await (await fetch('/status')).json();
        document.body.classList.toggle('doom', r.mode === 'doom');
        if (r.obs_scene && r.obs_scene !== pinned) { pinned = r.obs_scene; if (pinned === 'auto') sceneT0 = performance.now(); } }
  catch (e) {}
}
setInterval(tick, 2000); tick(); sidebar();

// ---- chat feed
const nq = document.getElementById('nq'), na = document.getElementById('na'), ns = document.getElementById('ns'), prev = document.getElementById('prev');
function archive() {
  if (!cur || !cur.a) return;
  const e = document.createElement('div'); e.className = 'e';
  const q = document.createElement('div'); q.className = 'q'; q.textContent = '> ' + cur.q;
  const a = document.createElement('div'); a.className = 'a'; a.textContent = cur.a;
  if (cur.q) e.append(q); e.append(a); prev.insertBefore(e, prev.children[1] || null);
  while (prev.children.length > 5) prev.removeChild(prev.lastChild);
}
// While the card reads the prompt (one forward pass per prompt token, before the first answer token) the question
// types itself out in step with those passes. The prompt's length in tokens isn't sent, so it is estimated as
// the chat template's overhead plus ~3.5 characters a token, and the overhead is relearned after each question.
const nl = document.getElementById('nl');
let pre = null, qShown = 0, qTarget = 0, overhead = 14;
setInterval(() => {
  if (!cur || qShown >= qTarget) return;
  qShown = Math.min(qTarget, qShown + Math.max(1, Math.ceil((qTarget - qShown) / 10)));
  nq.textContent = cur.q.slice(0, qShown);
}, 45);
function chat(e) {
  if (e.type === 'cur') {
    curMarks = e; usedPos = Math.max(usedPos, e.pos + 1);
    if (pre && cur) qTarget = Math.min(cur.q.length, Math.round(cur.q.length * (e.pos + 1) / (overhead + cur.q.length / 3.5)));
    if (pre) pre.steps = e.pos + 1;
    return;
  }
  if (e.type === 'q') {
    archive(); cur = {q: e.text, a: ''}; pre = {steps: 0}; qShown = qTarget = 0; usedPos = 0;
    nq.textContent = ''; nq.className = 'q live'; nl.textContent = 'Reading the question';
    na.textContent = ''; na.className = 'a'; ns.textContent = '';
  }
  else if (e.type === 'tok') {
    if (!cur) { cur = {q: '', a: ''}; nq.textContent = ''; }
    if (pre) {
      if (pre.steps > 0) overhead = Math.max(0, 0.5 * overhead + 0.5 * (pre.steps - cur.q.length / 3.5));
      pre = null; qTarget = cur.q.length; nq.className = 'q'; nl.textContent = 'Now answering';
    }
    cur.a += e.text; na.textContent = cur.a; na.className = 'a live'; na.scrollTop = na.scrollHeight;
  }
  else if (e.type === 'end') {
    if (pre && cur) { pre = null; qTarget = cur.q.length; nq.className = 'q'; nl.textContent = 'Now answering'; }
    na.className = 'a'; if (e.text) ns.textContent = e.text;
  }
}
const es = new EventSource('/chat/stream'); es.onmessage = m => chat(JSON.parse(m.data));
</script></body></html>""".encode()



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


class Chat:
    """Events from the model runner, replayed to every page: the last 500 kept for pages that join late."""

    def __init__(self):
        self.cv = threading.Condition()
        self.events = []                    # (id, json bytes)
        self.next = 0

    def add(self, ev):
        with self.cv:
            if ev.get("type") == "cur":     # token cursor: one per step; only the newest is worth replaying
                self.events = [(k, e) for k, e in self.events if not e.startswith(b'{"type": "cur"')]
            self.events.append((self.next, json.dumps(ev).encode()))
            self.next += 1
            self.events = self.events[-500:]
            self.cv.notify_all()

    def since(self, i, timeout=15):
        with self.cv:
            self.cv.wait_for(lambda: self.next > i, timeout)
            return [(k, e) for k, e in self.events if k >= i], self.next


class Handler(BaseHTTPRequestHandler):
    cap = None
    keys = None
    chat = None
    viewers = 0
    layout = None
    mode = "chat"
    obs_scene = "auto"     # /obs page: auto (rotate) or one scene pinned (POST /obs/scene?s=)
    vmap = [1.2271, 0.2, 0.8996, 0.4]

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
        if u.path == "/chat/event":
            n = int(self.headers.get("Content-Length", 0))
            try:
                ev = json.loads(self.rfile.read(n))
            except ValueError:
                return self.send(400, "text/plain", b"JSON body: {type: q|tok|end|info, text}\n")
            Handler.chat.add(ev)
            if ev.get("type") == "q":
                Handler.mode = "chat"
            return self.send(200, "text/plain", b"ok\n")
        if u.path == "/layout":
            n = int(self.headers.get("Content-Length", 0))
            try:
                lay = json.loads(self.rfile.read(n))
                assert isinstance(lay.get("regions"), list)
            except (ValueError, AssertionError, AttributeError):
                return self.send(400, "text/plain", b"JSON body: {screen: {w, h}, regions: [...]}\n")
            lay["stamp"] = time.time()
            Handler.layout = lay
            try:
                LAYOUT_FILE.parent.mkdir(parents=True, exist_ok=True)
                LAYOUT_FILE.write_text(json.dumps(lay))
            except OSError:
                pass
            return self.send(200, "text/plain", f"{len(lay['regions'])} regions\n".encode())
        if u.path == "/map":
            n = int(self.headers.get("Content-Length", 0))
            try:
                m = [float(v) for v in json.loads(self.rfile.read(n))["map"]]
                assert len(m) == 4 and m[0] > 0 and m[2] > 0
            except (ValueError, KeyError, TypeError, AssertionError):
                return self.send(400, "text/plain", b'JSON body: {"map": [ax, bx, ay, by]}\n')
            Handler.vmap = m
            if Handler.layout:
                Handler.layout["stamp"] = time.time()      # the page redraws the overlay with the new map
            try:
                MAP_FILE.parent.mkdir(parents=True, exist_ok=True)
                MAP_FILE.write_text(json.dumps(m))
            except OSError:
                pass
            return self.send(200, "text/plain", f"map {m}\n".encode())
        if u.path == "/obs/scene" and q.get("s") in ("auto", "full", "cache", "products", "top"):
            Handler.obs_scene = q["s"]
            return self.send(200, "text/plain", f"obs scene {q['s']}\n".encode())
        if u.path == "/mode" and q.get("m") in ("doom", "chat"):
            Handler.mode = q["m"]
            return self.send(200, "text/plain", f"{Handler.mode}\n".encode())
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
        if u.path == "/obs":
            return self.send(200, "text/html; charset=utf-8", OBS_PAGE)
        if u.path == "/layout":
            lay = dict(Handler.layout or {})
            ax, bx, ay, by = Handler.vmap
            lay["video"] = dict(size=c.size, map=[ax, bx, ay, by])
            return self.send(200, "application/json", json.dumps(lay).encode())
        if u.path == "/status":
            fps = (len(c.times) - 1) / (c.times[-1] - c.times[0]) if len(c.times) > 1 else 0.0
            return self.send(200, "application/json", json.dumps(dict(
                device=getattr(c, "cur_dev", None), size=c.size, frames=c.n, fps=fps,
                viewers=Handler.viewers, recording=bool(c.recorders), keys=Handler.keys.stat,
                mode=Handler.mode, obs_scene=Handler.obs_scene)).encode())
        if u.path == "/chat/stream":
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            try:
                i = 0
                while True:
                    evs, i = Handler.chat.since(i)
                    if not evs:
                        self.wfile.write(b": keepalive\n\n")
                    for _, e in evs:
                        self.wfile.write(b"data: " + e + b"\n\n")
                    self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError):
                pass
            return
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
    ap.add_argument("--port", type=int, default=urlparse(os.environ.get("GF2_CAPTURE", "http://127.0.0.1:8090")).port or 8090,
                    help="default: the port of $GF2_CAPTURE, else 8090")
    ap.add_argument("--device")
    ap.add_argument("--size", default="1920x1080")
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--map", default=None,
                    help="screen -> capture pixels: ax,bx,ay,by (capture_x = ax x + bx, capture_y = ay y + by); "
                         "default: the last map POSTed to /map (calibrate_map.py), else 1.2271,0.2,0.8996,0.4")
    a = ap.parse_args()
    if a.map:
        Handler.vmap = [float(v) for v in a.map.split(",")]
    else:
        try:
            Handler.vmap = [float(v) for v in json.loads(MAP_FILE.read_text())]
        except (OSError, ValueError):
            pass
    try:
        Handler.layout = json.loads(LAYOUT_FILE.read_text())
    except (OSError, ValueError):
        Handler.layout = None
    Handler.cap = Capture(a.device, a.size, a.fps)
    Handler.keys = Keys()
    Handler.chat = Chat()
    srv = ThreadingHTTPServer(("127.0.0.1", a.port), Handler)
    srv.daemon_threads = True
    print(f"live view: http://127.0.0.1:{a.port}/", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
