# Putting the GeForce online: live chat, live picture, YouTube

How the blog post's live widget reaches the card, and the exact steps to go live. It follows kev-gpt's live chat
(chat.mikeayles.com): a Cloudflare named tunnel from a serving box to one local server, a per-visitor key from
`CF-Connecting-IP`, input caps, and a widget in the blog post that talks to the tunnel hostname directly. Nothing
in this document has been created on Cloudflare or YouTube yet: every outward-facing step is marked **(you)**.

## The shape

```
browser (blog post widget, or geforce.mikeayles.com itself)
   │  https: /live.jpg (1 fps, edge-cached), /api/events (SSE), POST /api/ask
   ▼
Cloudflare ── named tunnel "geforce2llm" ──▶ this PC, 127.0.0.1:8095  public_server.py (public port)
                                                 │ frames: GET /status, /frame.jpg      ▲ /queue/next, /chat/event
                                                 ▼                                      │ (private port 8096)
                                       capture_server.py :8090              mz_loop.py --server :8096 --queue
                                       (ffmpeg owns /dev/video5)                         │ Teensy link
                                                 ▲ MS2130 ◀ HDMI ◀ converter ◀ VGA ◀ GeForce2 MX
```

- **capture_server.py is never exposed.** It takes Doom keys (`/key`) and an unauthenticated `POST /chat/event`,
  and it listens on 127.0.0.1 only. Keep it that way.
- **public_server.py** has two listeners, both on 127.0.0.1:
  - **8095, public**, the only port in the tunnel: a standalone page at `/`, `/live.jpg`, `/live.mjpg` (capped),
    `/api/state`, `/api/events`, `POST /api/ask`, `/healthz`.
  - **8096, private**, never tunnelled: `/queue/next` and `POST /chat/event` for the loop, `/overlay` and `/obs` for
    OBS, `/admin` for you. Events posted here are forwarded to capture_server, so its own page still shows the chat.
- **The loop** is `mz_loop.py --server http://127.0.0.1:8096 --queue`: visitors' questions first, its own list when
  nobody is waiting (`chat_queue.py`). Without `--queue` it behaves exactly as before.

### What kev-gpt did, and what carried over

| | kev-gpt (chat.mikeayles.com) | here |
|---|---|---|
| exposure | cloudflared named tunnel `kevin-chat`, one ingress rule to the serving box's server on :8090, catch-all 404 | tunnel `geforce2llm`, one ingress rule to public_server.py's public port :8095, catch-all 404 |
| server | `webchat/demo/server.py`, asyncio + `websockets`, serves its page and the `wss://` upgrade on one port | stdlib `ThreadingHTTPServer`, serves its page, SSE and JSON on one port |
| blog widget | `KevinChat.jsx`, `new WebSocket("wss://chat.mikeayles.com")`, reconnects every 2 s, offline card ("resting between demos") | `GeForceChat.jsx`, `EventSource` + `fetch`, reconnects every 8 s, offline card |
| CORS | none needed (WebSocket); the server does not check Origin | SSE and POST are cross-origin: an Origin allowlist (www.mikeayles.com, mikeayles.com, localhost:4321); `POST /api/ask` refuses other origins |
| visitor key | `CF-Connecting-IP`, then `X-Forwarded-For`, then the connection | `CF-Connecting-IP` when the request comes from the tunnel (127.0.0.1), else the socket address; held in memory, logged as a salted hash |
| input caps | prompt truncated to 512 characters, 64 KB frames, 96-token prompt and reply caps for Big Kev | 3 to 160 characters after normalising, `<`, `>`, `|` and control characters stripped (no injected `<|im_end|>`), 2 KB request bodies, answers capped by the loop's `--max 80` and the 256-token context |
| rate limiting | "per-IP rate limiting at the tunnel" in the plan; in the code a `--max-clients` 503 backstop | per visitor: one question every 45 s, 10 an hour, one waiting at a time; queue cap 15; `--max-sse 400` and `--max-mjpeg 20` backstops with 503 + Retry-After |
| queueing | batch assembly, `queue` depth in the stats frames, "N waiting for the FPGA" in the bubbles (Big Kev, one reply at a time) | a visible queue: names and questions on the page and the stream, position and ETA returned to the asker |
| abuse | "the model is too dumb to be dangerous"; length caps | the same argument plus a small word filter (`--blocklist` for more), no links, repeated-character and not-a-question checks, three filtered questions = an hour's ban; `/admin/drop`, `/admin/ban`, `/admin/close` |
| how it ran | systemd **user** unit `kevin-chat-server` on the Precision, `cloudflared tunnel run kevin-chat`, logs via `journalctl --user` | systemd user units `geforce2llm-public` and `geforce2llm-tunnel` (`interface/host/deploy/`); the loop by hand, since it needs the card |
| off-board observer | load dashboard on a Cloudflare Worker (`dash.mikeayles.com`) so it stays up when the board doesn't | the widget's offline state; `/live.jpg` and `/api/*` failing cleanly when the rig is off |

### The video, and why the widget polls JPEGs

Home upload is the scarce resource. An MJPEG stream per viewer would cost every visitor ~100 KB/s of uplink. So:
- **`/live.jpg`** is the newest capture frame scaled to 960×540, refreshed twice a second from capture_server, sent
  with `Cache-Control: public, max-age=1`. The widget asks for `/live.jpg?t=<unix second>`, so everyone loading in
  the same second from the same Cloudflare PoP shares one origin fetch. Origin load is about one request per
  second per PoP, whatever the crowd.
- **`/live.mjpg`** exists for a handful of direct viewers (capped at 20).
- **YouTube** carries the smooth, full-rate picture to a crowd for free (section C). The widget can show it
  instead of the frames when a video id is passed (`<GeForceChat youtube="VIDEO_ID" />`).
- When capture_server's frame counter stops moving for 10 s (`--stale`), the video counts as offline:
  `/live.jpg` answers 503 with a small "powered off" card, and the widget shows its offline state.
- When the loop has neither posted nor polled for 90 s (`--loop-timeout`), the model counts as offline and
  `POST /api/ask` answers "the GeForce isn't taking questions right now".

## Test it without hardware

```
cd interface
.venv/bin/python host/public_server.py --port 18095 --private-port 18096 --upstream http://127.0.0.1:18097
.venv/bin/python host/fake_feed.py --port 18097 --server http://127.0.0.1:18096
# open http://127.0.0.1:18095/  (ask from the page) and http://127.0.0.1:18096/obs
curl -s -X POST 127.0.0.1:18095/api/ask -H 'Origin: http://localhost:4321' -H 'Content-Type: application/json' \
     -d '{"q":"Why is the sky blue?","name":"me"}'
curl -s 127.0.0.1:18096/admin
```

`fake_feed.py` is a fake capture_server (a moving noise picture) plus a fake chat loop that takes questions from
the queue exactly as `mz_loop.py --queue` does. The blog widget can be pointed at it from `npm run dev` with
`<GeForceChat api="http://127.0.0.1:18095" />`.

Tested this way on 2026-12-07: queue order and attribution ("asked by"), one question per visitor, cooldown,
link and word filters, special tokens stripped, the ban after three filtered questions, the Origin check and CORS
preflight, private routes 404 on the public port, `/live.jpg` 960×540 with the cache header, SSE snapshot then
live events, MJPEG, and the offline states (503 frame, questions refused) with no upstream.

## A. Run it locally (every session with the card)

1. Power up and POST the rig as usual; start `capture_server.py` (port 8090, owns `/dev/video5`).
2. `systemctl --user start geforce2llm-public` (or run `host/public_server.py` by hand).
3. Start the loop against the private port:
   ```
   .venv/bin/python host/mz_loop.py --server http://127.0.0.1:8096 --queue --temperature 0.7
   ```
   (`--model q12` for our own Q&A model once it answers well on the card.)
4. Check: `curl -s 127.0.0.1:8095/api/state | python3 -m json.tool` shows `model_ok` and `video_ok` true.

## B. The tunnel: geforce.mikeayles.com (you)

mikeayles.com is already on Cloudflare. Use a dedicated config file: on this machine `~/.cloudflared/config.yml`
still holds kev-gpt's `chat.mikeayles.com -> http://127.0.0.1:8090` ingress, and 8090 here is capture_server.py.
A stray `cloudflared tunnel run` with the default config would expose it. (Its credentials path is a Windows one,
so it cannot run as it stands; worth deleting or renaming anyway.)

```bash
# 1. log in (opens a browser; pick the mikeayles.com zone). Skip if ~/.cloudflared/cert.pem is current.
cloudflared tunnel login

# 2. create the tunnel; it prints the tunnel id and writes ~/.cloudflared/<TUNNEL_ID>.json
cloudflared tunnel create geforce2llm
mkdir -p ~/.config/geforce2llm
mv ~/.cloudflared/<TUNNEL_ID>.json ~/.config/geforce2llm/
chmod 600 ~/.config/geforce2llm/<TUNNEL_ID>.json

# 3. config: only the public port
cp interface/host/deploy/cloudflared.example.yml ~/.config/geforce2llm/cloudflared.yml
#    edit: tunnel id, credentials-file path

# 4. DNS: the proxied CNAME geforce -> <TUNNEL_ID>.cfargotunnel.com
cloudflared tunnel route dns geforce2llm geforce.mikeayles.com
cf dns records list --zone mikeayles.com --name geforce.mikeayles.com     # check it is there and proxied

# 5. check the ingress before running
cloudflared tunnel --config ~/.config/geforce2llm/cloudflared.yml ingress validate
cloudflared tunnel --config ~/.config/geforce2llm/cloudflared.yml ingress rule https://geforce.mikeayles.com/

# 6. services
cp interface/host/deploy/geforce2llm-public.service interface/host/deploy/geforce2llm-tunnel.service \
   ~/.config/systemd/user/
systemctl --user daemon-reload
systemctl --user enable --now geforce2llm-public geforce2llm-tunnel
journalctl --user -u geforce2llm-tunnel -f        # "Registered tunnel connection" x4

# 7. from outside
curl -s https://geforce.mikeayles.com/healthz
curl -sI "https://geforce.mikeayles.com/live.jpg?t=$(date +%s)" | grep -i -E "cf-cache-status|cache-control"
curl -s -o /dev/null -w "%{http_code}\n" https://geforce.mikeayles.com/queue/next     # must be 404
curl -s -o /dev/null -w "%{http_code}\n" https://geforce.mikeayles.com/key?d=27      # must be 404
```

Run the second `curl -I` twice in the same second: the second should say `cf-cache-status: HIT`. If it is always
`MISS` or `DYNAMIC`, add a Cache Rule for `geforce.mikeayles.com/live.jpg` ("eligible for cache", respect origin
TTL) in the dashboard (Caching > Cache Rules).

Optional, in the dashboard (Security > WAF > Rate limiting rules): one rule on `geforce.mikeayles.com/api/ask`,
e.g. 5 requests per 10 s per IP, block for 60 s. The server already limits per visitor; this keeps scripted
floods off the uplink. `cf cli search "rate limit"` finds the API route if you prefer the `cf` CLI.

SSE through the tunnel: Cloudflare streams `text/event-stream` unbuffered. The server sends a keepalive comment
every 15 s, well inside Cloudflare's 100 s idle timeout.

## C. OBS to YouTube (you)

OBS is not installed on this machine yet (`sudo dnf install obs-studio`, or the Flathub build). The
`OBS Virtual Camera` v4l2loopback device already exists at `/dev/video0`.

### Sharing the capture card

The MS2130 (`/dev/video5`) is owned by capture_server.py's ffmpeg. A V4L2 device can have one reader, and opening
it again makes the card restart its HDMI link (the ~3 s of black grab.py waits out). So OBS must not open
`/dev/video5`. Three ways, best first:

1. **Browser source, the scene page** (simplest): Sources > + > Browser, URL `http://127.0.0.1:8096/obs`, width 1920,
   height 1080. It is the capture (capture_server's `/stream`, full rate) squeezed back to 4:3 on the left and the
   live chat, queue and call to action on the right. One source, no extra processes.
2. **Media source + overlay**: Sources > + > Media Source, untick "Local file", Input
   `http://127.0.0.1:8090/stream`, Input Format `mpjpeg`, tick "Restart playback when source becomes active".
   Then a Browser source `http://127.0.0.1:8096/overlay` at 1920×1080 above it: transparent, with the chat box in
   the bottom right. Gives you OBS's own transforms and crops on the video.
3. **v4l2loopback**: a second loopback device fed from capture_server's stream, which OBS opens as a camera:
   ```bash
   sudo modprobe -r v4l2loopback
   sudo modprobe v4l2loopback devices=2 video_nr=0,10 card_label="OBS Virtual Camera","GeForce" exclusive_caps=1,1
   ffmpeg -f mpjpeg -i http://127.0.0.1:8090/stream -vf format=yuv420p -f v4l2 /dev/video10
   ```
   Only worth it if something other than OBS also needs a camera device.

The capture is 1920×1080, but the card's 1600×1200 picture is stretched into it (columns ×1.2271, the right ~36
are cropped; see capture_server.py `--map`). The `/obs` page draws it at 1440×1080, which restores 4:3. In OBS's
own transform, set the media source to 1440×1080 for the same.

### Scenes

- **Memory view** (the default): the 1600×1200 working-set scanout (VBE 4145h, pitch 1664) at 1440×1080, chat on
  the right. Turn on capture_server's memory-map overlay in a separate Browser source
  (`http://127.0.0.1:8090/` cropped to the video) if you want the region labels.
- **Doom**: the same video source full screen, no chat (Doom runs on the Teensy's own firmware, so the LLM loop is
  off).
- **Bench camera** (optional): a webcam on the rig, in a corner.
- **Offline / BRB**: a still and "the card is powered off", switched to before cutting power.

### Stream settings

- Settings > Stream: Service YouTube - RTMPS, "Use Stream Key", paste the key from YouTube Studio > Go live > Stream.
- Settings > Output: x264 (or VAAPI on the Intel GPU), 1920×1080, 30 fps, CBR 4500 kbps, keyframe interval 2 s.
  The picture is mostly static between tokens and grainy within them; 4.5 Mbps is plenty. Check the uplink with a
  speed test first: you need about 6 Mbps of upload headroom, plus the tunnel's traffic.
- YouTube Studio: latency **Ultra low** (2 to 5 s behind; no DVR). Normal latency is 15 to 30 s.
- Title, description with the blog link; category Science & Technology. Leave "Auto-start"/"Auto-stop" on so the
  same stream key gives a live page whenever OBS starts streaming.

### Latency, end to end

| path | delay behind the card |
|---|---|
| capture_server page (local) | ~0.1 s |
| transcript over SSE (widget, OBS overlay) | well under a second |
| `/live.jpg` in the widget | 1 to 2 s (0.5 s refresh + up to 1 s edge cache + 1 s poll) |
| YouTube, ultra low latency | 2 to 5 s |
| YouTube, normal latency | 15 to 30 s |

So in the blog widget the 1 fps frames are the default, because they stay in step with the streaming text; the
YouTube player is the "smooth video" option and runs a few seconds behind the words. On the YouTube page itself
the chat is drawn into the video by OBS, so text and picture are always in step there.

### The embed for the post

Once the channel has a live stream, the post can embed the channel's current live video (this URL follows the
channel to whatever stream is live, so it survives restarts with a new video id):

```html
<iframe width="100%" style="aspect-ratio:16/9;border:0"
  src="https://www.youtube-nocookie.com/embed/live_stream?channel=CHANNEL_ID&autoplay=1&mute=1"
  title="GeForce2 MX live" allow="autoplay; encrypted-media; picture-in-picture" allowfullscreen></iframe>
```

Or a fixed video: `https://www.youtube-nocookie.com/embed/VIDEO_ID?autoplay=1&mute=1`, which is what
`<GeForceChat youtube="VIDEO_ID" />` uses. Embedding must be allowed on the stream (YouTube Studio > stream
settings > "Allow embedding").

## D. The blog widget

`src/components/blog/GeForceChat.jsx` in the blog repo, used in the main post as:

```mdx
import GeForceChat from '@/components/blog/GeForceChat';

<GeForceChat client:visible />
<GeForceChat client:visible youtube="VIDEO_ID" />      {/* adds a "video (delayed)" toggle */}
```

It talks to `https://geforce.mikeayles.com` (the `API` constant; change it if the hostname changes). Offline,
which is most of the time, it shows "the GeForce is powered off right now", disables the ask box and keeps
retrying every 8 to 10 s. The tunnel and public_server.py can stay up permanently: with the rig off they serve
the offline state.

## E. Running it for real

- **Before**: `curl https://geforce.mikeayles.com/api/state` from your phone on mobile data. Ask one question from
  the blog page with dev tools open (no CORS errors).
- **During**: `curl -s 127.0.0.1:8096/admin` shows the queue with hashed visitor keys, counters, bans.
  `curl -X POST '127.0.0.1:8096/admin/drop?id=N'`, `.../admin/ban?key=HASH&hours=24`, `.../admin/close` (stop
  taking questions, the loop falls back to its own list), `.../admin/open`, `.../admin/clear`.
  `journalctl --user -u geforce2llm-public -f` logs every accepted question with its visitor hash.
- **After**: switch OBS to the BRB scene, stop the loop, power down. Leave the public server and tunnel up; the
  widget goes to its offline state by itself within ~10 s (video) and 90 s (questions).
- **Known gaps**: a question taken from the queue is lost if the loop dies mid-answer. The filter is a short word
  list, not moderation: the queue shows questions before they are answered, so watch `/admin` while it is busy.
  The model is a 32M-parameter toy and will say wrong things with confidence; the page says so.
