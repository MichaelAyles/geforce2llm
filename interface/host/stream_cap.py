#!/usr/bin/env python3
"""Hard monthly cap on Cloudflare Stream delivery for the live video.

Cloudflare has no spending cap for Stream, only alerts, so this enforces one. Every few minutes it reads the
account's minutes viewed so far this month (GraphQL Analytics, streamMinutesViewedAdaptiveGroups, which counts
WebRTC/WHEP playback too) and, once they reach --limit, disables the live inputs (nobody can watch, so nothing more
is delivered) and stops the local publisher services. In a new month, with minutes back under the limit, it
re-enables the inputs and starts the publishers again, but only if it was the one that stopped them.

  stream_cap.py --account <id> --inputs <uid>,<uid> --limit 5000 --services gf2-whip-raw,gf2-whip-overlay

The API token (Stream: Edit, Account Analytics: Read) is read from ~/.config/geforce2llm/cf-api.token; without
it this only logs that it is waiting. Analytics lag a few minutes, so the stop can overshoot by a few minutes of
viewing; keep the limit a little under what you are willing to pay for.
"""
import argparse
import datetime as dt
import json
import os
import subprocess
import time
import urllib.request

API = "https://api.cloudflare.com/client/v4"
QUERY = """query($a: String!, $s: Date!, $e: Date!) { viewer { accounts(filter: {accountTag: $a}) {
  streamMinutesViewedAdaptiveGroups(limit: 1000, filter: {date_geq: $s, date_leq: $e}) { sum { minutesViewed } } } } }"""


def call(token, method, path, body=None):
    req = urllib.request.Request(API + path, method=method, data=json.dumps(body).encode() if body else None,
                                 headers={"Authorization": f"Bearer {token}", "Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=30) as r:
        return json.load(r)


def minutes_this_month(token, account):
    today = dt.datetime.now(dt.timezone.utc).date()
    start = today.replace(day=1)
    r = call(token, "POST", "/graphql", {"query": QUERY, "variables": {"a": account, "s": str(start), "e": str(today)}})
    if r.get("errors"):
        raise RuntimeError(r["errors"])
    groups = r["data"]["viewer"]["accounts"][0]["streamMinutesViewedAdaptiveGroups"]
    return sum(g["sum"]["minutesViewed"] for g in groups)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--account", required=True)
    ap.add_argument("--inputs", required=True, help="comma-separated live input uids")
    ap.add_argument("--limit", type=int, default=5000, help="minutes viewed per calendar month (UTC)")
    ap.add_argument("--services", default="", help="comma-separated systemd --user units to stop/start")
    ap.add_argument("--every", type=int, default=300, help="seconds between checks")
    ap.add_argument("--token-file", default="~/.config/geforce2llm/cf-api.token")
    ap.add_argument("--state", default="~/.config/geforce2llm/stream_cap.json")
    a = ap.parse_args()
    inputs = [u for u in a.inputs.split(",") if u]
    services = [s for s in a.services.split(",") if s]
    state_path = os.path.expanduser(a.state)

    def load_state():
        try:
            return json.load(open(state_path))
        except (OSError, ValueError):
            return {"stopped": False}

    def save_state(s):
        with open(state_path, "w") as f:
            json.dump(s, f)

    while True:
        try:
            tf = os.path.expanduser(a.token_file)
            if not os.path.exists(tf):
                print(f"no token at {tf}; waiting", flush=True)
            else:
                token = open(tf).read().strip()
                used = minutes_this_month(token, a.account)
                st = load_state()
                print(f"{used} of {a.limit} minutes viewed this month; stopped by cap: {st['stopped']}", flush=True)
                if used >= a.limit and not st["stopped"]:
                    for u in inputs:
                        call(token, "POST", f"/accounts/{a.account}/stream/live_inputs/{u}/disable")
                    for s in services:
                        subprocess.run(["systemctl", "--user", "stop", s])
                    save_state({"stopped": True, "at": time.time(), "minutes": used})
                    print(f"CAP REACHED: disabled {len(inputs)} live inputs, stopped {services}", flush=True)
                elif used < a.limit and st["stopped"]:
                    for u in inputs:
                        call(token, "POST", f"/accounts/{a.account}/stream/live_inputs/{u}/enable")
                    for s in services:
                        subprocess.run(["systemctl", "--user", "start", s])
                    save_state({"stopped": False})
                    print("under the cap again (new month): re-enabled inputs and publishers", flush=True)
        except Exception as e:
            print("check failed:", e, flush=True)
        time.sleep(a.every)


if __name__ == "__main__":
    main()
