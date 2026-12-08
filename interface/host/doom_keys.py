#!/usr/bin/env python3
"""Play the Teensy's Doom (teensy/src/doom) from this PC's keyboard, over USB serial.

  doom_keys.py                     keys typed in this terminal (raw mode)
  doom_keys.py --send G            one firmware command, then its output for 2 s: G renderer, F present mode,
                                   X n GPU debug bits, S @STAT on/off, V resend the screen, B reboot
  doom_keys.py --evdev [DEVICE]    a keyboard read through Linux evdev instead: real key up/down events, any number
                                   of keys held together (needs python-evdev and read access to /dev/input/event*;
                                   the terminal still takes Ctrl-C). Without DEVICE, the first device that looks like
                                   a keyboard. --grab keeps its keys from reaching other programs.

Keys (terminal mode): arrows move and turn, f or Ctrl-F fire, space or e use, , and . strafe, Enter, Esc, Tab (map),
y/n, 1-7 weapons, - and = view size, F1-F12. Ctrl-V makes the firmware send the whole screen again (after
doom_mode.py), Ctrl-T toggles its @STAT line, Ctrl-B reboots the Teensy, Ctrl-C quits. With the doomgpu firmware,
Ctrl-G switches between the GeForce's 3D engine and the software renderer, Ctrl-P cycles how GPU frames are shown
(page flip, copy on the card, draw into the visible buffer). These control keys also work in evdev mode, typed in
the terminal. In evdev mode the keys are Doom's own: Ctrl fire, Space use, Alt strafe, Shift run.

A terminal reports key presses only, never releases, and repeats a held key only after a delay (typically 0.25 to
0.6 s): so the first press of a key is held for --first seconds, and while it repeats, until --repeat seconds
after the last repeat. Holding two keys at once mostly does not work in a terminal (it repeats only the last one):
use --evdev for real play.

Lines the firmware prints (Doom's console, "@STAT ..." once every 5 s) are shown as they come.

Protocol: 0xA5 'D' key / 0xA5 'U' key, key a Doom key code (doomkeys.h); 0xA5 'V' / 'S' / 'B' / 'G' / 'F' as above.
"""
import argparse
import os
import select
import sys
import termios
import threading
import time
import tty
from pathlib import Path

import serial

sys.path.insert(0, str(Path(__file__).resolve().parent))
from teensy import find_port  # noqa: E402

# doomkeys.h
KEY_RIGHTARROW, KEY_LEFTARROW, KEY_UPARROW, KEY_DOWNARROW = 0xAE, 0xAC, 0xAD, 0xAF
KEY_STRAFE_L, KEY_STRAFE_R, KEY_USE, KEY_FIRE = 0xA0, 0xA1, 0xA2, 0xA3
KEY_ESCAPE, KEY_ENTER, KEY_TAB, KEY_BACKSPACE = 27, 13, 9, 0x7F
KEY_F = [0x80 + 0x3B + i for i in range(10)] + [0x80 + 0x57, 0x80 + 0x58]   # F1..F12
KEY_RSHIFT, KEY_RALT, KEY_PAUSE = 0x80 + 0x36, 0x80 + 0x38, 0xFF
KEY_MINUS, KEY_EQUALS = 0x2D, 0x3D

# terminal input -> Doom key
ESCAPES = {
    b"\x1b[A": KEY_UPARROW, b"\x1b[B": KEY_DOWNARROW, b"\x1b[C": KEY_RIGHTARROW, b"\x1b[D": KEY_LEFTARROW,
    b"\x1bOA": KEY_UPARROW, b"\x1bOB": KEY_DOWNARROW, b"\x1bOC": KEY_RIGHTARROW, b"\x1bOD": KEY_LEFTARROW,
    b"\x1bOP": KEY_F[0], b"\x1bOQ": KEY_F[1], b"\x1bOR": KEY_F[2], b"\x1bOS": KEY_F[3],
    b"\x1b[11~": KEY_F[0], b"\x1b[12~": KEY_F[1], b"\x1b[13~": KEY_F[2], b"\x1b[14~": KEY_F[3],
    b"\x1b[15~": KEY_F[4], b"\x1b[17~": KEY_F[5], b"\x1b[18~": KEY_F[6], b"\x1b[19~": KEY_F[7],
    b"\x1b[20~": KEY_F[8], b"\x1b[21~": KEY_F[9], b"\x1b[23~": KEY_F[10], b"\x1b[24~": KEY_F[11],
}
SINGLE = {
    b"\r": KEY_ENTER, b"\n": KEY_ENTER, b"\t": KEY_TAB, b"\x7f": KEY_BACKSPACE, b"\x08": KEY_BACKSPACE,
    b"\x1b": KEY_ESCAPE, b" ": KEY_USE, b"e": KEY_USE, b"f": KEY_FIRE, b"\x06": KEY_FIRE,
    b",": KEY_STRAFE_L, b".": KEY_STRAFE_R, b"p": KEY_PAUSE,
}
CTRL_QUIT = b"\x03"
# control keys sent as firmware commands (0xA5 and the letter): Ctrl-V resend the screen, Ctrl-T @STAT on/off,
# Ctrl-B reboot, Ctrl-G GeForce 3D engine / software renderer, Ctrl-P how GPU frames are presented (flip/copy/direct)
CTRL_CMDS = {b"\x16": b"V", b"\x14": b"S", b"\x02": b"B", b"\x07": b"G", b"\x10": b"F"}


class Link:
    def __init__(self, port):
        self.s = serial.Serial(port, timeout=0.05)
        self.lock = threading.Lock()
        self.down = set()

    def send(self, data):
        with self.lock:
            self.s.write(data)

    def key(self, k, pressed):
        if pressed:
            self.down.add(k)
        else:
            self.down.discard(k)
        self.send(bytes([0xA5, ord("D" if pressed else "U"), k]))

    def release_all(self):
        for k in list(self.down):
            self.key(k, False)


def reader(link, stop):
    """Firmware output to the terminal (\\r\\n: the terminal is in raw mode)."""
    while not stop.is_set():
        try:
            data = link.s.read(4096)
        except serial.SerialException:
            print("\r\nserial port closed\r")
            stop.set()
            return
        if data:
            sys.stdout.write(data.decode(errors="replace").replace("\r", "").replace("\n", "\r\n"))
            sys.stdout.flush()


def terminal_loop(link, first, repeat, stop):
    fd = sys.stdin.fileno()
    held = {}                       # Doom key -> release time
    pending = b""
    while not stop.is_set():
        now = time.monotonic()
        for k, t in list(held.items()):
            if now >= t:
                del held[k]
                link.key(k, False)
        timeout = min([t - now for t in held.values()] + [0.05])
        r, _, _ = select.select([fd], [], [], max(timeout, 0.005))
        if r:
            pending += os.read(fd, 64)
        elif pending == b"\x1b":
            pending = b""
            events = [KEY_ESCAPE]   # a lone Esc: no sequence followed
            pending_keys(link, held, events, first, repeat)
            continue
        events = []
        while pending:
            c = pending[:1]
            if c == CTRL_QUIT:
                stop.set()
                return
            if c in CTRL_CMDS:
                link.send(b"\xA5" + CTRL_CMDS[c])
                pending = pending[1:]
                continue
            if c == b"\x1b":
                if len(pending) == 1:
                    break           # wait a moment for the rest of an escape sequence
                for seq, k in ESCAPES.items():
                    if pending.startswith(seq):
                        events.append(k)
                        pending = pending[len(seq):]
                        break
                else:
                    if pending[1:2] in (b"[", b"O"):
                        # unknown sequence: skip to its final byte
                        i = 2
                        while i < len(pending) and not (0x40 <= pending[i] <= 0x7E):
                            i += 1
                        if i >= len(pending):
                            break
                        pending = pending[i + 1:]
                    else:
                        events.append(KEY_ESCAPE)
                        pending = pending[1:]
                continue
            pending = pending[1:]
            if c in SINGLE:
                events.append(SINGLE[c])
            elif b"a" <= c <= b"z" or b"0" <= c <= b"9" or c in b"-=[];'`/\\":
                events.append(c[0])
            elif b"A" <= c <= b"Z":
                events.append(c.lower()[0])
        pending_keys(link, held, events, first, repeat)


def pending_keys(link, held, events, first, repeat):
    now = time.monotonic()
    for k in events:
        if k in held:
            held[k] = now + repeat      # auto-repeat: still held
        else:
            held[k] = now + first
            link.key(k, True)


def evdev_loop(link, device, grab, stop):
    try:
        import evdev
        from evdev import ecodes as e
    except ImportError:
        sys.exit("--evdev needs python-evdev (pip install evdev)")
    if device:
        dev = evdev.InputDevice(device)
    else:
        dev = None
        for path in evdev.list_devices():
            d = evdev.InputDevice(path)
            keys = d.capabilities().get(e.EV_KEY, [])
            if e.KEY_A in keys and e.KEY_SPACE in keys and e.KEY_LEFTCTRL in keys:
                dev = d
                break
        if not dev:
            sys.exit("no keyboard among /dev/input/event* (or no permission: add yourself to the input group)")
    print(f"evdev: {dev.path} ({dev.name}){' grabbed' if grab else ''}\r")
    m = {e.KEY_UP: KEY_UPARROW, e.KEY_DOWN: KEY_DOWNARROW, e.KEY_LEFT: KEY_LEFTARROW, e.KEY_RIGHT: KEY_RIGHTARROW,
         e.KEY_LEFTCTRL: KEY_FIRE, e.KEY_RIGHTCTRL: KEY_FIRE, e.KEY_SPACE: KEY_USE, e.KEY_LEFTALT: KEY_RALT,
         e.KEY_RIGHTALT: KEY_RALT, e.KEY_LEFTSHIFT: KEY_RSHIFT, e.KEY_RIGHTSHIFT: KEY_RSHIFT, e.KEY_ESC: KEY_ESCAPE,
         e.KEY_ENTER: KEY_ENTER, e.KEY_TAB: KEY_TAB, e.KEY_BACKSPACE: KEY_BACKSPACE, e.KEY_MINUS: KEY_MINUS,
         e.KEY_EQUAL: KEY_EQUALS, e.KEY_COMMA: ord(","), e.KEY_DOT: ord("."), e.KEY_PAUSE: KEY_PAUSE}
    for i, c in enumerate("abcdefghijklmnopqrstuvwxyz"):
        m[getattr(e, "KEY_" + c.upper())] = ord(c)
    for i in range(10):
        m[getattr(e, f"KEY_{i}")] = ord(str(i))
    for i in range(12):
        m[getattr(e, f"KEY_F{i + 1}")] = KEY_F[i]
    if grab:
        dev.grab()
    try:
        while not stop.is_set():
            r, _, _ = select.select([dev.fd], [], [], 0.1)
            if not r:
                continue
            for ev in dev.read():
                if ev.type == e.EV_KEY and ev.code in m and ev.value in (0, 1):
                    link.key(m[ev.code], ev.value == 1)
    finally:
        if grab:
            dev.ungrab()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", help="serial port (default: the Teensy, USB 16C0:0483)")
    ap.add_argument("--first", type=float, default=0.55, help="hold time of a first press, s (default 0.55)")
    ap.add_argument("--repeat", type=float, default=0.12, help="hold time after an auto-repeat, s (default 0.12)")
    ap.add_argument("--evdev", nargs="?", const="", metavar="DEVICE", help="read a keyboard through evdev")
    ap.add_argument("--grab", action="store_true", help="with --evdev: take the keyboard for ourselves")
    ap.add_argument("--send", nargs="+", metavar=("CMD", "BYTE"),
                    help="send one command (0xA5, the letter CMD, then BYTE if given, e.g. --send G, --send X 128), "
                         "show the firmware's output for --listen seconds and quit")
    ap.add_argument("--listen", type=float, default=2.0, help="with --send: seconds of output to show (default 2)")
    a = ap.parse_args()
    port = a.port or find_port()
    if not port:
        sys.exit("Teensy not found (USB 16C0:0483): is it plugged in and running the Doom firmware?")
    link = Link(port)
    if a.send:
        cmd = b"\xA5" + a.send[0].encode()[:1] + bytes(int(x, 0) & 0xFF for x in a.send[1:2])
        link.send(cmd)
        t_end = time.monotonic() + a.listen
        while time.monotonic() < t_end:
            data = link.s.read(4096)
            if data:
                sys.stdout.write(data.decode(errors="replace").replace("\r", ""))
                sys.stdout.flush()
        link.s.close()
        return
    stop = threading.Event()
    fd = sys.stdin.fileno()
    old = termios.tcgetattr(fd)
    th = threading.Thread(target=reader, args=(link, stop), daemon=True)
    try:
        tty.setraw(fd)
        print(f"doom_keys: {port}. Ctrl-C quits.\r")
        th.start()
        if a.evdev is not None:
            ev = threading.Thread(target=evdev_loop, args=(link, a.evdev or None, a.grab, stop), daemon=True)
            ev.start()
            while not stop.is_set():                # the terminal only for Ctrl-C
                r, _, _ = select.select([fd], [], [], 0.1)
                if r:
                    for c in os.read(fd, 64):
                        c = bytes([c])
                        if c == CTRL_QUIT:
                            stop.set()
                        elif c in CTRL_CMDS:
                            link.send(b"\xA5" + CTRL_CMDS[c])
        else:
            terminal_loop(link, a.first, a.repeat, stop)
    finally:
        stop.set()
        link.release_all()
        termios.tcsetattr(fd, termios.TCSADRAIN, old)
        link.s.close()
        print()


if __name__ == "__main__":
    main()
