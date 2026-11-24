"""Minimal S-expression reader for KiCad files (v5 through v10).

Returns nested Python lists; atoms are str. Quoted strings are unquoted.
"""
import math
import re

_TOKEN = re.compile(r'\s*(?:(\()|(\))|"((?:[^"\\]|\\.)*)"|([^\s()"]+))')


def parse(text):
    stack, cur = [], []
    pos, n = 0, len(text)
    while pos < n:
        m = _TOKEN.match(text, pos)
        if not m:
            if text[pos:].strip() == "":
                break
            raise ValueError(f"parse error at {pos}: {text[pos:pos+40]!r}")
        pos = m.end()
        if m.group(1):
            stack.append(cur)
            cur = []
        elif m.group(2):
            done = cur
            cur = stack.pop()
            cur.append(done)
        elif m.group(3) is not None:
            cur.append(m.group(3).encode().decode("unicode_escape") if "\\" in m.group(3) else m.group(3))
        else:
            cur.append(m.group(4))
    assert not stack, "unbalanced parentheses"
    return cur[0]


def load(path):
    with open(path, encoding="utf-8") as f:
        return parse(f.read())


def children(node, tag):
    return [c for c in node if isinstance(c, list) and c and c[0] == tag]


def child(node, tag):
    c = children(node, tag)
    return c[0] if c else None


def at(node):
    """(x, y, rot) from an (at x y [rot]) child."""
    a = child(node, "at")
    if a is None:
        return 0.0, 0.0, 0.0
    x, y = float(a[1]), float(a[2])
    rot = float(a[3]) if len(a) > 3 and _isnum(a[3]) else 0.0
    return x, y, rot


def _isnum(s):
    try:
        float(s)
        return True
    except (TypeError, ValueError):
        return False


def fp_to_board(fx, fy, frot, px, py):
    """KiCad: pad (px,py) in footprint frame -> board coords. Y down, rot CCW on screen."""
    r = math.radians(frot)
    # KiCad rotates by -angle in Y-down coordinates
    bx = fx + px * math.cos(r) + py * math.sin(r)
    by = fy - px * math.sin(r) + py * math.cos(r)
    return bx, by
