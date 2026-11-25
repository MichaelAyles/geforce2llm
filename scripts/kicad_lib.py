"""Read KiCad symbol libraries: raw symbol text (with `extends` flattened) and pin geometry.

Raw text is kept verbatim so that re-embedding it in a schematic never mangles KiCad's token
quoting. Pin positions are in symbol coordinates (mm, +y up); `at` is the connection point.
"""
import pathlib
import re

from sexpr import parse, children, child

SYSLIB = pathlib.Path("/usr/share/kicad/symbols")
PROJLIB = pathlib.Path(__file__).resolve().parents[1] / "kicad" / "lib"


def _spans(text, start=0, end=None):
    """Yield (s, e) spans of the direct child lists of the list starting at `start`."""
    end = len(text) if end is None else end
    i, depth, s0, in_str = start, 0, None, False
    while i < end:
        c = text[i]
        if in_str:
            if c == "\\":
                i += 2
                continue
            if c == '"':
                in_str = False
        elif c == '"':
            in_str = True
        elif c == "(":
            depth += 1
            if depth == 2:
                s0 = i
        elif c == ")":
            if depth == 2:
                yield s0, i + 1
            depth -= 1
            if depth == 0:
                return
        i += 1


_cache = {}


def _lib_symbols(path):
    if path not in _cache:
        text = pathlib.Path(path).read_text(encoding="utf-8")
        syms = {}
        for s, e in _spans(text, 0):
            m = re.match(r'\(symbol\s+"((?:[^"\\]|\\.)*)"', text[s:e])
            if m:
                syms[m.group(1)] = text[s:e]
        _cache[path] = syms
    return _cache[path]


def _libpath(lib):
    p = PROJLIB / f"{lib}.kicad_sym"
    return p if p.exists() else SYSLIB / f"{lib}.kicad_sym"


def raw_symbol(lib_id):
    """Return the symbol text renamed to lib_id ("Lib:Name"), with `extends` flattened."""
    lib, name = lib_id.split(":", 1)
    syms = _lib_symbols(_libpath(lib))
    raw = syms[name]
    m = re.search(r'\(extends\s+"([^"]+)"\)', raw)
    if m:
        parent = m.group(1)
        praw = syms[parent]
        if re.search(r'\(extends\s+"', praw):
            raise ValueError(f"nested extends in {lib_id}")
        # child properties replace the parent's; parent graphics/pins are kept, units renamed
        child_props = [raw[s:e] for s, e in _spans(raw, 0) if raw[s:e].startswith("(property")]
        pbody = []
        for s, e in _spans(praw, 0):
            t = praw[s:e]
            if t.startswith("(property"):
                continue
            t = re.sub(r'^\(symbol\s+"' + re.escape(parent) + r'_(\d+)_(\d+)"', f'(symbol "{name}_\\1_\\2"', t)
            pbody.append(t)
        head_extra = [raw[s:e] for s, e in _spans(raw, 0)
                      if not raw[s:e].startswith(("(property", "(extends", "(symbol"))]
        praw_head = [praw[s:e] for s, e in _spans(praw, 0)
                     if praw[s:e].startswith(("(pin_names", "(pin_numbers", "(exclude_from_sim", "(in_bom", "(on_board"))]
        keep = [t for t in head_extra if not t.startswith(tuple(x.split()[0] for x in praw_head))]
        body = praw_head + keep + child_props + [t for t in pbody if not t.startswith(
            ("(pin_names", "(pin_numbers", "(exclude_from_sim", "(in_bom", "(on_board"))]
        raw = f'(symbol "{name}"\n' + "\n".join(body) + "\n)"
    # rename top-level symbol to the lib_id; sub-units keep the bare name (KiCad convention)
    raw = re.sub(r'^\(symbol\s+"' + re.escape(name) + '"', f'(symbol "{lib_id}"', raw, count=1)
    return raw


def pins(lib_id):
    """[{number, name, type, unit, x, y, angle}] ; unit 0 = common to all units."""
    raw = raw_symbol(lib_id)
    tree = parse(raw)
    out = []
    for sub in children(tree, "symbol"):
        m = re.match(r".*_(\d+)_(\d+)$", sub[1])
        unit = int(m.group(1)) if m else 0
        for p in children(sub, "pin"):
            a = child(p, "at")
            out.append(dict(number=child(p, "number")[1], name=child(p, "name")[1], type=p[1], unit=unit,
                            x=float(a[1]), y=float(a[2]), angle=float(a[3]) if len(a) > 3 else 0.0,
                            hidden=any(isinstance(c, str) and c == "hide" for c in p) or
                            any(isinstance(c, list) and c[:2] == ["hide", "yes"] for c in p)))
    return out


def unit_count(lib_id):
    return max([p["unit"] for p in pins(lib_id)] + [1])
