"""Draw descriptions: what one 3D-engine pass of the NV11 does, in the card's own register encoding.

A Pass is a render target, up to two textures, the complete register-combiner programme as the raw method words
(RC_IN_ALPHA/RGB, RC_COLOR, RC_OUT_ALPHA/RGB, RC_FINAL0/1), blending, colour mask, alpha test, and a list of quads
with per-vertex texture coordinates. Both backends consume exactly this:

  simcard.SimCard   decodes the raw words and executes them per pixel (bit-exact combiner model)
  nv11card.Nv11Card emits them as celsius methods into the pushbuffer

so the words the card will see are the words the simulator verified.

Conventions
  * Bytes: a vector element k is byte k of its surface. An A8R8G8B8 texel/pixel holds bytes 4j..4j+3 in the
    channels B, G, R, A (little-endian memory order), so channel index c in this code = byte c = (B, G, R, A)[c].
  * Texture coordinates are given in texel units as an affine map of the pixel position (pixel centres at
    x + 0.5); POT formats (INDEX8) are normalised by the backend that emits them.
  * Any numeric field may be a Slot: a value that depends on the token (embedding row, position). The resident
    command stream patches exactly those dwords per token.
"""
from dataclasses import dataclass, field, replace
from typing import Optional, Tuple, List
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import nv11  # noqa: E402

# ---------------------------------------------------------------------------------------------------------------
# combiner inputs

REG = dict(zero=nv11.RC_ZERO, c0=nv11.RC_CONST0, c1=nv11.RC_CONST1, fog=nv11.RC_FOG, primary=nv11.RC_PRIMARY,
           secondary=nv11.RC_SECONDARY, tex0=nv11.RC_TEX0, tex1=nv11.RC_TEX1, spare0=nv11.RC_SPARE0,
           spare1=nv11.RC_SPARE1, spare0_sec=nv11.RC_SPARE0_PLUS_SEC, ef=nv11.RC_E_TIMES_F)
REG_NAME = {v: k for k, v in REG.items()}
MAPS = dict(u=nv11.MAP_UNSIGNED_IDENTITY, inv=nv11.MAP_UNSIGNED_INVERT, ex=nv11.MAP_EXPAND_NORMAL,
            exneg=nv11.MAP_EXPAND_NEGATE, hb=nv11.MAP_HALF_BIAS_NORMAL, hbneg=nv11.MAP_HALF_BIAS_NEGATE,
            s=nv11.MAP_SIGNED_IDENTITY, sneg=nv11.MAP_SIGNED_NEGATE)
SCALE_BITS = {1: 0, 2: 1 << 16, 4: 2 << 16, 0.5: 3 << 16}
SCALE_OF = {v >> 16: k for k, v in SCALE_BITS.items()}


@dataclass(frozen=True)
class In:
    """One combiner input: register, component (alpha replicated / blue in the alpha portion), mapping."""
    reg: str = "zero"
    alpha: bool = False
    map: str = "u"

    def word(self, portion_alpha):
        use = nv11.USE_ALPHA if self.alpha else 0
        return REG[self.reg] | use | MAPS[self.map]

    def A(self):           # the same register's alpha
        return replace(self, alpha=True)

    def m(self, mapping):
        return replace(self, map=mapping)


ZERO = In("zero")
ONE = In("zero", map="inv")             # 255
NEG_ONE = In("zero", map="ex")          # 2*0 - 255 = -255
HALF = In("zero", map="hbneg")          # 128 - 0 = 128 (measured: HALF = 128 exactly)
T0, T1, S0, S1, C0, C1 = In("tex0"), In("tex1"), In("spare0"), In("spare1"), In("c0"), In("c1")


@dataclass(frozen=True)
class Portion:
    """A general-combiner portion (RGB or alpha) of one stage."""
    a: In = ZERO
    b: In = ZERO
    c: In = ZERO
    d: In = ZERO
    ab_out: str = "zero"
    cd_out: str = "zero"
    sum_out: str = "zero"
    ab_dot: bool = False
    cd_dot: bool = False
    scale: float = 1
    bias: bool = False

    def in_word(self, alpha):
        return nv11.rc_inputs(self.a.word(alpha), self.b.word(alpha), self.c.word(alpha), self.d.word(alpha))

    def out_word(self):
        w = REG[self.cd_out] | (REG[self.ab_out] << 4) | (REG[self.sum_out] << 8) | SCALE_BITS[self.scale]
        if self.cd_dot:
            w |= 0x1000
        if self.ab_dot:
            w |= 0x2000
        if self.bias:
            w |= 0x8000
        return w


def prod(a, b, out="spare0", scale=1, dot=False):
    """out = a*b"""
    return Portion(a=a, b=b, ab_out=out, scale=scale, ab_dot=dot)


def sum2(a, b, c, d, out="spare0", scale=1):
    """out = a*b + c*d (one rounding)"""
    return Portion(a=a, b=b, c=c, d=d, sum_out=out, scale=scale)


def copy_of(x, out="spare0"):
    return Portion(a=x, b=ONE, ab_out=out)


ALPHA_ONE = In("zero", alpha=True, map="inv")


@dataclass(frozen=True)
class Programme:
    """Both general stages and the final combiner. stage1 None = one general combiner.
    Final combiner default: rgb = spare0, alpha = spare0.a (FINAL0_SPARE0 / FINAL1_SPARE0_ALPHA)."""
    rgb0: Portion
    alpha0: Portion
    rgb1: Optional[Portion] = None
    alpha1: Optional[Portion] = None
    const0: int = 0
    const1: int = 0
    final0: int = nv11.FINAL0_SPARE0
    final1: int = nv11.FINAL1_SPARE0_ALPHA

    def words(self):
        """-> (RC_IN_ALPHA0, RC_IN_ALPHA1, RC_IN_RGB0, RC_IN_RGB1, RC_COLOR0, RC_COLOR1,
               RC_OUT_ALPHA0, RC_OUT_ALPHA1, RC_OUT_RGB0, RC_OUT_RGB1, RC_FINAL0, RC_FINAL1)"""
        two = self.rgb1 is not None or self.alpha1 is not None
        r1 = self.rgb1 or Portion()
        a1 = self.alpha1 or Portion()
        ia0, ia1 = self.alpha0.in_word(True), (a1.in_word(True) if two else 0)
        ic0, ic1 = self.rgb0.in_word(False), (r1.in_word(False) if two else 0)
        oa0, oa1 = self.alpha0.out_word(), (a1.out_word() if two else 0)
        oc0 = self.rgb0.out_word()
        oc1 = (r1.out_word() if two else 0) | (nv11.RC_OUT_COUNT_2 if two else nv11.RC_OUT_COUNT_1)
        return (ia0, ia1, ic0, ic1, self.const0 & 0xFFFFFFFF, self.const1 & 0xFFFFFFFF,
                oa0, oa1, oc0, oc1, self.final0, self.final1)


def final_words(a=ALPHA_ONE, b=S0, c=ZERO, d=ZERO, e=ZERO, f=ZERO, g=S0.A()):
    """RC_FINAL0/1: rgb = A*B + (1-A)*C + D, alpha = G (inputs unsigned)."""
    f0 = nv11.rc_inputs(a.word(False), b.word(False), c.word(False), d.word(False))
    f1 = (e.word(False) << 24) | (f.word(False) << 16) | (g.word(True) << 8) | 0x80
    return f0, f1


def bytes4(b, g, r, a):
    """A constant colour from its bytes in memory order (B, G, R, A)."""
    return (int(a) << 24) | (int(r) << 16) | (int(g) << 8) | int(b)


def splat(v):
    return int(v) * 0x01010101


# ---------------------------------------------------------------------------------------------------------------
# slots: token-dependent numbers

class Slot:
    """A value computed per token from env = {'token', 'pos', ...}. Kept symbolic in compiled passes so that
    the resident command stream can patch the dwords that carry it."""

    def __init__(self, name, fn):
        self.name, self.fn = name, fn

    def __call__(self, env):
        return self.fn(env)

    def __repr__(self):
        return f"Slot({self.name})"


def val(x, env):
    return x(env) if isinstance(x, Slot) else x


# measured on the card (texalign.py / rtalign.py): PGRAPH rejects other offsets with DATA_ERROR / BAD_ARGUMENT
TEX_OFFSET_ALIGN = 128            # TEX_OFFSET (every format)
RT_OFFSET_ALIGN = 64              # COLOR_OFFSET (A8R8G8B8 and B8)
TEX_PITCH_ALIGN = 64              # TEX_NPOT_PITCH (RECT)


def check_tex_offset(off, what=""):
    if off % TEX_OFFSET_ALIGN:
        raise ValueError(f"TEX_OFFSET {off:#x} not {TEX_OFFSET_ALIGN}-byte aligned ({what})")
    return off


def check_rt_offset(off, what=""):
    if off % RT_OFFSET_ALIGN:
        raise ValueError(f"COLOR_OFFSET {off:#x} not {RT_OFFSET_ALIGN}-byte aligned ({what})")
    return off


def check_tex_pitch(pitch, what=""):
    if pitch % TEX_PITCH_ALIGN:
        raise ValueError(f"TEX_NPOT_PITCH {pitch} not a multiple of {TEX_PITCH_ALIGN} ({what})")
    return pitch


# ---------------------------------------------------------------------------------------------------------------
# surfaces, textures, quads, passes

@dataclass(frozen=True)
class Target:
    offset: object                # int or Slot
    pitch: int
    w: int
    h: int
    fmt: str = "A8R8G8B8"         # or "B8"


@dataclass(frozen=True)
class Tex:
    offset: object                # int or Slot
    pitch: int
    w: int
    h: int
    fmt: str = "A8R8G8B8_RECT"    # or "INDEX8" (POT, swizzled; 1 row = linear)
    palette: Optional[int] = None


@dataclass(frozen=True)
class Map:
    """Affine texture coordinates in texels: s = s0 + sx*(X - x0) + sy*(Y - y0), t likewise, at pixel
    position (X, Y) relative to the quad's corner (x0, y0)."""
    s0: float = 0.0
    sx: float = 1.0
    sy: float = 0.0
    t0: float = 0.0
    tx: float = 0.0
    ty: float = 1.0

    def at(self, dx, dy):
        return self.s0 + self.sx * dx + self.sy * dy, self.t0 + self.tx * dx + self.ty * dy


def ident(s=0.0, t=0.0):
    """texel (s + i, t + j) for pixel (x0 + i, y0 + j)"""
    return Map(s0=s, t0=t)


@dataclass(frozen=True)
class Quad:
    x0: object
    y0: object
    x1: object
    y1: object
    m0: Optional[Map] = None
    m1: Optional[Map] = None


COLOR_MASK_BITS = (0x00000001, 0x00000100, 0x00010000, 0x01000000)   # bytes B, G, R, A


def color_mask_word(mask):
    return sum(COLOR_MASK_BITS[c] for c in range(4) if mask >> c & 1)


@dataclass
class Pass:
    name: str
    target: Target
    prog: Programme
    quads: List[Quad]
    tex: Tuple[Optional[Tex], Optional[Tex]] = (None, None)
    blend: str = "off"            # off add min max rsub
    mask: object = 0xF            # bytes written, bit c = byte c (B, G, R, A); int or Slot
    alpha_test: Optional[Tuple[int, int]] = None     # (GL func, ref), e.g. (0x202 EQUAL, 255)
    words: tuple = field(default=None, repr=False)

    def __post_init__(self):
        self.words = self.prog.words()

    def pixels(self, env=None):
        env = env or {}
        return sum((val(q.x1, env) - val(q.x0, env)) * (val(q.y1, env) - val(q.y0, env)) for q in self.quads)

    def slots(self):
        out = []
        for v in (self.target.offset, self.mask) + tuple(t.offset for t in self.tex if t):
            if isinstance(v, Slot):
                out.append(v)
        for q in self.quads:
            for v in (q.x0, q.y0, q.x1, q.y1):
                if isinstance(v, Slot):
                    out.append(v)
        return out


@dataclass
class Upload:
    """Host write of bytes into VRAM (load time only)."""
    offset: int
    data: bytes
    name: str = ""
