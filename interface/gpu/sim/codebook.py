"""4-bit weights through an INDEX8 palette: a per-matrix codebook of 16 levels.

Storage on the card: one byte holds two consecutive weights of a row (high nibble = the
first).  The matrix texture is INDEX8 (swizzled) and its 256-entry palette maps a byte
(i, j) to the texel (R = c[i], G = c[j], B = 128, A = 128), c = the codebook as E8 codes.
A product pixel then does DOT3 over R and G (the activation's B and A channels are S8 zero,
so the other two products vanish): 2 MACs per pixel and one rounding, against dot4's 4.

The codebook is learnt on row-normalised weights (each row divided by its absmax / 255, the
per-row scale going into the rescale byte as for 8-bit weights), by 1-D k-means, and its
centroids are snapped to E8 codes (odd integers -255..255) so the palette holds them exactly.
"""
import numpy as np


def kmeans1d(v, k=16, iters=30, sample=400_000, seed=0):
    """1-D Lloyd's k-means on v (quantile initialisation); returns sorted centroids"""
    rng = np.random.default_rng(seed)
    v = np.asarray(v, np.float64).ravel()
    if v.size > sample:
        v = rng.choice(v, sample, replace=False)
    c = np.quantile(v, (np.arange(k) + 0.5) / k)
    for _ in range(iters):
        edges = (c[1:] + c[:-1]) / 2
        idx = np.searchsorted(edges, v)
        s = np.bincount(idx, v, k)
        n = np.bincount(idx, None, k)
        new = np.where(n > 0, s / np.maximum(n, 1), c)
        if np.allclose(new, c):
            break
        c = np.sort(new)
    return c


def snap_e8(c):
    """centroids (register units, |c| <= 255) -> nearest distinct odd codes"""
    r = 2 * np.round((np.clip(c, -255, 255) - 1) / 2) + 1
    r = np.clip(r, -255, 255)
    return np.unique(r)


def assign(x, levels):
    edges = (levels[1:] + levels[:-1]) / 2
    return np.searchsorted(edges, x)


def quantise(M, k=16, row_unit=None):
    """M [rows, n] -> (E8 bytes of the codebook value per weight, per-row unit, levels,
    indices).  value = (2 * byte - 255) * unit[row]"""
    M = np.asarray(M, np.float64)
    un = row_unit if row_unit is not None else np.maximum(np.abs(M).max(axis=1), 1e-12) / 255.0
    Z = M / un[:, None]
    lev = snap_e8(kmeans1d(Z, k))
    idx = assign(Z, lev)
    codes = lev[idx]
    u8 = ((codes + 255) // 2).astype(np.uint8)
    return u8, un, lev, idx.astype(np.uint8)


def palette_rgba(lev):
    """the 256-entry INDEX8 palette (bytes R, G, B, A per entry) for nibble pairs"""
    c = ((np.asarray(lev) + 255) // 2).astype(np.uint8)
    c = np.concatenate([c, np.full(16 - len(c), c[-1], np.uint8)])
    i = np.arange(256)
    return np.stack([c[i >> 4], c[i & 15], np.full(256, 128, np.uint8), np.full(256, 128, np.uint8)], 1)


def pack_nibbles(idx):
    """[rows, n] indices (n even) -> [rows, n/2] bytes, first weight in the high nibble"""
    idx = np.asarray(idx, np.uint8)
    if idx.shape[1] % 2:
        idx = np.concatenate([idx, np.zeros((idx.shape[0], 1), np.uint8)], 1)
    return (idx[:, 0::2] << 4) | idx[:, 1::2]
