// Fragment pipeline of the simulated NV11 (celsius): coverage, attribute planes, texel fetch, register combiners,
// alpha test, ONE/ONE blending, colour mask, render-target write, and the hazard bookkeeping (write generations,
// per-unit texture cache lines). A transcription of celsius.py / combiners.py / texture.py / card.check_fetch for
// the cases they share; celsius.py decides per primitive whether this kernel can run it (fast) or numpy must.
// The two are kept identical by tests (nv11sim/selftest.py runs both and compares VRAM byte for byte).
// Build: cc -O2 -shared -fPIC -ffp-contract=off -o libnv11frag.so frag.c  (fast.py does it on first use)
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

typedef struct {
    int32_t enabled, kind, xrgb, lw, lh, wrap_s, wrap_t, epoch, pepoch, pad;
    int64_t base, pitch, w, h, palette;
    int32_t *cepoch, *cgen, *pcepoch, *pcgen;
} Unit;

typedef struct {
    uint8_t *vram;
    int32_t *byte_gen, *word_gen;
    int64_t vram_size;
    int32_t gen, drained_tex;
    int32_t rt_kind, blend, atest, atest_ref, stages, have_prim, have_sec, persp;
    int64_t rt_off, rt_pitch, rt_lo, rt_hi;
    uint32_t bytemask, stop;            // stop: return 1 after phase 1 on a hazard (raise mode)
    uint32_t rc[12];
    int32_t prim[4], sec[4];
    Unit u[2];
    double f0[8], fdx[8], fdy[8];
    double w0, wdx, wdy, ox, oy;
    // results
    int64_t frags, written;
    int32_t raw_hits, stale_hits, err, raw_unit, stale_unit, stale_pal;
    int64_t raw_addr, stale_addr, err_addr;
} Ctx;

enum { K_RECT32 = 0, K_POT32 = 1, K_INDEX8 = 2, K_I8RECT = 3, K_I8POT = 4, K_L8POT = 5 };
enum { W_REPEAT = 0, W_MIRROR = 1, W_CLAMP = 2 };

static inline int64_t floordiv(int64_t a, int64_t b) {           // floor division, b > 0
    int64_t q = a / b;
    if ((a % b) != 0 && a < 0) q--;
    return q;
}
static inline int32_t clampi(int64_t v, int32_t lo, int32_t hi) { return v < lo ? lo : v > hi ? hi : (int32_t)v; }

static inline int64_t spread(int64_t v) {
    v = (v | (v << 8)) & 0x00FF00FF;
    v = (v | (v << 4)) & 0x0F0F0F0F;
    v = (v | (v << 2)) & 0x33333333;
    return (v | (v << 1)) & 0x55555555;
}

static inline int64_t wrapc(int64_t i, int64_t n, int mode) {
    if (mode == W_REPEAT) return i & (n - 1);
    if (mode == W_MIRROR) { int64_t p = i & (2 * n - 1); return p >= n ? 2 * n - 1 - p : p; }
    return i < 0 ? 0 : i >= n ? n - 1 : i;
}

static inline int64_t tofloor(double v) {
    double f = floor(v);
    if (f < -1073741824.0) f = -1073741824.0;
    if (f > 1073741824.0) f = 1073741824.0;
    return (int64_t)f;
}

// texture cache / drain checks on one read (addr, gen of the bytes read)
static inline void check_read(Ctx *c, int unit, int pal, int64_t addr, int32_t g) {
    if (g > c->drained_tex) {
        if (!c->raw_hits) { c->raw_addr = addr; c->raw_unit = unit; }
        c->raw_hits++;
    }
    Unit *u = &c->u[unit];
    int32_t *ce = pal ? u->pcepoch : u->cepoch, *cg = pal ? u->pcgen : u->cgen;
    int32_t ep = pal ? u->pepoch : u->epoch;
    int64_t line = addr >> 5;
    if (ce[line] == ep) {
        if (g > cg[line]) {
            if (!c->stale_hits) { c->stale_addr = addr; c->stale_unit = unit; c->stale_pal = pal; }
            c->stale_hits++;
            cg[line] = c->gen;
        }
    } else {
        ce[line] = ep;
        cg[line] = c->gen;
    }
}

static inline int fetch(Ctx *c, int k, double s, double t, int32_t out[4]) {
    Unit *u = &c->u[k];
    int64_t i, j;
    if (u->kind == K_RECT32 || u->kind == K_I8RECT) { i = tofloor(s); j = tofloor(t); }
    else { i = tofloor(s * (double)u->w); j = tofloor(t * (double)u->h); }
    i = wrapc(i, u->w, u->wrap_s);
    j = wrapc(j, u->h, u->wrap_t);
    int64_t addr;
    if (u->kind == K_RECT32) addr = u->base + j * u->pitch + i * 4;
    else if (u->kind == K_I8RECT) addr = u->base + j * u->pitch + i;
    else {
        int k2 = u->lw < u->lh ? u->lw : u->lh;
        int64_t km = ((int64_t)1 << k2) - 1;
        int64_t m = spread(i & km) | (spread(j & km) << 1);
        int64_t idx = m + ((((j >> k2) << (u->lw - k2)) + (i >> k2)) << (2 * k2));
        addr = u->base + idx * (u->kind == K_POT32 ? 4 : 1);
    }
    if (addr < 0 || addr + 4 > c->vram_size) { c->err = 2; c->err_addr = addr; return 0; }
    if (u->kind == K_RECT32 || u->kind == K_POT32) {
        uint32_t v; memcpy(&v, c->vram + addr, 4);
        out[0] = v & 255; out[1] = v >> 8 & 255; out[2] = v >> 16 & 255; out[3] = u->xrgb ? 255 : (int32_t)(v >> 24);
        check_read(c, k, 0, addr, c->word_gen[addr >> 2]);
    } else {
        int32_t b = c->vram[addr];
        check_read(c, k, 0, addr, c->byte_gen[addr]);
        if (u->kind == K_INDEX8) {
            int64_t pa = (u->palette & ~(int64_t)3) + 4 * (int64_t)b;
            if (pa < 0 || pa + 4 > c->vram_size) { c->err = 2; c->err_addr = pa; return 0; }
            uint32_t v; memcpy(&v, c->vram + pa, 4);
            out[0] = v & 255; out[1] = v >> 8 & 255; out[2] = v >> 16 & 255; out[3] = v >> 24;
            check_read(c, k, 1, pa, c->word_gen[pa >> 2]);
        } else if (u->kind == K_L8POT) {
            out[0] = out[1] = out[2] = b; out[3] = 255;
        } else {
            out[0] = out[1] = out[2] = out[3] = b;
        }
    }
    return 1;
}

// ---- register combiners (combiners.py) ----
// register file: index = register code 0..15, 4 channels (B, G, R, A)
static inline int32_t map_in(int32_t r, int m) {
    int32_t p = r > 0 ? r : 0;
    switch (m) {
    case 0: return p;
    case 1: return 255 - (p < 255 ? p : 255);
    case 2: return 2 * p - 255;
    case 3: return 255 - 2 * p;
    case 4: return p - 128;
    case 5: return 128 - p;
    case 6: return r;
    default: return -r;
    }
}

static inline void inp(int32_t R[16][4], int f, int alpha, int32_t v[3]) {
    int src = f & 15, use = (f >> 4) & 1, m = f >> 5;
    if (alpha) { v[0] = map_in(use ? R[src][3] : R[src][0], m); return; }
    if (use) { int32_t a = map_in(R[src][3], m); v[0] = v[1] = v[2] = a; }
    else { v[0] = map_in(R[src][0], m); v[1] = map_in(R[src][1], m); v[2] = map_in(R[src][2], m); }
}

static inline int32_t rscale(int64_t s, int bias, int scale) {
    static const int sn[4] = {1, 2, 4, 1}, sd[4] = {1, 1, 1, 2};
    if (bias) s -= 128 * 255;
    int64_t den = 255 * sd[scale];
    int64_t r = floordiv(2 * s * sn[scale] + den, 2 * den);
    return clampi(r, -255, 255);
}

// one portion: results into out[reg] lists (up to 3 outputs), applied after both portions are computed
typedef struct { int reg; int32_t v[3]; } Res;

static int portion(int32_t R[16][4], uint32_t inw, uint32_t outw, int alpha, Res res[3]) {
    int32_t A[3], B[3], Cc[3], D[3];
    inp(R, inw >> 24 & 255, alpha, A);
    inp(R, inw >> 16 & 255, alpha, B);
    inp(R, inw >> 8 & 255, alpha, Cc);
    inp(R, inw & 255, alpha, D);
    int cd_out = outw & 15, ab_out = outw >> 4 & 15, sum_out = outw >> 8 & 15;
    int cd_dot = (outw >> 12) & 1, ab_dot = (outw >> 13) & 1, bias = (outw >> 15) & 1, scale = (outw >> 16) & 3;
    int nch = alpha ? 1 : 3;
    int64_t ab[3], cd[3];
    for (int i = 0; i < nch; i++) { ab[i] = (int64_t)A[i] * B[i]; cd[i] = (int64_t)Cc[i] * D[i]; }
    if (ab_dot) { int64_t s = ab[0] + ab[1] + ab[2]; ab[0] = ab[1] = ab[2] = s; }
    if (cd_dot) { int64_t s = cd[0] + cd[1] + cd[2]; cd[0] = cd[1] = cd[2] = s; }
    int n = 0;
    if (ab_out) { res[n].reg = ab_out; for (int i = 0; i < nch; i++) res[n].v[i] = rscale(ab[i], bias, scale); n++; }
    if (cd_out) { res[n].reg = cd_out; for (int i = 0; i < nch; i++) res[n].v[i] = rscale(cd[i], bias, scale); n++; }
    if (sum_out) { res[n].reg = sum_out; for (int i = 0; i < nch; i++) res[n].v[i] = rscale(ab[i] + cd[i], bias, scale); n++; }
    return n;
}

static void stage(int32_t R[16][4], uint32_t ia, uint32_t ic, uint32_t oa, uint32_t oc) {
    Res rr[3], ra[3];
    int nr = portion(R, ic, oc, 0, rr);
    int na = portion(R, ia, oa, 1, ra);
    for (int k = 0; k < nr; k++) for (int i = 0; i < 3; i++) R[rr[k].reg][i] = rr[k].v[i];
    for (int k = 0; k < na; k++) R[ra[k].reg][3] = ra[k].v[0];
}

static inline int32_t c255(int32_t v) { return v < 0 ? 0 : v > 255 ? 255 : v; }

static inline void finp(int32_t R[16][4], int32_t EF[3], int f, int alpha, int32_t v[3], int have_sec) {
    int src = f & 15, use = (f >> 4) & 1, m = f >> 5;
    int32_t r[4];
    if (src == 15) { r[0] = EF[0]; r[1] = EF[1]; r[2] = EF[2]; r[3] = 0; }
    else if (src == 14) {
        for (int i = 0; i < 4; i++) {
            int32_t sp = R[12][i];
            if (have_sec) { int32_t a = sp > 0 ? sp : 0, b = R[5][i] > 0 ? R[5][i] : 0; sp = a + b < 255 ? a + b : 255; }
            r[i] = sp;
        }
    } else { r[0] = R[src][0]; r[1] = R[src][1]; r[2] = R[src][2]; r[3] = R[src][3]; }
    if (alpha) v[0] = c255(use ? r[3] : r[0]);
    else if (use) v[0] = v[1] = v[2] = c255(r[3]);
    else { v[0] = c255(r[0]); v[1] = c255(r[1]); v[2] = c255(r[2]); }
    int nch = alpha ? 1 : 3;
    if (m == 1) for (int i = 0; i < nch; i++) v[i] = 255 - v[i];
}

static void combine(Ctx *c, int32_t t0[4], int32_t t1[4], int32_t out[4]) {
    int32_t R[16][4];
    memset(R, 0, sizeof R);
    uint32_t *w = c->rc;
    for (int i = 0; i < 4; i++) { R[1][i] = w[4] >> (8 * i) & 255; R[2][i] = w[5] >> (8 * i) & 255; }
    if (c->u[0].enabled) { memcpy(R[8], t0, 16); R[12][3] = t0[3]; }
    if (c->u[1].enabled) memcpy(R[9], t1, 16);
    if (c->have_prim) memcpy(R[4], c->prim, 16);
    if (c->have_sec) memcpy(R[5], c->sec, 16);
    stage(R, w[0], w[2], w[6], w[8]);
    if (c->stages == 2) stage(R, w[1], w[3], w[7], w[9] & 0x07FFFFFF);
    uint32_t f0 = w[10], f1 = w[11];
    int32_t E[3], F[3], EF[3] = {0, 0, 0};
    finp(R, EF, f1 >> 24 & 255, 0, E, c->have_sec);
    finp(R, EF, f1 >> 16 & 255, 0, F, c->have_sec);
    for (int i = 0; i < 3; i++) EF[i] = (int32_t)((2 * (int64_t)E[i] * F[i] + 255) / 510);
    int32_t A[3], B[3], Cc[3], D[3], G[3];
    finp(R, EF, f0 >> 24 & 255, 0, A, c->have_sec);
    finp(R, EF, f0 >> 16 & 255, 0, B, c->have_sec);
    finp(R, EF, f0 >> 8 & 255, 0, Cc, c->have_sec);
    finp(R, EF, f0 & 255, 0, D, c->have_sec);
    for (int i = 0; i < 3; i++) {
        int64_t v = (2 * ((int64_t)A[i] * B[i] + (int64_t)(255 - A[i]) * Cc[i]) + 255) / 510 + D[i];
        out[i] = c255((int32_t)(v > 255 ? 255 : v));
    }
    finp(R, EF, f1 >> 8 & 255, 1, G, c->have_sec);
    out[3] = G[0];
}

static inline int atest_pass(int func, int32_t a, int32_t ref) {
    switch (func) {
    case 0: return 0;
    case 1: return a < ref;
    case 2: return a == ref;
    case 3: return a <= ref;
    case 4: return a > ref;
    case 5: return a != ref;
    case 6: return a >= ref;
    default: return 1;
    }
}

static inline int32_t blend1(int eq, int32_t s, int32_t d) {
    switch (eq) {
    case 0: return s + d > 255 ? 255 : s + d;
    case 1: return s < d ? s : d;
    case 2: return s > d ? s : d;
    case 3: return s - d < 0 ? 0 : s - d;
    default: return d - s < 0 ? 0 : d - s;
    }
}

// Shade every pixel listed in (xs, ys) (n of them, already covered and clipped): phase 1 computes all colours
// (texture reads see VRAM as it was before this primitive), phase 2 runs the tests and writes.
int shade(Ctx *c, const int32_t *xs, const int32_t *ys, int64_t n) {
    c->err = 0;
    int32_t *col = (int32_t *)malloc(sizeof(int32_t) * 4 * (n ? n : 1));
    if (!col) { c->err = 9; return -1; }
    for (int64_t p = 0; p < n; p++) {
        double px = (double)xs[p] + (0.5 - c->ox), py = (double)ys[p] + (0.5 - c->oy);
        double a[8];
        for (int k = 0; k < 8; k++) a[k] = c->f0[k] + px * c->fdx[k] + py * c->fdy[k];
        if (c->persp) {
            double W = c->w0 + px * c->wdx + py * c->wdy;
            for (int k = 0; k < 8; k++) a[k] = a[k] / W;
        }
        int32_t t[2][4] = {{0, 0, 0, 0}, {0, 0, 0, 0}};
        for (int k = 0; k < 2; k++) {
            if (!c->u[k].enabled) continue;
            double s = a[4 * k], tt = a[4 * k + 1], q = a[4 * k + 3];
            if (q != 1.0) { s = s / q; tt = tt / q; }
            if (!fetch(c, k, s, tt, t[k])) { free(col); return -1; }
        }
        combine(c, t[0], t[1], col + 4 * p);
    }
    c->frags += n;
    if (c->stop && (c->raw_hits || c->stale_hits)) { free(col); return 1; }
    // phase 2: alpha test, bounds, blend, mask, write
    int cpp = c->rt_kind == 1 ? 1 : 4;
    int64_t lo = INT64_MAX, hi = INT64_MIN;
    for (int64_t p = 0; p < n; p++) {
        if (c->atest >= 0 && !atest_pass(c->atest, col[4 * p + 3], c->atest_ref)) continue;
        int64_t addr = c->rt_off + (int64_t)ys[p] * c->rt_pitch + (int64_t)xs[p] * cpp;
        if (addr < lo) lo = addr;
        if (addr > hi) hi = addr;
    }
    if (lo == INT64_MAX) { free(col); return 0; }
    if (lo < c->rt_lo || hi + cpp - 1 > c->rt_hi || hi + cpp > c->vram_size) { c->err = 3; free(col); return -1; }
    for (int64_t p = 0; p < n; p++) {
        int32_t *o = col + 4 * p;
        if (c->atest >= 0 && !atest_pass(c->atest, o[3], c->atest_ref)) continue;
        int64_t addr = c->rt_off + (int64_t)ys[p] * c->rt_pitch + (int64_t)xs[p] * cpp;
        if (cpp == 1) {
            if (!(c->bytemask & 1)) continue;
            int32_t v = o[0];
            if (c->blend >= 0) v = blend1(c->blend, v, c->vram[addr]);
            c->byte_gen[addr] = c->gen;
            c->word_gen[addr >> 2] = c->gen;
            c->vram[addr] = (uint8_t)v;
        } else {
            uint32_t old; memcpy(&old, c->vram + addr, 4);
            int32_t r[4];
            for (int i = 0; i < 4; i++) {
                int32_t v = o[i];
                if (c->blend >= 0) v = blend1(c->blend, v, old >> (8 * i) & 255);
                r[i] = v;
            }
            if (c->rt_kind == 2) r[3] = 255;
            uint32_t nw = (uint32_t)r[0] | (uint32_t)r[1] << 8 | (uint32_t)r[2] << 16 | (uint32_t)r[3] << 24;
            nw = (old & ~c->bytemask) | (nw & c->bytemask);
            for (int i = 0; i < 4; i++) c->byte_gen[addr + i] = c->gen;
            c->word_gen[addr >> 2] = c->gen;
            memcpy(c->vram + addr, &nw, 4);
        }
        c->written++;
    }
    free(col);
    return 0;
}

// coverage of a triangle (vertices oriented so the edge functions are >= 0 inside), top-left rule, inside the
// pixel box [X0, X1) x [Y0, Y1): writes covered pixels to xs/ys, returns their count
int64_t cover_tri(const double *v, int32_t X0, int32_t X1, int32_t Y0, int32_t Y1, int32_t *xs, int32_t *ys) {
    int64_t n = 0;
    double ex[3][4];
    for (int k = 0; k < 3; k++) {
        double px = v[2 * k], py = v[2 * k + 1], qx = v[2 * ((k + 1) % 3)], qy = v[2 * ((k + 1) % 3) + 1];
        double dx = qx - px, dy = qy - py;
        ex[k][0] = px; ex[k][1] = py; ex[k][2] = dx; ex[k][3] = dy;
    }
    int tl[3];
    for (int k = 0; k < 3; k++) tl[k] = ex[k][3] < 0 || (ex[k][3] == 0 && ex[k][2] > 0);
    for (int32_t y = Y0; y < Y1; y++) {
        double py = (double)y + 0.5;
        for (int32_t x = X0; x < X1; x++) {
            double px = (double)x + 0.5;
            int in = 1;
            for (int k = 0; k < 3 && in; k++) {
                double e = ex[k][2] * (py - ex[k][1]) - ex[k][3] * (px - ex[k][0]);
                in = tl[k] ? e >= 0 : e > 0;
            }
            if (in) { xs[n] = x; ys[n] = y; n++; }
        }
    }
    return n;
}
