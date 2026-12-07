// A stand-in for the NV11 on the PC, enough for gpu_render.c (the DOOM_GPU build of the host test): 32 MB of VRAM
// behind BAR1, the channel's USER area (PUT/GET/REF) and a few BAR0 registers behind BAR0, a DMA pusher that runs
// the ring when PUT is written (JUMP, increasing and non-increasing methods), and the part of the celsius class the
// renderer uses: B8 / A8R8G8B8 linear render targets with the RT_HORIZ/VERT scissor, INDEX8 (swizzled POT, through a
// palette) and I8_RECT textures with REPEAT / CLAMP and nearest filtering, the three combiner set-ups gpu_render.c
// emits (texture, texture alpha from blue, constant colour), alpha test, QUADS and POLYGON with perspective-correct
// texture coordinates (positions X, Y, 0, W: pixel = X/W, Y/W). Anything else is ignored. Measured behaviour it
// copies: doom_probe.py (B8 stores the blue byte; INDEX8 -> palette -> B8; POS_4F perspective; RT_HORIZ scissor).
// The texture cache: the card can serve texels cached before the texture's bytes were rewritten, until TEX_OFFSET is
// sent again (gpu/exec nv11card.py barrier, measured). The fake has no cache, but counts reads of a texture written
// (by a draw or through BAR1) since its last bind as stale_reads, which the renderer must keep at 0.
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "nv11_fake.h"

#define VRAM_SIZE (32u << 20)
uint8_t *nvf_vram;
uint32_t nvf_crtc_start;
nvf_stats_t nvf_stats;

static uint32_t put, get, ref;
static uint32_t saved_regs[64];

// celsius state
static uint32_t rt_fmt, rt_pitch, rt_off;
static int sc_x, sc_y, sc_w = 4096, sc_h = 4096;
static uint32_t tex_off, tex_fmt, tex_npitch, tex_nsize, tex_pal;
static int tex_dirty;                   // the bound texture's bytes changed since TEX_OFFSET
static uint32_t rc_in[6];
static int atest_on;
static uint32_t atest_func, atest_ref;
static int prim;
typedef struct { float x, y, w, s, t; } fv_t;
static fv_t verts[256];
static int nverts;
static float cur_s, cur_t;

#define PUSH_BASE 0x800000u

static void init_once(void)
{
    if (!nvf_vram) {
        nvf_vram = calloc(1, VRAM_SIZE);
        if (!nvf_vram) {
            fprintf(stderr, "nv11_fake: no memory\n");
            exit(1);
        }
    }
}

static inline uint32_t spread(uint32_t v)
{
    v = (v | (v << 8)) & 0x00FF00FFu;
    v = (v | (v << 4)) & 0x0F0F0F0Fu;
    v = (v | (v << 2)) & 0x33333333u;
    return (v | (v << 1)) & 0x55555555u;
}

static inline uint32_t swz(int x, int y, int lw, int lh)
{
    int k = lw < lh ? lw : lh;
    uint32_t km = (1u << k) - 1;
    return (spread((uint32_t)x & km) | (spread((uint32_t)y & km) << 1)) +
           ((((uint32_t)(y >> k) << (lw - k)) + (uint32_t)(x >> k)) << (2 * k));
}

static inline int wrapc(int v, int n, int mode)
{
    if (mode == 1)
        return v & (n - 1);
    return v < 0 ? 0 : v >= n ? n - 1 : v;
}

// texel at (s, t) -> A8R8G8B8
static uint32_t tex_bytes(void)
{
    if ((tex_fmt & 0xF80) == 0x980)
        return (tex_npitch >> 16) * (tex_nsize & 0xFFFF);
    return 1u << (((tex_fmt >> 16) & 15) + ((tex_fmt >> 20) & 15));
}

static inline void touched(uint32_t a)
{
    if (a - tex_off < tex_bytes())
        tex_dirty = 1;
}

static uint32_t fetch(float s, float t)
{
    if (tex_dirty)
        nvf_stats.stale_reads++;
    uint32_t code = tex_fmt & 0xF80, lw = (tex_fmt >> 16) & 15, lh = (tex_fmt >> 20) & 15;
    int ws = (tex_fmt >> 24) & 15, wt = (tex_fmt >> 28) & 15;
    if (code == 0x980) {                       // I8_RECT: texel coordinates, linear, pitch from NPOT_PITCH
        int w = tex_nsize >> 16, h = tex_nsize & 0xFFFF, pitch = tex_npitch >> 16;
        int x = (int)floorf(s), y = (int)floorf(t);
        x = x < 0 ? 0 : x >= w ? w - 1 : x;
        y = y < 0 ? 0 : y >= h ? h - 1 : y;
        uint8_t i = nvf_vram[(tex_off + y * pitch + x) % VRAM_SIZE];
        return (uint32_t)i << 24 | i * 0x010101u;
    }
    if (code == 0x580) {                       // INDEX8, swizzled, through the palette
        int W = 1 << lw, H = 1 << lh;
        int x = wrapc((int)floorf(s * W), W, ws), y = wrapc((int)floorf(t * H), H, wt);
        uint8_t i = nvf_vram[(tex_off + swz(x, y, lw, lh)) % VRAM_SIZE];
        uint32_t c;
        memcpy(&c, nvf_vram + ((tex_pal + 4 * i) % VRAM_SIZE), 4);
        return c;
    }
    nvf_stats.bad_format++;
    return 0xFFFF00FF;
}

static void shade(int x, int y, float s, float t)
{
    uint32_t c;
    if (rc_in[0] == 0x11300000)                // const0
        c = rc_in[4];
    else {
        c = fetch(s, t);
        if (rc_in[0] == 0x08300000)            // alpha = blue
            c = (c & 0x00FFFFFF) | (c & 0xFF) << 24;
    }
    if (atest_on) {
        uint32_t a = c >> 24;
        int pass;
        switch (atest_func) {
        case 0x200: pass = 0; break;
        case 0x201: pass = a < atest_ref; break;
        case 0x202: pass = a == atest_ref; break;
        case 0x203: pass = a <= atest_ref; break;
        case 0x204: pass = a > atest_ref; break;
        case 0x205: pass = a != atest_ref; break;
        case 0x206: pass = a >= atest_ref; break;
        default: pass = 1;
        }
        if (!pass)
            return;
    }
    uint32_t fmt = rt_fmt & 0xFF, pitch = rt_pitch & 0xFFFF;
    nvf_stats.pixels++;
    uint32_t a = (rt_off + y * pitch + (fmt == 0x9 ? x : 4 * x)) % VRAM_SIZE;
    touched(a);
    if (fmt == 0x9)
        nvf_vram[a] = (uint8_t)c;
    else
        memcpy(nvf_vram + a, &c, 4);
}

static void tri(const fv_t *a, const fv_t *b, const fv_t *c)
{
    float ax = a->x / a->w, ay = a->y / a->w, bx = b->x / b->w, by = b->y / b->w, cx = c->x / c->w, cy = c->y / c->w;
    float area = (bx - ax) * (cy - ay) - (by - ay) * (cx - ax);
    if (fabsf(area) < 1e-9f)
        return;
    nvf_stats.triangles++;
    int x0 = (int)floorf(fminf(ax, fminf(bx, cx))), x1 = (int)ceilf(fmaxf(ax, fmaxf(bx, cx)));
    int y0 = (int)floorf(fminf(ay, fminf(by, cy))), y1 = (int)ceilf(fmaxf(ay, fmaxf(by, cy)));
    if (x0 < sc_x) x0 = sc_x;
    if (y0 < sc_y) y0 = sc_y;
    if (x1 > sc_x + sc_w) x1 = sc_x + sc_w;
    if (y1 > sc_y + sc_h) y1 = sc_y + sc_h;
    float iwa = 1 / a->w, iwb = 1 / b->w, iwc = 1 / c->w;
    for (int y = y0; y < y1; y++)
        for (int x = x0; x < x1; x++) {
            float px = x + 0.5f, py = y + 0.5f;
            float w0 = ((bx - px) * (cy - py) - (by - py) * (cx - px)) / area;
            float w1 = ((cx - px) * (ay - py) - (cy - py) * (ax - px)) / area;
            float w2 = 1 - w0 - w1;
            if (w0 < 0 || w1 < 0 || w2 < 0)
                continue;
            float iw = w0 * iwa + w1 * iwb + w2 * iwc;
            float s = (w0 * a->s * iwa + w1 * b->s * iwb + w2 * c->s * iwc) / iw;
            float t = (w0 * a->t * iwa + w1 * b->t * iwb + w2 * c->t * iwc) / iw;
            shade(x, y, s, t);
        }
}

static void vertex(float x, float y, float w)
{
    if (!prim) {
        nvf_stats.stray_vertices++;
        return;
    }
    if (nverts < 256)
        verts[nverts++] = (fv_t){x, y, w, cur_s, cur_t};
    if (prim == 8 && nverts == 4) {            // QUADS
        tri(&verts[0], &verts[1], &verts[2]);
        tri(&verts[0], &verts[2], &verts[3]);
        nverts = 0;
    }
}

static float f32(uint32_t v)
{
    float f;
    memcpy(&f, &v, 4);
    return f;
}

static float vin[4];

static void method(int subc, uint32_t m, uint32_t d)
{
    if (m == 0x50) {
        ref = d;
        return;
    }
    if (subc != 0)
        return;
    nvf_stats.methods++;
    switch (m) {
    case 0x200: sc_x = d & 0xFFFF; sc_w = d >> 16; break;
    case 0x204: sc_y = d & 0xFFFF; sc_h = d >> 16; break;
    case 0x208: rt_fmt = d; break;
    case 0x20C: rt_pitch = d; break;
    case 0x210: rt_off = d; break;
    case 0x218: tex_off = d; tex_dirty = 0; nvf_stats.binds++; break;
    case 0x220: tex_fmt = d; break;
    case 0x230: tex_npitch = d; break;
    case 0x240: tex_nsize = d; break;
    case 0x250: tex_pal = d; break;
    case 0x300: atest_on = d; break;
    case 0x33C: atest_func = d; break;
    case 0x340: atest_ref = d; break;
    case 0x260: case 0x264: case 0x268: case 0x26C: case 0x270: case 0x274:
        rc_in[(m - 0x260) / 4] = d;
        break;
    case 0xC90: cur_s = f32(d); break;
    case 0xC94: cur_t = f32(d); break;
    case 0xC18: case 0xC1C: case 0xC20: vin[(m - 0xC18) / 4] = f32(d); break;
    case 0xC24: vertex(vin[0], vin[1], f32(d)); break;
    case 0xC00: case 0xC04: vin[(m - 0xC00) / 4] = f32(d); break;
    case 0xC08: vertex(vin[0], vin[1], 1); break;
    case 0xDFC:
        if (prim == 10 && nverts >= 3)
            for (int i = 1; i + 1 < nverts; i++)
                tri(&verts[0], &verts[i], &verts[i + 1]);
        if (d && prim)
            nvf_stats.nested_begin++;
        prim = (int)d;
        nverts = 0;
        if (d)
            nvf_stats.prims++;
        break;
    }
}

static void run_pusher(void)
{
    int guard = 0;
    while (get != put) {
        if (++guard > 50000000) {
            fprintf(stderr, "nv11_fake: pusher runaway (GET %X PUT %X)\n", get, put);
            nvf_stats.errors++;
            return;
        }
        uint32_t h;
        memcpy(&h, nvf_vram + PUSH_BASE + get, 4);
        nvf_stats.dwords++;
        if ((h & 0xE0000003) == 0x20000000) {
            get = h & 0x1FFFFFFC;
            continue;
        }
        get += 4;
        if (h & 3 || (h & 0xA0000000)) {
            fprintf(stderr, "nv11_fake: bad command %08X at %X\n", h, get - 4);
            nvf_stats.errors++;
            continue;
        }
        uint32_t n = (h >> 18) & 0x7FF, m = h & 0x1FFC;
        int subc = (h >> 13) & 7, ni = (h >> 30) & 1;
        for (uint32_t i = 0; i < n; i++) {
            uint32_t d;
            memcpy(&d, nvf_vram + PUSH_BASE + get, 4);
            get += 4;
            nvf_stats.dwords++;
            method(subc, ni ? m : m + 4 * i, d);
        }
    }
}

int nvf_write(uint32_t addr, uint32_t v)
{
    init_once();
    if (addr >= 0xD0000000u && addr < 0xD0000000u + VRAM_SIZE) {
        memcpy(nvf_vram + (addr - 0xD0000000u), &v, 4);
        touched(addr - 0xD0000000u);
        nvf_stats.vram_writes++;
        return 1;
    }
    if (addr >= 0xE0000000u && addr < 0xE1000000u) {
        uint32_t r = addr - 0xE0000000u;
        nvf_stats.reg_writes++;
        if (r == 0x800040) {
            put = v;
            run_pusher();
        } else if (r == 0x800044)
            get = v;
        else if (r == 0x600800)
            nvf_crtc_start = v;
        else if (r == 0x000200 || r == 0x400F40 || r == 0x400F44)
            saved_regs[(r >> 2) & 63] = v;
        return 1;
    }
    return 0;
}

int nvf_read(uint32_t addr, uint32_t *v)
{
    init_once();
    if (addr >= 0xD0000000u && addr < 0xD0000000u + VRAM_SIZE) {
        memcpy(v, nvf_vram + (addr - 0xD0000000u), 4);
        return 1;
    }
    if (addr >= 0xE0000000u && addr < 0xE1000000u) {
        uint32_t r = addr - 0xE0000000u;
        nvf_stats.reg_reads++;
        switch (r) {
        case 0x000000: *v = 0x011000A1; break;          // PMC_BOOT_0: NV11
        case 0x10020C: *v = 32u << 20; break;           // PFB_CSTATUS
        case 0x800040: *v = put; break;
        case 0x800044: *v = get; break;
        case 0x800048: *v = ref; break;
        case 0x600800: *v = nvf_crtc_start; break;
        default: *v = 0;
        }
        return 1;
    }
    return 0;
}
