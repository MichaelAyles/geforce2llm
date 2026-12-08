// Doom drawn by the GeForce2 MX's 3D engine (celsius, class 0x96), driven by the Teensy with no host in the loop.
//
// What runs where
//   Teensy: the game, Doom's own BSP walk (R_RenderBSPNode with its solid-seg occlusion, which decides which
//           subsectors are visible), the geometry below, and the pushbuffer, written into VRAM through the J3 link.
//   Card:   every pixel of the 3D view: walls, floors, ceilings, sky, sprites and the weapon, as perspective-correct
//           textured polygons, into an 8-bit (B8) back buffer; then Doom's own 320x200 screen (status bar, menus,
//           messages, automap, intermission) as a keyed overlay; then a page flip (PCRTC_START).
//
// Bring-up: nv11_init.h, nv11.py's bring_up + init_3d recorded as bus operations (gpu/nv11_init_c.py) and replayed.
//
// The 8-bit look. Textures, flats and sprites are uploaded once, as INDEX8 (paletted, swizzled POT) textures: the
// WAD's own palette indices. Doom lights a texel through one of 34 colormaps (32 light levels, invulnerability,
// black). Each colormap is uploaded as a 256-entry palette whose entry i is colormap[i] in the blue byte (alpha 255),
// and the render target is B8, which stores the blue byte (measured). So the card writes exactly the index Doom's
// software renderer would, and the DAC shows it through PLAYPAL as before (damage/pickup flashes included). Index 255
// (unused by every sprite, wall patch and HUD graphic in doom1.wad) is the transparent texel: alpha 0 in every
// palette, alpha test GREATER 0 for sprites and masked walls.
//
// Light. Doom picks the colormap per wall column from the wall's scale (projection / depth) and per floor row from
// the row's depth (zlight). Both are functions of view depth, so each wall is split at the depths where its colormap
// changes and each floor/ceiling polygon is clipped into depth bands, each band drawn with its own palette: the
// same colormap Doom uses for those pixels, at 640x480.
//
// Order. Painter's algorithm, back to front, over the subsectors Doom's walk visited: a BSP gives an exact
// back-to-front order of its convex leaves. Per subsector: floor and ceiling polygons (carved from the BSP: the
// root's bounding box clipped by every partition on the leaf's path and by the subsector's segs), then its walls
// (upper, lower, middle, masked middle). Then the sprites, as Doom draws them: after the world, far to near, clipped
// by the silhouettes of the walls in front of them (see "sprites" below: the hidden parts are covered again from a
// copy of the view taken before the sprites). No depth buffer.
//
// Resolution. The view is drawn at the full 640x480 (Doom's 320x200 frame scaled 2 x 2.4 to 4:3), and Doom's
// projection is reproduced: 90 degree horizontal FOV, vertical scale 1.2 x horizontal.
//
// Known differences from the software renderer: sky columns follow Doom's atan mapping piecewise (8 strips: within
// 0.8 texel; 12 or 16 strips matched no more of Doom's pixels); the fuzz effect (spectres, invisibility) is a speckle
// of black texels; texture heights that are not a power of two tile at the next power of two. Texels are sampled
// at 640x480, so they differ from Doom's at texel edges: with the view moved by Doom's sampling offset (PIX_DX/DY),
// 77% (attract demos) to 86% (E1 maps) of Doom's 320x200 pixels are identical, ~12% are a neighbouring pixel's
// colour, ~2.5% differ otherwise.
#include <limits.h>
#include <math.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "gpu_render.h"
#include "doom_platform.h"
#include "j3link.h"
#if defined(__arm__) && defined(TEENSYDUINO)
#define NV11_INIT_SECTION __attribute__((section(".progmem")))     // 24 KB of tables: flash, not RAM1
#define COLD __attribute__((section(".flashmem"), noinline))         // run-once code: flash, not ITCM
#define WARM __attribute__((section(".flashmem")))                    // per-frame code: flash (cached), so the
                                                                      // Doom zone keeps its share of RAM1
#else
#define COLD
#define WARM
#endif
#include "nv11_init.h"
#include "font8x16.h"

#include "doomdef.h"
#include "doomstat.h"
#include "d_player.h"
#include "info.h"
#include "m_bbox.h"
#include "r_local.h"
#include "r_sky.h"
#include "w_wad.h"
#include "z_zone.h"
#include "i_system.h"
#include "i_swap.h"

#define GMAX(a, b) ((a) > (b) ? (a) : (b))
#define GMIN(a, b) ((a) < (b) ? (a) : (b))

extern int numtextures;
extern int numflats;
void R_GpuTextureInfo(int texnum, int *w, int *h, int *patchcount);
void R_GpuTexturePatch(int texnum, int i, int *lump, int *ox, int *oy);

int dg_gpu_active;
int gpu_debug;                          // 1 no walls, 2 no floors/ceilings, 4 no sprites, 8 full bright,
                                        // 32 sky trace, 64 no gpu_init (host test), 128 no sprite clipping
uint32_t gpu_sky_polys;                // sky polygons drawn (tests)
gpu_stats_t gpu_stats;

// ---------------------------------------------------------------- the card

#define BAR0 0xE0000000u
#define BAR1 0xD0000000u
#define R_PMC_INTR      (BAR0 + 0x000100)
#define R_PFIFO_INTR    (BAR0 + 0x002100)
#define R_DMA_STATE     (BAR0 + 0x003228)
#define R_PGRAPH_INTR   (BAR0 + 0x400100)
#define R_PGRAPH_NSRC   (BAR0 + 0x400108)
#define R_PGRAPH_STATUS (BAR0 + 0x400700)
#define R_PGRAPH_ADDR   (BAR0 + 0x400704)
#define R_PGRAPH_DATA   (BAR0 + 0x400708)
#define R_PGRAPH_FIFO   (BAR0 + 0x400720)
#define R_PCRTC_START   (BAR0 + 0x600800)
#define R_PCRTC_RASTER  (BAR0 + 0x600808)   // bits 0-10: the scanline being sent
#define R_USER_PUT      (BAR0 + 0x800040)
#define R_USER_GET      (BAR0 + 0x800044)
#define R_USER_REF      (BAR0 + 0x800048)

// VRAM (byte offsets). The low 8 MB belong to the scanout; the top 1 MB is RAMIN.
#define FB0         0x000000u           // 640x480 B8 front/back buffers (VBE mode 0x101 shows VRAM 0)
#define FB1         0x080000u
#define FB_PITCH    640
#define OVL         0x100000u           // Doom's 320x200 screen, I8_RECT, pitch 320
#define STRIP       0x110000u           // status text, 640x32 I8_RECT
#define STRIP_H     32
#define PALS        0x120000u           // 35 palettes x 256 x A8R8G8B8
#define WORLD       0x180000u           // 640x480 B8: a copy of the view before the sprites (sprite clipping)
#define NPALS       35
#define PAL_FUZZ    34
#define RING        NV11_INIT_PUSH_VRAM
#define RING_DW     (NV11_INIT_PUSH_BYTES / 4)
#define TEX_BASE    (RING + NV11_INIT_PUSH_BYTES)
#define TEX_END     0x01F00000u

#define TRANSPARENT 255                 // texel index: alpha 0 in every palette
#define KEY         255                 // overlay index that lets the 3D view through

// celsius methods (Mesa nv10_3d.xml.h; nv11.py C3D)
#define M_REF_CNT       0x0050
#define M_NOP           0x0100
#define M_RT_HORIZ      0x0200
#define M_RT_FORMAT     0x0208
#define M_TEX_OFFSET    0x0218
#define M_TEX_FORMAT    0x0220
#define M_TEX_ENABLE    0x0228
#define M_TEX_NPOT_PITCH 0x0230
#define M_TEX_NPOT_SIZE 0x0240
#define M_TEX_FILTER    0x0248
#define M_TEX_PALETTE   0x0250
#define M_RC_IN_ALPHA   0x0260
#define M_RC_OUT_ALPHA  0x0278
#define M_CLIP_HORIZ    0x02C0
#define M_CLIP_VERT     0x02E0
#define M_ALPHA_ENABLE  0x0300
#define M_BLEND_ENABLE  0x0304
#define M_ALPHA_FUNC    0x033C
#define M_TEX_MATRIX_EN 0x03E0
#define M_POS_4F        0x0C18
#define M_TX0_2F        0x0C90
#define M_BEGIN_END     0x0DFC
#define PRIM_QUADS      8
#define PRIM_POLYGON    10

#define TF(lw, lh, code, wrap) (((uint32_t)(wrap) << 28) | ((uint32_t)(wrap) << 24) | ((uint32_t)(lh) << 20) | \
                                ((uint32_t)(lw) << 16) | (1u << 12) | (5u << 4) | (code) | 1u)
#define FMT_INDEX8  0x580
#define FMT_I8_RECT 0x980
#define WRAP_REPEAT 1
#define WRAP_CLAMP  3

// register combiners (nv11.py): out = tex0 (alpha = tex0.a), or alpha = tex0.blue (the I8 overlay), or const0
enum { COMB_TEX, COMB_TEXB, COMB_CONST };

static void (*wait_hook)(void);

// ---------------------------------------------------------------- pushbuffer

#define PB_MAX 1024
static uint32_t pb[PB_MAX];
static int pbn;
static uint32_t ring_cur;               // ring dword where pb[0] goes
static uint32_t ring_put;               // last PUT (dwords)
static uint32_t gpu_ref;                // last REF value asked for
static int gpu_ok;

static inline uint32_t fbits(float f)
{
    union { float f; uint32_t u; } x;
    x.f = f;
    return x.u;
}

static void put(void)
{
    (void)j3_mem_read(BAR1 + RING, 4);      // posted VRAM writes land before the doorbell (xf86-video-nv WRITE_PUT)
    j3_mem_write32(R_USER_PUT, ring_cur * 4);
    ring_put = ring_cur;
}

// the card starts on a frame's commands while the Teensy is still working out the rest
#ifndef KICK_DW
#define KICK_DW 2048
#endif

static void pb_flush(void)
{
    if (!pbn)
        return;
    j3_burst32(BAR1 + RING + 4 * ring_cur, pb, (uint32_t)pbn);
    ring_cur += pbn;
    gpu_stats.dwords += pbn;
    pbn = 0;
    if (ring_cur - ring_put >= KICK_DW)
        put();
}

static void kick(void)
{
    pb_flush();
    if (ring_cur != ring_put)
        put();
}

static uint32_t rd(uint32_t a) { return j3_mem_read(a, 4); }

COLD static void report_errors(const char *why)
{
    uint32_t pf = rd(R_PFIFO_INTR), pg = rd(R_PGRAPH_INTR);
    gpu_log("@GPU %s: GET %05lX PUT %05lX REF %lu (want %lu) PFIFO_INTR %08lX DMA_STATE %08lX PGRAPH_INTR %08lX "
            "NSOURCE %08lX STATUS %08lX TRAPPED %08lX/%08lX", why, (unsigned long)rd(R_USER_GET),
            (unsigned long)(ring_put * 4), (unsigned long)rd(R_USER_REF), (unsigned long)gpu_ref, (unsigned long)pf,
            (unsigned long)rd(R_DMA_STATE), (unsigned long)pg, (unsigned long)rd(R_PGRAPH_NSRC),
            (unsigned long)rd(R_PGRAPH_STATUS), (unsigned long)rd(R_PGRAPH_ADDR), (unsigned long)rd(R_PGRAPH_DATA));
}

// wait until the pusher has fetched everything (GET == PUT); 0 on timeout
WARM static int wait_get(uint32_t timeout_us)
{
    uint32_t t0 = gpu_micros();
    while (rd(R_USER_GET) != ring_put * 4) {
        if (gpu_micros() - t0 > timeout_us)
            return 0;
        if (wait_hook)
            wait_hook();
    }
    return 1;
}

// Ring full: kick, wait for the pusher to reach PUT, JUMP back to the start (past the SKIPS NOPs). nv11.py _wrap.
WARM static void ring_wrap(void)
{
    kick();
    if (!wait_get(500000)) {
        report_errors("stuck at ring wrap");
        gpu_ok = 0;
    }
    uint32_t jump = 0x20000000u | (NV11_INIT_SKIPS * 4);
    j3_burst32(BAR1 + RING + 4 * ring_cur, &jump, 1);
    ring_cur = NV11_INIT_SKIPS;
    kick();
}

static inline uint32_t *pb_need(int n)
{
    if (ring_cur + pbn + n + 64 > RING_DW) {     // wrap with room to spare (nv11.py saw INVALID_CMD near the end)
        pb_flush();
        ring_wrap();
    }
    if (pbn + n > PB_MAX)
        pb_flush();
    uint32_t *p = pb + pbn;
    pbn += n;
    return p;
}

static inline void m1(uint32_t mthd, uint32_t v)
{
    uint32_t *p = pb_need(2);
    p[0] = (1u << 18) | mthd;
    p[1] = v;
}

WARM static void mn(uint32_t mthd, int n, const uint32_t *v)
{
    uint32_t *p = pb_need(1 + n);
    p[0] = ((uint32_t)n << 18) | mthd;
    memcpy(p + 1, v, 4 * n);
}

// ---------------------------------------------------------------- card state cache

static int prim_open;
static uint32_t st_toff, st_tfmt, st_pal;
static int st_comb, st_atest, st_rect;
static uint32_t st_rt;

WARM static void state_reset(void)
{
    prim_open = 0;
    st_toff = st_tfmt = st_pal = st_rt = 0xFFFFFFFFu;
    st_comb = st_atest = st_rect = -1;
}

static inline void prim_close(void)
{
    if (prim_open) {
        m1(M_BEGIN_END, 0);
        prim_open = 0;
    }
}

WARM static void set_comb(int mode, uint32_t color)
{
    if (mode == st_comb && mode != COMB_CONST)
        return;
    prim_close();
    uint32_t in[6] = {0x18300000, 0, 0x08200000, 0, 0, 0};       // tex0.a * 1, tex0.rgb * 1
    if (mode == COMB_TEXB)
        in[0] = 0x08300000;                                       // alpha input with RGB usage reads blue
    else if (mode == COMB_CONST) {
        in[0] = 0x11300000;                                       // const0.a * 1, const0.rgb * 1
        in[2] = 0x01200000;
        in[4] = color;
    }
    static const uint32_t out[6] = {0xC0, 0, 0xC0, 0x18000000, 0x300C0000, 0x00001C80};   // AB -> spare0; 1 stage
    if (st_comb == -1 || st_comb == COMB_CONST || mode == COMB_CONST || ((st_comb == COMB_TEXB) != (mode == COMB_TEXB)))
        mn(M_RC_IN_ALPHA, 6, in);
    if (st_comb == -1)
        mn(M_RC_OUT_ALPHA, 6, out);
    st_comb = mode;
    gpu_stats.state++;
}

// alpha test: 0 off, 1 GREATER 0 (palette alpha: index 255 transparent), 2 LESS 255 (overlay: alpha = index)
WARM static void set_atest(int mode)
{
    if (mode == st_atest)
        return;
    prim_close();
    if (mode == 1) {
        uint32_t f[2] = {0x204, 0};
        mn(M_ALPHA_FUNC, 2, f);
    } else if (mode == 2) {
        uint32_t f[2] = {0x201, 255};
        mn(M_ALPHA_FUNC, 2, f);
    }
    if ((mode != 0) != (st_atest > 0) || st_atest == -1)
        m1(M_ALPHA_ENABLE, mode != 0);
    st_atest = mode;
}

WARM static void set_tex(uint32_t off, uint32_t fmt)
{
    if (off == st_toff && fmt == st_tfmt)
        return;
    prim_close();
    if (off != st_toff)
        m1(M_TEX_OFFSET, off);
    if (fmt != st_tfmt)
        m1(M_TEX_FORMAT, fmt);
    st_toff = off;
    st_tfmt = fmt;
    gpu_stats.state++;
}

WARM static void set_pal(int level)
{
    uint32_t off = PALS + 1024u * (uint32_t)level;
    if (off == st_pal)
        return;
    prim_close();
    m1(M_TEX_PALETTE, off);
    st_pal = off;
}

// I8_RECT surfaces (overlay, status strip): always re-sent, so the texture cache never serves an old copy of a
// surface the Teensy has rewritten since (the texture-cache rule from gpu/exec)
WARM static void bind_rect(uint32_t off, int w, int h, int pitch)
{
    prim_close();
    int lw = 0, lh = 0;
    while ((1 << lw) < w) lw++;
    while ((1 << lh) < h) lh++;
    m1(M_TEX_OFFSET, off);
    m1(M_TEX_FORMAT, TF(lw, lh, FMT_I8_RECT, WRAP_CLAMP));
    m1(M_TEX_NPOT_PITCH, (uint32_t)pitch << 16);
    m1(M_TEX_NPOT_SIZE, ((uint32_t)((w + 1) & ~1) << 16) | (uint32_t)h);
    st_toff = off;
    st_tfmt = TF(lw, lh, FMT_I8_RECT, WRAP_CLAMP);
}

WARM static void set_scissor(int x, int y, int w, int h)
{
    prim_close();
    uint32_t v[2] = {((uint32_t)w << 16) | (uint32_t)x, ((uint32_t)h << 16) | (uint32_t)y};
    mn(M_RT_HORIZ, 2, v);
}

WARM static void set_target(uint32_t off)
{
    prim_close();
    for (int i = 0; i < 6; i++)                 // Mesa: "nv11 seems to get sad" without these
        m1(M_NOP, 0);
    uint32_t rt[3] = {0x100 | 0x9, (FB_PITCH << 16) | FB_PITCH, off};    // LINEAR | B8
    mn(M_RT_FORMAT, 3, rt);
    set_scissor(0, 0, 640, 480);
    m1(M_CLIP_HORIZ, (639u << 16) | 0x08000800);
    m1(M_CLIP_VERT, (479u << 16) | 0x08000800);
    st_rt = off;
}

// vertex: texcoords (normalised for POT, texels for RECT), then position (X, Y, 0, W): X/W, Y/W are pixels
static inline void vtx(float s, float t, float X, float Y, float W)
{
    uint32_t *p = pb_need(8);
    p[0] = (2u << 18) | M_TX0_2F;
    p[1] = fbits(s);
    p[2] = fbits(t);
    p[3] = (4u << 18) | M_POS_4F;
    p[4] = fbits(X);
    p[5] = fbits(Y);
    p[6] = 0;
    p[7] = fbits(W);
}

WARM static void screen_quad(float x0, float y0, float x1, float y1, float s0, float t0, float s1, float t1)
{
    prim_close();
    m1(M_BEGIN_END, PRIM_QUADS);
    vtx(s0, t0, x0, y0, 1);
    vtx(s1, t0, x1, y0, 1);
    vtx(s1, t1, x1, y1, 1);
    vtx(s0, t1, x0, y1, 1);
    m1(M_BEGIN_END, 0);
    gpu_stats.quads++;
}

// ---------------------------------------------------------------- bring-up and uploads

typedef struct { uint32_t off; uint8_t lw, lh; uint16_t w, h; } gtex_t;
static gtex_t *gt_wall, *gt_flat, *gt_sprite;
static uint32_t vram_next;

COLD static int replay_init(void)
{
    uint32_t saved[8] = {0};
    const uint32_t *op = nv11_init_ops;
    for (;; op += 4) {
        uint32_t a = op[1];
        switch (op[0]) {
        case NV11_OP_END:
            return 1;
        case NV11_OP_WR:
            j3_mem_write32(a, op[2]);
            break;
        case NV11_OP_RD:
            (void)rd(a);
            break;
        case NV11_OP_RMW:
            j3_mem_write32(a, (rd(a) & ~op[2]) | op[3]);
            break;
        case NV11_OP_POLL: {
            uint32_t t0 = gpu_micros();
            while ((rd(a) & op[2]) != op[3])
                if (gpu_micros() - t0 > 1000000) {
                    gpu_log("@GPU init: poll of %08lX timed out", (unsigned long)a);
                    return 0;
                }
            break;
        }
        case NV11_OP_BURST:
            j3_burst32(a, nv11_init_data + op[3], op[2]);
            break;
        case NV11_OP_WAIT_IDLE: {
            uint32_t t0 = gpu_micros();
            while (rd(R_USER_GET) != op[1] || rd(R_USER_REF) != op[2] || rd(R_PGRAPH_STATUS))
                if (gpu_micros() - t0 > 1000000) {
                    ring_put = op[1] / 4;
                    gpu_ref = op[2];
                    report_errors("init: channel did not go idle");
                    return 0;
                }
            break;
        }
        case NV11_OP_CHECK: {
            uint32_t pf = rd(R_PFIFO_INTR), pg = rd(R_PGRAPH_INTR);
            if (pf || pg) {
                gpu_log("@GPU init: errors latched: PFIFO_INTR %08lX PGRAPH_INTR %08lX", (unsigned long)pf,
                        (unsigned long)pg);
                j3_mem_write32(R_PFIFO_INTR, pf);
                j3_mem_write32(R_PGRAPH_INTR, pg);
                j3_mem_write32(R_PGRAPH_FIFO, 1);
            }
            break;
        }
        case NV11_OP_CHECKID: {
            uint32_t boot = rd(BAR0), size = rd(BAR0 + 0x10020C) & 0xFF000000u;
            if (((boot >> 20) & 0xFFF) != 0x011 || size < (32u << 20)) {
                gpu_log("@GPU init: PMC_BOOT_0 %08lX, VRAM %lu MB: not the NV11 with 32 MB this was made for",
                        (unsigned long)boot, (unsigned long)(size >> 20));
                return 0;
            }
            break;
        }
        case NV11_OP_SAVE:
            saved[op[2] & 7] = rd(a);
            break;
        case NV11_OP_RESTORE:
            j3_mem_write32(a, saved[op[2] & 7] & op[3]);
            break;
        }
    }
}

// the fixed state every draw relies on (init_3d leaves texturing off)
COLD static void static_state(void)
{
    state_reset();
    m1(M_TEX_FILTER, 0x11000000);               // NEAREST, NEAREST
    m1(M_TEX_MATRIX_EN, 0);
    m1(M_TEX_ENABLE, 0x40000000);
    m1(M_TEX_ENABLE + 4, 0);
    m1(M_BLEND_ENABLE, 0);
    set_comb(COMB_TEX, 0);
    set_atest(0);
}

COLD static int bring_up(void)
{
    if (!replay_init())
        return 0;
    ring_cur = ring_put = NV11_INIT_RING_CUR;
    gpu_ref = NV11_INIT_REF;
    pbn = 0;
    static_state();
    gpu_ok = 1;
    return 1;
}

static inline uint32_t compact(uint32_t v)        // every other bit (0, 2, 4, ...), packed
{
    v &= 0x55555555u;
    v = (v | (v >> 1)) & 0x33333333u;
    v = (v | (v >> 2)) & 0x0F0F0F0Fu;
    v = (v | (v >> 4)) & 0x00FF00FFu;
    return (v | (v >> 8)) & 0x0000FFFFu;
}

// Upload scratch: the software renderer's visplanes (85 KB of RAM1), idle while the GeForce draws. gpu_init runs
// between two frames (the next software frame starts with R_ClearPlanes), so no zone memory is needed: the
// linear image (up to 64 KB) and a 16 KB chunk of swizzled texels.
#define UMAX  65536
#define CHUNK 16384
static uint8_t *ubuf, *sbuf;

// a POT INDEX8 image (row-major, (1<<lw) x (1<<lh)) into VRAM, swizzled; returns its offset (128-byte aligned).
// Swizzled offset i holds texel (x, y) with the low 2k bits of i interleaving x and y (k = min(lw, lh)) and the
// rest the block index (y >> k) << (lw - k) | (x >> k) (nv11.py swizzle_offset, Mesa nv30_transfer.c swizzle2d).
COLD static uint32_t upload_index8(const uint8_t *lin, int lw, int lh)
{
    int W = 1 << lw, k = lw < lh ? lw : lh;
    uint32_t size = 1u << (lw + lh), lomask = (1u << (2 * k)) - 1, xhmask = (1u << (lw - k)) - 1;
    uint32_t off = vram_next;
    uint32_t span = (size + 127) & ~127u;
    if (off + span > TEX_END) {
        gpu_log("@GPU out of VRAM for textures");
        return 0;
    }
    vram_next += span;
    for (uint32_t base = 0; base < size; base += CHUNK) {
        uint32_t n = size - base < CHUNK ? size - base : CHUNK;
        for (uint32_t o = 0; o < n; o++) {
            uint32_t i = base + o, lo = i & lomask, hi = i >> (2 * k);
            uint32_t x = compact(lo) | (hi & xhmask) << k, y = compact(lo >> 1) | (hi >> (lw - k)) << k;
            sbuf[o] = lin[y * W + x];
        }
        if (n < 4) {
            memset(sbuf + n, TRANSPARENT, 4 - n);
            n = 4;
        }
        j3_burst32(BAR1 + off + base, (const uint32_t *)sbuf, n / 4);
        gpu_stats.upload_bytes += n;
    }
    return off;
}

COLD static int log2up(int v)
{
    int l = 0;
    while ((1 << l) < v)
        l++;
    return l;
}

// patch columns into an image (vanilla: topdelta absolute), clipped to w x h
COLD static void draw_patch(uint8_t *img, int stride, int w, int h, const patch_t *p, int ox, int oy)
{
    int pw = SHORT(p->width);
    for (int c = 0; c < pw; c++) {
        int x = ox + c;
        if (x < 0 || x >= w)
            continue;
        const column_t *col = (const column_t *)((const uint8_t *)p + LONG(p->columnofs[c]));
        while (col->topdelta != 0xFF) {
            const uint8_t *src = (const uint8_t *)col + 3;
            int y = oy + col->topdelta;
            for (int i = 0; i < col->length; i++, y++)
                if (y >= 0 && y < h)
                    img[y * stride + x] = src[i];
            col = (const column_t *)((const uint8_t *)col + col->length + 4);
        }
    }
}

// repeat the w x h corner over the whole POT image (Doom tiles walls)
COLD static void tile(uint8_t *img, int w, int h, int W, int H)
{
    for (int y = 0; y < h; y++)
        for (int x = w; x < W; x++)
            img[y * W + x] = img[y * W + x % w];
    for (int y = h; y < H; y++)
        memcpy(img + y * W, img + (y % h) * W, W);
}

#define R_MAXVISPLANES 128                // r_plane.c MAXVISPLANES
extern visplane_t visplanes[R_MAXVISPLANES];
typedef char visplanes_hold_the_upload_scratch[sizeof visplanes >= UMAX + CHUNK ? 1 : -1];

COLD static void upload_all(void)
{
    uint32_t t0 = gpu_micros();
    gpu_stats.upload_bytes = 0;
    vram_next = TEX_BASE;
    ubuf = (uint8_t *)visplanes;
    sbuf = ubuf + UMAX;

    // palettes: colormap c, index i -> A8R8G8B8 with the result index in every colour byte (B8 keeps blue)
    const uint8_t *cmap = W_CacheLumpName("COLORMAP", PU_STATIC);
    uint32_t *pal = (uint32_t *)ubuf;
    for (int c = 0; c < NPALS; c++) {
        for (int i = 0; i < 256; i++) {
            uint32_t v = cmap[(c < 34 ? c : 0) * 256 + i];
            pal[i] = (i == TRANSPARENT ? 0u : 0xFF000000u) | v * 0x010101u;
            // the fuzz effect (spectres, invisibility) darkens the picture behind the sprite, which an indexed
            // target cannot read back: a speckle of black over ~25% of the sprite's texels instead
            if (c == PAL_FUZZ)
                pal[i] = i != TRANSPARENT && (i * 40503u >> 7) % 4 == 0 ? 0xFF000000u : 0;
        }
        j3_burst32(BAR1 + PALS + 1024u * c, pal, 256);
    }

    gt_wall = Z_Malloc(sizeof(gtex_t) * numtextures, PU_STATIC, NULL);
    gt_flat = Z_Malloc(sizeof(gtex_t) * numflats, PU_STATIC, NULL);
    gt_sprite = Z_Malloc(sizeof(gtex_t) * numspritelumps, PU_STATIC, NULL);
    memset(gt_wall, 0, sizeof(gtex_t) * numtextures);
    memset(gt_flat, 0, sizeof(gtex_t) * numflats);
    memset(gt_sprite, 0, sizeof(gtex_t) * numspritelumps);

    for (int t = 0; t < numtextures; t++) {
        int w, h, n;
        R_GpuTextureInfo(t, &w, &h, &n);
        int lw = log2up(w), lh = log2up(h);
        if ((1 << (lw + lh)) > UMAX || w <= 0 || h <= 0)
            continue;
        memset(ubuf, TRANSPARENT, 1u << (lw + lh));
        for (int i = 0; i < n; i++) {
            int lump, ox, oy;
            R_GpuTexturePatch(t, i, &lump, &ox, &oy);
            draw_patch(ubuf, 1 << lw, w, h, W_CacheLumpNum(lump, PU_CACHE), ox, oy);
        }
        tile(ubuf, w, h, 1 << lw, 1 << lh);
        gt_wall[t] = (gtex_t){upload_index8(ubuf, lw, lh), (uint8_t)lw, (uint8_t)lh, (uint16_t)w, (uint16_t)h};
    }
    for (int f = 0; f < numflats; f++) {
        int lump = firstflat + f;
        if (W_LumpLength(lump) < 4096)
            continue;
        memcpy(ubuf, W_CacheLumpNum(lump, PU_CACHE), 4096);
        gt_flat[f] = (gtex_t){upload_index8(ubuf, 6, 6), 6, 6, 64, 64};
    }
    for (int s = 0; s < numspritelumps; s++) {
        const patch_t *p = W_CacheLumpNum(firstspritelump + s, PU_CACHE);
        int w = SHORT(p->width), h = SHORT(p->height);
        int lw = log2up(w), lh = log2up(h);
        if ((1 << (lw + lh)) > UMAX || w <= 0 || h <= 0)
            continue;
        memset(ubuf, TRANSPARENT, 1u << (lw + lh));
        draw_patch(ubuf, 1 << lw, w, h, p, 0, 0);
        gt_sprite[s] = (gtex_t){upload_index8(ubuf, lw, lh), (uint8_t)lw, (uint8_t)lh, (uint16_t)w, (uint16_t)h};
    }
    sbuf = ubuf = NULL;
    gpu_stats.upload_ms = (gpu_micros() - t0) / 1000;
    gpu_log("@GPU uploaded %d palettes, %d textures, %d flats, %d sprites: %lu KB of VRAM (0x%06lX-0x%06lX) in %lu ms",
            NPALS, numtextures, numflats, numspritelumps, (unsigned long)((vram_next - TEX_BASE) / 1024),
            (unsigned long)TEX_BASE, (unsigned long)vram_next, (unsigned long)gpu_stats.upload_ms);
}

COLD static void clear_vram(uint32_t off, uint32_t bytes, uint8_t v)
{
    static uint32_t z[256];
    for (int i = 0; i < 256; i++)
        z[i] = v * 0x01010101u;
    for (uint32_t a = 0; a < bytes; a += sizeof z)
        j3_burst32(BAR1 + off + a, z, (bytes - a < sizeof z ? bytes - a : sizeof z) / 4);
}

static int back;                        // buffer being drawn: 0 FB0, 1 FB1

// How a finished frame reaches the screen (gpu_set_present, serial A5 'F' on the Teensy):
//   GPU_FLIP    draw into the buffer not on screen, then point the CRTC at it (PCRTC_START): no tearing
//   GPU_COPY    draw into FB1, then copy it to FB0 (on screen) on the card: for when PCRTC_START does not move the
//               picture (render to texture, as the sprite clipping uses; may tear)
//   GPU_DIRECT  draw straight into FB0, on screen (the picture is built in view; the last resort)
#ifndef GPU_PRESENT
#define GPU_PRESENT GPU_FLIP
#endif
int gpu_present = GPU_PRESENT;

static inline uint32_t draw_buf(void)
{
    return gpu_present == GPU_FLIP ? (back ? FB1 : FB0) : gpu_present == GPU_COPY ? FB1 : FB0;
}
static uint32_t frame_no;

COLD int gpu_init(void)
{
    uint32_t t0 = gpu_micros();
    if (!bring_up()) {
        gpu_log("@GPU bring-up failed");
        return 1;
    }
    gpu_log("@GPU NV11 up (%u ops replayed) in %lu ms; ring %lu KB at VRAM 0x%06lX", (unsigned)(sizeof nv11_init_ops / 16),
            (unsigned long)((gpu_micros() - t0) / 1000), (unsigned long)(RING_DW / 256), (unsigned long)RING);
    upload_all();
    clear_vram(OVL, 320 * 200, KEY);
    clear_vram(STRIP, 640 * STRIP_H, KEY);
    clear_vram(FB1, 640 * 480, 0);
    dg_video_tex_base = BAR1 + OVL;
    dg_video_mode = DG_VIDEO_TEXTURE;
    dg_video_invalidate();
    back = 1;
    frame_no = 0;
    dg_gpu_active = 1;
    return 0;
}

COLD void gpu_shutdown(void)
{
    dg_gpu_active = 0;
    j3_mem_write32(R_PCRTC_START, FB0);
}

static int present_next = -1;           // a mode change waits for the end of the frame being drawn

COLD void gpu_set_present(int mode)
{
    present_next = mode;
}

COLD static void apply_present(int mode)
{
    gpu_present = mode;
    back = 1;
    j3_mem_write32(R_PCRTC_START, FB0);     // FB0 on screen; GPU_FLIP draws FB1 next
    dg_video_invalidate();                  // the overlay goes out whole again
    gpu_log("@GPU present: %s", mode == GPU_FLIP ? "page flip (PCRTC_START)" : mode == GPU_COPY ?
            "draw into FB1, copy to FB0 on the card" : "draw straight into FB0");
}

COLD void gpu_resume(void)
{
    dg_video_tex_base = BAR1 + OVL;
    dg_video_mode = DG_VIDEO_TEXTURE;
    dg_video_invalidate();
    back = 1;                               // gpu_shutdown left FB0 on screen: draw FB1 first
    dg_gpu_active = 1;
}

// ---------------------------------------------------------------- level: BSP parents

static int16_t *node_parent;            // parent node << 1 | which child, -1 at the root
static int16_t *ss_parent;
static int16_t *visited;
static int nvisited;

static int16_t (*node_box)[2][4];      // per node child: bounding box of the floor area below it (BOXTOP.. order)
static void level_boxes(void);

COLD void gpu_level_setup(void)
{
    node_parent = Z_Malloc(sizeof(int16_t) * (numnodes ? numnodes : 1), PU_LEVEL, NULL);
    ss_parent = Z_Malloc(sizeof(int16_t) * numsubsectors, PU_LEVEL, NULL);
    visited = Z_Malloc(sizeof(int16_t) * numsubsectors, PU_LEVEL, NULL);
    for (int i = 0; i < numnodes; i++)
        node_parent[i] = -1;
    for (int i = 0; i < numsubsectors; i++)
        ss_parent[i] = -1;
    for (int i = 0; i < numnodes; i++)
        for (int c = 0; c < 2; c++) {
            unsigned ch = nodes[i].children[c];
            if (ch & NF_SUBSECTOR)
                ss_parent[ch & ~NF_SUBSECTOR] = (int16_t)(i << 1 | c);
            else
                node_parent[ch] = (int16_t)(i << 1 | c);
        }
    nvisited = 0;
    level_boxes();
}

// ---------------------------------------------------------------- view

typedef struct { float d, l, h, s, t; } vtx_t;     // view space (depth, right, up) + texcoords in texels
#define MAXV 64
#define NEAR 1.0f

static float v_x, v_y, v_z, v_cos, v_sin, v_ang;
static float s_cx, s_cy, s_fx, s_fy, s_kx, s_ky;
static int win_x, win_y, win_w, win_h;
static float k_wall;                    // wall light index = k_wall / depth (Doom: scale >> LIGHTSCALESHIFT)
static int fixed_level;                 // >= 0 with fixedcolormap (invulnerability, light amp)
static int view_drawn;

static inline float fx2f(fixed_t v) { return (float)v * (1.0f / 65536.0f); }

static inline int lt_level(const lighttable_t *cm) { return (int)((cm - colormaps) >> 8); }

static inline int clampi(int v, int lo, int hi) { return v < lo ? lo : v > hi ? hi : v; }

static int wall_level(int lightnum, float d)
{
    if (fixed_level >= 0)
        return fixed_level;
    int j = d > 0 ? (int)(k_wall / d) : MAXLIGHTSCALE - 1;
    return lt_level(scalelight[clampi(lightnum, 0, LIGHTLEVELS - 1)][clampi(j, 0, MAXLIGHTSCALE - 1)]);
}

static int flat_level(int lightnum, float d)
{
    if (fixed_level >= 0)
        return fixed_level;
    int j = (int)(d * (1.0f / 16));
    return lt_level(zlight[clampi(lightnum, 0, LIGHTLEVELS - 1)][clampi(j, 0, MAXLIGHTZ - 1)]);
}

void gpu_view_begin(void)
{
    nvisited = 0;
}

void gpu_visit_subsector(int num)
{
    if (visited && nvisited < numsubsectors)
        visited[nvisited++] = (int16_t)num;
}

// keep a*d + b*l + c*h + e >= 0
static int clip(const vtx_t *in, int n, vtx_t *out, float a, float b, float c, float e)
{
    int m = 0;
    for (int i = 0; i < n; i++) {
        const vtx_t *p = &in[i], *q = &in[i + 1 == n ? 0 : i + 1];
        float fp = a * p->d + b * p->l + c * p->h + e, fq = a * q->d + b * q->l + c * q->h + e;
        if (fp >= 0 && m < MAXV)
            out[m++] = *p;
        if ((fp >= 0) != (fq >= 0) && m < MAXV) {
            float t = fp / (fp - fq);
            vtx_t *o = &out[m++];
            o->d = p->d + t * (q->d - p->d);
            o->l = p->l + t * (q->l - p->l);
            o->h = p->h + t * (q->h - p->h);
            o->s = p->s + t * (q->s - p->s);
            o->t = p->t + t * (q->t - p->t);
        }
    }
    return m;
}

// the view frustum (with a margin past the scissor) and the near plane
static int frustum(vtx_t *v, int n, vtx_t *tmp)
{
    n = clip(v, n, tmp, 1, 0, 0, -NEAR);
    n = clip(tmp, n, v, s_kx, -1, 0, 0);
    n = clip(v, n, tmp, s_kx, 1, 0, 0);
    n = clip(tmp, n, v, s_ky, 0, -1, 0);
    n = clip(v, n, tmp, s_ky, 0, 1, 0);
    memcpy(v, tmp, sizeof(vtx_t) * n);
    return n;
}

// perspective-correct polygon: X = cx*d + l*fx, Y = cy*d - h*fy, W = d (exact on the card: doom_probe.py persp)
static void emit(const vtx_t *v, int n, float ss, float ts)
{
    if (n < 3)
        return;
    if (n == 4) {
        if (prim_open != PRIM_QUADS) {
            prim_close();
            m1(M_BEGIN_END, PRIM_QUADS);
            prim_open = PRIM_QUADS;
        }
        gpu_stats.quads++;
    } else {
        prim_close();
        m1(M_BEGIN_END, PRIM_POLYGON);
        gpu_stats.polys++;
    }
    for (int i = 0; i < n; i++)
        vtx(v[i].s * ss, v[i].t * ts, s_cx * v[i].d + v[i].l * s_fx, s_cy * v[i].d - v[i].h * s_fy, v[i].d);
    if (n != 4)
        m1(M_BEGIN_END, 0);
}

WARM static void bind_gtex(const gtex_t *g, int wrap)
{
    set_tex(g->off, TF(g->lw, g->lh, FMT_INDEX8, wrap));
}

// ---- sky: Doom's columns, (viewangle + xtoviewangle[x]) >> ANGLETOSKYSHIFT, piecewise linear in 8 strips

// Doom samples a wall's column at the column's left edge and its rows at their top edge (floors: row centres); a
// card samples at pixel centres. Moving the view by these (640x480 pixels: half a Doom column, a quarter of a Doom
// row) puts the card's samples where Doom's are: 66 -> 77% of Doom's pixels identical in the attract demos.
#ifndef PIX_DX
#define PIX_DX 1.0f
#define PIX_DY 0.6f
#endif
#ifndef SKY_STRIPS
#define SKY_STRIPS 8
#endif

WARM static void sky_tc(float px, float py, float *s, float *t)
{
    float cx = (float)centerx;
    float xd = (px - PIX_DX) * 0.5f - (float)viewwindowx;
    float ang = v_ang + atanf((cx - xd) / cx);
    *s = ang * (1024.0f / 6.2831853f) / 256.0f;
    float yd = (py - PIX_DY) * (1.0f / 2.4f) - (float)viewwindowy;
    *t = (100.0f + (yd - (float)centery) * (320.0f / (float)scaledviewwidth)) / 128.0f;
}

WARM static void emit_sky(vtx_t *v, int n)
{
    if (n < 3 || skytexture < 0 || !gt_wall[skytexture].off)
        return;
    bind_gtex(&gt_wall[skytexture], WRAP_REPEAT);
    set_pal(0);
    set_atest(0);
    float px[MAXV], py[MAXV], xmin = 1e9f, xmax = -1e9f;
    for (int i = 0; i < n; i++) {
        float iw = 1.0f / v[i].d;
        px[i] = s_cx + v[i].l * s_fx * iw;
        py[i] = s_cy - v[i].h * s_fy * iw;
        if (px[i] < xmin) xmin = px[i];
        if (px[i] > xmax) xmax = px[i];
    }
    float sw = (float)win_w / SKY_STRIPS;
    for (int k = 0; k < SKY_STRIPS; k++) {
        float a = win_x + k * sw, b = a + sw;
        if (k == 0) a = -1e9f;
        if (k == SKY_STRIPS - 1) b = 1e9f;
        if (b <= xmin || a >= xmax)
            continue;
        // clip the projected polygon to a <= x <= b (as vtx_t with d = x, l = y)
        vtx_t p[MAXV], q[MAXV];
        for (int i = 0; i < n; i++)
            p[i] = (vtx_t){px[i], py[i], 0, 0, 0};
        int m = clip(p, n, q, 1, 0, 0, -a);
        m = clip(q, m, p, -1, 0, 0, b);
        if (m < 3)
            continue;
        prim_close();
        m1(M_BEGIN_END, PRIM_POLYGON);
        for (int i = 0; i < m; i++) {
            float s, t;
            sky_tc(p[i].d, p[i].l, &s, &t);
            if (gpu_debug & 32)
                gpu_log("sky %d: %.1f %.1f  st %.3f %.3f  tex %d off %x", k, p[i].d, p[i].l, s, t, skytexture, gt_wall[skytexture].off);
            vtx(s, t, p[i].d, p[i].l, 1);
        }
        m1(M_BEGIN_END, 0);
        gpu_stats.polys++;
        gpu_sky_polys++;
    }
}

// ---- floors and ceilings

typedef struct { float x, y; } p2_t;

WARM static int clip2(const p2_t *in, int n, p2_t *out, float px, float py, float dx, float dy, int keep_neg)
{
    int m = 0;
    for (int i = 0; i < n; i++) {
        const p2_t *p = &in[i], *q = &in[i + 1 == n ? 0 : i + 1];
        float fp = (p->x - px) * dy - (p->y - py) * dx, fq = (q->x - px) * dy - (q->y - py) * dx;
        if (keep_neg) {
            fp = -fp;
            fq = -fq;
        }
        if (fp >= 0 && m < MAXV)
            out[m++] = *p;
        if ((fp >= 0) != (fq >= 0) && m < MAXV) {
            float t = fp / (fp - fq);
            out[m++] = (p2_t){p->x + t * (q->x - p->x), p->y + t * (q->y - p->y)};
        }
    }
    return m;
}

// the subsector's convex polygon: the root's box cut by every partition on the way down and by its own segs
WARM static int carve(int ss, p2_t *out)
{
    p2_t a[MAXV], b[MAXV];
    int n;
    if (numnodes) {
        const node_t *root = &nodes[numnodes - 1];
        float t = fx2f(GMAX(root->bbox[0][BOXTOP], root->bbox[1][BOXTOP])) + 64;
        float bo = fx2f(GMIN(root->bbox[0][BOXBOTTOM], root->bbox[1][BOXBOTTOM])) - 64;
        float l = fx2f(GMIN(root->bbox[0][BOXLEFT], root->bbox[1][BOXLEFT])) - 64;
        float r = fx2f(GMAX(root->bbox[0][BOXRIGHT], root->bbox[1][BOXRIGHT])) + 64;
        a[0] = (p2_t){l, bo};
        a[1] = (p2_t){l, t};
        a[2] = (p2_t){r, t};
        a[3] = (p2_t){r, bo};
        n = 4;
    } else {
        a[0] = (p2_t){-32768, -32768};
        a[1] = (p2_t){-32768, 32767};
        a[2] = (p2_t){32767, 32767};
        a[3] = (p2_t){32767, -32768};
        n = 4;
    }
    p2_t *cur = a, *nxt = b;
    for (int p = ss_parent ? ss_parent[ss] : -1; p >= 0 && n >= 3; p = node_parent[p >> 1]) {
        const node_t *nd = &nodes[p >> 1];
        // side 0 (children[0], front): (x - nx) * ndy - (y - ny) * ndx > 0 (R_PointOnSide)
        n = clip2(cur, n, nxt, fx2f(nd->x), fx2f(nd->y), fx2f(nd->dx), fx2f(nd->dy), p & 1);
        p2_t *sw = cur; cur = nxt; nxt = sw;
    }
    const subsector_t *sub = &subsectors[ss];
    for (int i = 0; i < sub->numlines && n >= 3; i++) {
        const seg_t *sg = &segs[sub->firstline + i];
        float x1 = fx2f(sg->v1->x), y1 = fx2f(sg->v1->y);
        n = clip2(cur, n, nxt, x1, y1, fx2f(sg->v2->x) - x1, fx2f(sg->v2->y) - y1, 0);
        p2_t *sw = cur; cur = nxt; nxt = sw;
    }
    // drop corners that lie on a straight edge (within 0.01 units: what clipping by a partition that ends up
    // along an edge leaves behind), 9% of them: each costs 8 dwords in every light band
    int m = 0;
    for (int i = 0; i < n; i++) {
        const p2_t *a = m ? &out[m - 1] : &cur[n - 1], *b = &cur[i], *c = &cur[i + 1 == n ? 0 : i + 1];
        float cr = (b->x - a->x) * (c->y - a->y) - (b->y - a->y) * (c->x - a->x);
        float l2 = (c->x - a->x) * (c->x - a->x) + (c->y - a->y) * (c->y - a->y);
        if (cr * cr > 1e-4f * l2)
            out[m++] = *b;
    }
    return m;
}

// Doom's node boxes bound the segs below a node, and R_RenderBSPNode skips a child whose box is hidden. A
// subsector whose segs are all out of view (or face away) is then never visited, although its floor can be in full
// view: the software renderer fills that floor from the visplanes of other walls, but this renderer draws floors per
// subsector. So in GPU mode the walk tests boxes around the subsectors' floor polygons instead (gpu_node_bbox).
COLD static void level_boxes(void)
{
    node_box = numnodes ? Z_Malloc(sizeof(*node_box) * numnodes, PU_LEVEL, NULL) : NULL;
    for (int i = 0; i < numnodes; i++)              // children come before their parents in the node list
        for (int c = 0; c < 2; c++) {
            unsigned ch = nodes[i].children[c];
            int16_t *b = node_box[i][c];
            if (ch & NF_SUBSECTOR) {
                p2_t poly[MAXV];
                int n = carve(ch & ~NF_SUBSECTOR, poly);
                float t = -1e9f, bo = 1e9f, l = 1e9f, r = -1e9f;
                for (int k = 0; k < n; k++) {
                    t = GMAX(t, poly[k].y);
                    bo = GMIN(bo, poly[k].y);
                    l = GMIN(l, poly[k].x);
                    r = GMAX(r, poly[k].x);
                }
                if (n < 3) {                        // nothing: Doom's own box
                    b[BOXTOP] = nodes[i].bbox[c][BOXTOP] >> FRACBITS;
                    b[BOXBOTTOM] = nodes[i].bbox[c][BOXBOTTOM] >> FRACBITS;
                    b[BOXLEFT] = nodes[i].bbox[c][BOXLEFT] >> FRACBITS;
                    b[BOXRIGHT] = nodes[i].bbox[c][BOXRIGHT] >> FRACBITS;
                } else {
                    b[BOXTOP] = (int16_t)ceilf(t + 1);
                    b[BOXBOTTOM] = (int16_t)floorf(bo - 1);
                    b[BOXLEFT] = (int16_t)floorf(l - 1);
                    b[BOXRIGHT] = (int16_t)ceilf(r + 1);
                }
            } else {
                const int16_t *x = node_box[ch][0], *y = node_box[ch][1];
                b[BOXTOP] = GMAX(x[BOXTOP], y[BOXTOP]);
                b[BOXBOTTOM] = GMIN(x[BOXBOTTOM], y[BOXBOTTOM]);
                b[BOXLEFT] = GMIN(x[BOXLEFT], y[BOXLEFT]);
                b[BOXRIGHT] = GMAX(x[BOXRIGHT], y[BOXRIGHT]);
            }
        }
}

WARM int *gpu_node_bbox(int node, int side)
{
    static fixed_t box[4];
    if (!node_box)
        return nodes[node].bbox[side];
    for (int k = 0; k < 4; k++)
        box[k] = (fixed_t)node_box[node][side][k] << FRACBITS;
    return box;
}

#ifndef __arm__
void gpu_dump_carve(const char *path)
{
    FILE *f = fopen(path, "w");
    for (int ss = 0; ss < numsubsectors; ss++) {
        p2_t poly[MAXV];
        int n = carve(ss, poly);
        fprintf(f, "%d %d", ss, n);
        for (int i = 0; i < n; i++)
            fprintf(f, " %.1f %.1f", poly[i].x, poly[i].y);
        fprintf(f, "\n");
    }
    for (int ss = 0; ss < numsubsectors; ss++)
        for (int i = 0; i < subsectors[ss].numlines; i++) {
            const seg_t *sg = &segs[subsectors[ss].firstline + i];
            fprintf(f, "seg %d %.1f %.1f %.1f %.1f %d\n", ss, fx2f(sg->v1->x), fx2f(sg->v1->y), fx2f(sg->v2->x),
                    fx2f(sg->v2->y), (int)(sg->frontsector - sectors));
        }
    fprintf(f, "view %f %f %f %f\n", v_x, v_y, v_cos, v_sin);
    for (int i = 0; i < nvisited; i++)
        fprintf(f, "visited %d\n", visited[i]);
    fclose(f);
}
#endif

WARM static void draw_plane(const p2_t *poly, int n, fixed_t height, int pic, int lightlevel)
{
    vtx_t v[MAXV], w[MAXV], tmp[MAXV];
    float h = fx2f(height) - v_z;
    for (int i = 0; i < n; i++) {
        float dx = poly[i].x - v_x, dy = poly[i].y - v_y;
        v[i] = (vtx_t){dx * v_cos + dy * v_sin, dx * v_sin - dy * v_cos, h, poly[i].x, -poly[i].y};
    }
    n = clip(v, n, tmp, 1, 0, 0, -NEAR);
    if (n < 3)
        return;
    if (pic == skyflatnum) {
        memcpy(v, tmp, sizeof(vtx_t) * n);
        n = frustum(v, n, tmp);
        emit_sky(v, n);
        return;
    }
    const gtex_t *g = &gt_flat[flattranslation[pic]];
    if (!g->off)
        return;
    bind_gtex(g, WRAP_REPEAT);
    set_atest(0);
    int lightnum = (lightlevel >> LIGHTSEGSHIFT) + extralight;
    float dmin = 1e30f, dmax = 0;
    for (int i = 0; i < n; i++) {
        if (tmp[i].d < dmin) dmin = tmp[i].d;
        if (tmp[i].d > dmax) dmax = tmp[i].d;
    }
    // depth bands of constant colormap: Doom's zlight index is depth / 16
    float lo = dmin;
    int level = flat_level(lightnum, dmin);
    int jhi = clampi((int)(dmax / 16), 0, MAXLIGHTZ - 1);
    for (int j = clampi((int)(dmin / 16) + 1, 1, MAXLIGHTZ); ; j++) {
        float hi;
        int nl = level;
        if (fixed_level >= 0 || j > jhi) {
            hi = 1e30f;
        } else {
            nl = flat_level(lightnum, 16.0f * j + 0.5f);
            if (nl == level)
                continue;
            hi = 16.0f * j;
        }
        int m = clip(tmp, n, w, 1, 0, 0, -lo);
        m = clip(w, m, v, -1, 0, 0, hi);
        if (m >= 3) {
            m = frustum(v, m, w);
            if (m >= 3) {
                set_pal(level);
                emit(v, m, 1.0f / 64, 1.0f / 64);
            }
        }
        if (hi >= 1e29f)
            break;
        lo = hi;
        level = nl;
    }
}

// ---- walls

typedef struct { float d, l, u; } wp_t;     // a wall end in view space, with its texture column

// one wall piece between world heights zb..zt, texture top at world height T (row = T - z)
WARM static void wall_piece(const wp_t *a, const wp_t *b, int texnum, float zb, float zt, float T, int lightnum, int masked)
{
    if (zt <= zb || texnum <= 0 || texnum >= numtextures)
        return;
    const gtex_t *g = &gt_wall[texnum];
    if (!g->off)
        return;
    bind_gtex(g, WRAP_REPEAT);
    set_atest(masked ? 1 : 0);
    float ss = 1.0f / (1 << g->lw), ts = 1.0f / (1 << g->lh);
    float hb = zb - v_z, ht = zt - v_z, vb = T - zb, vt = T - zt;
    // split where the colormap changes: Doom's index is (centerx << detailshift) * 16 / depth
    float ts_[2 + MAXLIGHTSCALE];
    int lv[2 + MAXLIGHTSCALE];
    int nt = 0;
    ts_[nt] = 0;
    lv[nt++] = wall_level(lightnum, a->d);
    if (fixed_level < 0 && fabsf(b->d - a->d) > 1e-3f) {
        float dmin = a->d < b->d ? a->d : b->d, dmax = a->d < b->d ? b->d : a->d;
        int jlo = clampi((int)(k_wall / dmax), 0, MAXLIGHTSCALE - 1);
        int jhi = clampi((int)(k_wall / dmin), 0, MAXLIGHTSCALE - 1);
        // boundaries at depth k_wall / j, in the order met going from a to b
        for (int k = 1; k <= jhi - jlo && nt < 1 + MAXLIGHTSCALE; k++) {
            int j = a->d > b->d ? jlo + k : jhi - k + 1;   // a far: j grows toward b; a near: j shrinks
            int l0 = lt_level(scalelight[clampi(lightnum, 0, LIGHTLEVELS - 1)][j - 1]);
            int l1 = lt_level(scalelight[clampi(lightnum, 0, LIGHTLEVELS - 1)][j]);
            if (l0 == l1)
                continue;
            float t = (k_wall / j - a->d) / (b->d - a->d);
            if (t <= ts_[nt - 1] || t >= 1)
                continue;
            ts_[nt] = t;
            lv[nt++] = a->d > b->d ? l1 : l0;
        }
    }
    ts_[nt] = 1;
    for (int i = 0; i < nt; i++) {
        float t0 = ts_[i], t1 = ts_[i + 1];
        float d0 = a->d + t0 * (b->d - a->d), l0 = a->l + t0 * (b->l - a->l), u0 = a->u + t0 * (b->u - a->u);
        float d1 = a->d + t1 * (b->d - a->d), l1 = a->l + t1 * (b->l - a->l), u1 = a->u + t1 * (b->u - a->u);
        vtx_t v[MAXV], tmp[MAXV];
        v[0] = (vtx_t){d0, l0, hb, u0, vb};
        v[1] = (vtx_t){d1, l1, hb, u1, vb};
        v[2] = (vtx_t){d1, l1, ht, u1, vt};
        v[3] = (vtx_t){d0, l0, ht, u0, vt};
        int n = frustum(v, 4, tmp);
        if (n >= 3) {
            set_pal(lv[i]);
            emit(v, n, ss, ts);
        }
    }
}

// Above a wall whose front sector has a sky ceiling, Doom shows sky all the way up (the ceiling visplane is marked
// from the wall's top): a sky "wall" from z to far above, in screen-space sky coordinates
WARM static void sky_above(const wp_t *a, const wp_t *b, float z)
{
    vtx_t v[MAXV], tmp[MAXV];
    float h0 = z - v_z, h1 = h0 + 32768;
    v[0] = (vtx_t){a->d, a->l, h0, 0, 0};
    v[1] = (vtx_t){b->d, b->l, h0, 0, 0};
    v[2] = (vtx_t){b->d, b->l, h1, 0, 0};
    v[3] = (vtx_t){a->d, a->l, h1, 0, 0};
    int n = frustum(v, 4, tmp);
    emit_sky(v, n);
}

// a seg's ends in view space (clipped to the near plane), with their texture columns; 0 if it faces away or is
// behind the viewer
WARM static int seg_ends(const seg_t *sg, wp_t *a, wp_t *b)
{
    float x1 = fx2f(sg->v1->x), y1 = fx2f(sg->v1->y), x2 = fx2f(sg->v2->x), y2 = fx2f(sg->v2->y);
    // the front (right) side faces us?
    if ((v_x - x1) * (y2 - y1) - (v_y - y1) * (x2 - x1) <= 0)
        return 0;
    float u0 = fx2f(sg->offset + sg->sidedef->textureoffset);
    float len = sqrtf((x2 - x1) * (x2 - x1) + (y2 - y1) * (y2 - y1));
    *a = (wp_t){(x1 - v_x) * v_cos + (y1 - v_y) * v_sin, (x1 - v_x) * v_sin - (y1 - v_y) * v_cos, u0};
    *b = (wp_t){(x2 - v_x) * v_cos + (y2 - v_y) * v_sin, (x2 - v_x) * v_sin - (y2 - v_y) * v_cos, u0 + len};
    if (a->d < NEAR && b->d < NEAR)
        return 0;
    if (a->d < NEAR || b->d < NEAR) {           // clip the segment to the near plane
        float t = (NEAR - a->d) / (b->d - a->d);
        wp_t c = {NEAR, a->l + t * (b->l - a->l), a->u + t * (b->u - a->u)};
        if (a->d < NEAR) *a = c; else *b = c;
    }
    return 1;
}

WARM static int seg_lightnum(const seg_t *sg)
{
    int lightnum = (sg->frontsector->lightlevel >> LIGHTSEGSHIFT) + extralight;
    if (sg->v1->y == sg->v2->y)
        lightnum--;
    else if (sg->v1->x == sg->v2->x)
        lightnum++;
    return lightnum;
}

// the masked middle texture of a two-sided line: once, in the opening
WARM static void draw_masked(const seg_t *sg, const wp_t *a, const wp_t *b)
{
    const side_t *side = sg->sidedef;
    const sector_t *front = sg->frontsector, *backs = sg->backsector;
    int tex = texturetranslation[side->midtexture];
    float high = fx2f(backs->ceilingheight), low = fx2f(backs->floorheight);
    float ob = GMAX(fx2f(front->floorheight), low), ot = GMIN(fx2f(front->ceilingheight), high);
    float T = (sg->linedef->flags & ML_DONTPEGBOTTOM) ? ob + fx2f(textureheight[tex]) : ot;
    T += fx2f(side->rowoffset);
    float zt = T < ot ? T : ot, zb = T - gt_wall[tex].h > ob ? T - gt_wall[tex].h : ob;
    wall_piece(a, b, tex, zb, zt, T, seg_lightnum(sg), 1);
}

WARM static void draw_seg(const seg_t *sg)
{
    wp_t a, b;
    if (!seg_ends(sg, &a, &b))
        return;
    const side_t *side = sg->sidedef;
    const line_t *line = sg->linedef;
    const sector_t *front = sg->frontsector, *backs = sg->backsector;
    int lightnum = seg_lightnum(sg);
    float top = fx2f(front->ceilingheight), bottom = fx2f(front->floorheight), row = fx2f(side->rowoffset);
    if (!backs) {
        int tex = texturetranslation[side->midtexture];
        float T = (line->flags & ML_DONTPEGBOTTOM) ? bottom + fx2f(textureheight[side->midtexture]) : top;
        if (side->midtexture)
            wall_piece(&a, &b, tex, bottom, top, T + row, lightnum, 0);
        if (front->ceilingpic == skyflatnum)
            sky_above(&a, &b, top);
        return;
    }
    float high = fx2f(backs->ceilingheight), low = fx2f(backs->floorheight);
    if (front->ceilingpic == skyflatnum && backs->ceilingpic == skyflatnum)
        top = high;                              // Doom's hack for height changes in outdoor areas
    if (front->ceilingpic == skyflatnum)
        sky_above(&a, &b, top);
    if (high < top && side->toptexture) {
        float T = (line->flags & ML_DONTPEGTOP) ? top : high + fx2f(textureheight[side->toptexture]);
        wall_piece(&a, &b, texturetranslation[side->toptexture], high > bottom ? high : bottom, top, T + row,
                   lightnum, 0);
    }
    if (low > bottom && side->bottomtexture) {
        float T = (line->flags & ML_DONTPEGBOTTOM) ? top : low;
        wall_piece(&a, &b, texturetranslation[side->bottomtexture], bottom, low < top ? low : top, T + row,
                   lightnum, 0);
    }
    if (side->midtexture)
        draw_masked(sg, &a, &b);
}

// ---- sprites
//
// Doom draws sprites after the whole world, far to near, each clipped column by column by the silhouettes of the
// drawsegs (visible wall ranges) in front of it (R_DrawSprite). Here: the world is drawn first, then the part of the
// back buffer the clipped sprites cover is copied to WORLD (a render-to-texture copy on the card), and each sprite
// is drawn whole and then covered again, where Doom's silhouettes would have clipped it, by screen-space polygons
// textured 1:1 from WORLD. The silhouettes are Doom's: solid walls and closed doors hide whole columns, steps and
// ceiling drops hide what is below / above the line of the opening, with Doom's tests for which drawsegs are in
// front of a sprite (scale, then R_PointOnSegSide) and when a silhouette applies (bsilheight / tsilheight). Masked
// middle textures in front of a sprite are drawn over it again, inside its rectangle. No depth buffer.

typedef struct { const vissprite_t *vis; float d; float x0, y0, x1, y1; } spr_t;   // rect: pixels, in the view
static spr_t sprs[MAXVISSPRITES];
static int nsprs;

static inline float fminv(float a, float b) { return a < b ? a : b; }
static inline float fmaxv(float a, float b) { return a > b ? a : b; }

// a screen-space polygon (d = X, l = Y) textured 1:1 from the bound RECT surface
WARM static void emit_screen(const vtx_t *v, int n)
{
    if (n < 3)
        return;
    if (n == 4) {
        if (prim_open != PRIM_QUADS) {
            prim_close();
            m1(M_BEGIN_END, PRIM_QUADS);
            prim_open = PRIM_QUADS;
        }
        gpu_stats.quads++;
    } else {
        prim_close();
        m1(M_BEGIN_END, PRIM_POLYGON);
        gpu_stats.polys++;
    }
    for (int i = 0; i < n; i++)
        vtx(v[i].d, v[i].l, v[i].d, v[i].l, 1);
    if (n != 4)
        m1(M_BEGIN_END, 0);
}

static inline float scr_x(const wp_t *p) { return s_cx + p->l * s_fx / p->d; }

// what of a drawseg hides a sprite: 0 nothing, else the polygons of the hidden part (clipped to the sprite's
// rectangle) in out[], counts in nv[] (up to 2), and *masked = 1 if its masked middle texture is in front
#define CLIPV 8                         // a rectangle cut by one line: 5 corners at most
WARM static int sprite_clip_seg(const spr_t *sp, const drawseg_t *ds, vtx_t out[2][CLIPV], int nv[2], int *masked)
{
    const vissprite_t *vis = sp->vis;
    *masked = 0;
    const seg_t *sg = ds->curline;
    const sector_t *front = sg->frontsector, *backs = sg->backsector;
    int has_masked = backs && sg->sidedef->midtexture;
    // Doom's silhouette (R_StoreWallRange)
    int sil = 0, bfull = 0, tfull = 0;
    fixed_t bsil = INT_MAX, tsil = INT_MIN;
    if (!backs) {
        sil = 3;
        bfull = tfull = 1;
    } else {
        if (front->floorheight > backs->floorheight) {
            sil = 1;
            bsil = front->floorheight;
        } else if (backs->floorheight > viewz) {
            sil = 1;
            bsil = INT_MAX;
        }
        if (front->ceilingheight < backs->ceilingheight) {
            sil |= 2;
            tsil = front->ceilingheight;
        } else if (backs->ceilingheight < viewz) {
            sil |= 2;
            tsil = INT_MIN;
        }
        if (backs->ceilingheight <= front->floorheight) {
            bfull = 1;
            bsil = INT_MAX;
            sil |= 1;
        }
        if (backs->floorheight >= front->ceilingheight) {
            tfull = 1;
            tsil = INT_MIN;
            sil |= 2;
        }
    }
    if (!sil && !has_masked)
        return 0;
    if (ds->x1 > vis->x2 || ds->x2 < vis->x1)
        return 0;
    wp_t a, b;
    if (!seg_ends(sg, &a, &b))
        return 0;
    // in front of the sprite? Doom compares the seg's scale at the ends of its visible range with the sprite's,
    // then asks which side of the seg the sprite is on. Scale is 1/depth, affine in screen x along the seg.
    float xa = scr_x(&a), xb = scr_x(&b), ia = 1 / a.d, ib = 1 / b.d;
    float c1 = 2.0f * (viewwindowx + ds->x1) + PIX_DX, c2 = 2.0f * (viewwindowx + ds->x2) + PIX_DX;  // columns' left edges
    float i1 = ia, i2 = ib;
    if (fabsf(xb - xa) > 1e-3f) {
        i1 = ia + (c1 - xa) / (xb - xa) * (ib - ia);
        i2 = ia + (c2 - xa) / (xb - xa) * (ib - ia);
    }
    float hi = fmaxv(i1, i2), lo = fminv(i1, i2), isp = 1 / sp->d;
    if (hi < isp || (lo < isp && !R_PointOnSegSide(vis->gx, vis->gy, (seg_t *)sg)))
        return 0;                               // behind the sprite
    *masked = has_masked;
    if (vis->gz >= bsil)
        sil &= ~1;
    if (vis->gzt <= tsil)
        sil &= ~2;
    if (!sil)
        return *masked;
    // the seg's columns (its whole projection: where it is hidden, WORLD has what hides it) within the rectangle
    vtx_t r[CLIPV], tmp[CLIPV];
    float X0 = fmaxv(sp->x0, fminv(xa, xb)), X1 = fminv(sp->x1, fmaxv(xa, xb));
    if (X1 <= X0)
        return *masked;
    r[0] = (vtx_t){X0, sp->y0, 0, 0, 0};
    r[1] = (vtx_t){X1, sp->y0, 0, 0, 0};
    r[2] = (vtx_t){X1, sp->y1, 0, 0, 0};
    r[3] = (vtx_t){X0, sp->y1, 0, 0, 0};
    nv[0] = nv[1] = 0;
    if (((sil & 1) && bfull) || ((sil & 2) && tfull)) {
        memcpy(out[0], r, sizeof(vtx_t) * 4);
        nv[0] = 4;
        return 1;
    }
    // the line of the opening at height z: Y = s_cy - (z - v_z) * s_fy / d, d along the seg
    float top = fx2f(front->ceilingheight), high = fx2f(backs->ceilingheight);
    if (front->ceilingpic == skyflatnum && backs->ceilingpic == skyflatnum)
        top = high;
    float zl[2] = {fmaxv(fx2f(front->floorheight), fx2f(backs->floorheight)), fminv(top, high)};
    for (int k = 0; k < 2; k++) {
        if (!(sil & (1 << k)))
            continue;
        float h = zl[k] - v_z;
        float ya = s_cy - h * s_fy * ia, yb = s_cy - h * s_fy * ib;
        // keep the side below the line (k = 0) or above it (k = 1): sign * ((xb - xa) (Y - ya) - (yb - ya) (X - xa)) >= 0
        float sgn = (xb >= xa ? 1.0f : -1.0f) * (k ? -1.0f : 1.0f);
        float A = -sgn * (yb - ya), B = sgn * (xb - xa), E = -A * xa - B * ya;
        if (fabsf(xb - xa) < 1e-3f) {           // seen edge-on: a horizontal line at the nearer end
            float y = ia > ib ? ya : yb;
            A = 0;
            B = k ? -1.0f : 1.0f;
            E = -B * y;
        }
        int n = clip(r, 4, tmp, A, B, 0, E);
        if (n >= 3) {
            memcpy(out[k], tmp, sizeof(vtx_t) * n);
            nv[k] = n;
        }
    }
    return 1;
}

WARM static void draw_sprite(const spr_t *sp)
{
    const vissprite_t *vis = sp->vis;
    const gtex_t *g = &gt_sprite[vis->patch];
    float gx = fx2f(vis->gx) - v_x, gy = fx2f(vis->gy) - v_y;
    float d = sp->d, l = gx * v_sin - gy * v_cos;
    float left = l - fx2f(spriteoffset[vis->patch]), right = left + fx2f(spritewidth[vis->patch]);
    float top = fx2f(vis->gzt) - v_z, bot = top - g->h;
    float s0 = 0, s1 = g->w;
    if (vis->xiscale < 0) {
        s0 = g->w;
        s1 = 0;
    }
    int level = vis->colormap ? lt_level(vis->colormap) : PAL_FUZZ;
    vtx_t v[MAXV], tmp[MAXV];
    vtx_t q[4] = {{d, left, bot, s0, g->h}, {d, right, bot, s1, g->h}, {d, right, top, s1, 0}, {d, left, top, s0, 0}};
    memcpy(v, q, sizeof q);
    int n = frustum(v, 4, tmp);
    if (n < 3)
        return;
    bind_gtex(g, WRAP_CLAMP);
    set_atest(1);
    set_pal(level);
    emit(v, n, 1.0f / (1 << g->lw), 1.0f / (1 << g->lh));
    gpu_stats.sprites++;
}

// the sprite's rectangle on screen (pixels, within the view); 0 if it is not on screen
WARM static int sprite_rect(spr_t *sp)
{
    const vissprite_t *vis = sp->vis;
    const gtex_t *g = &gt_sprite[vis->patch];
    if (!g->off)
        return 0;
    float gx = fx2f(vis->gx) - v_x, gy = fx2f(vis->gy) - v_y;
    float l = gx * v_sin - gy * v_cos, k = s_fx / sp->d;
    float left = l - fx2f(spriteoffset[vis->patch]), right = left + fx2f(spritewidth[vis->patch]);
    float top = fx2f(vis->gzt) - v_z, bot = top - g->h;
    sp->x0 = fmaxv(floorf(s_cx + left * k), (float)win_x);
    sp->x1 = fminv(ceilf(s_cx + right * k), (float)(win_x + win_w));
    sp->y0 = fmaxv(floorf(s_cy - top * s_fy / sp->d), (float)win_y);
    sp->y1 = fminv(ceilf(s_cy - bot * s_fy / sp->d), (float)(win_y + win_h));
    return sp->x1 > sp->x0 && sp->y1 > sp->y0;
}

// mode 0: does anything hide part of the sprite? mode 1: draw what does (after the sprite)
WARM static int sprite_occluders(const spr_t *sp, int mode)
{
    vtx_t polys[2][CLIPV];
    int nv[2], masked, any = 0, scissored = 0;
    // masked middle textures in front, far to near (drawsegs are stored near to far), inside the rectangle
    for (const drawseg_t *ds = ds_p - 1; ds >= drawsegs; ds--) {
        if (!sprite_clip_seg(sp, ds, polys, nv, &masked))
            continue;
        any = 1;
        if (!mode)
            return 1;
        if (!masked)
            continue;
        wp_t a, b;
        if (!seg_ends(ds->curline, &a, &b))
            continue;
        if (!scissored) {
            int x0 = (int)sp->x0, y0 = (int)sp->y0;
            set_scissor(x0, y0, (int)sp->x1 - x0, (int)sp->y1 - y0);
            scissored = 1;
        }
        draw_masked(ds->curline, &a, &b);
    }
    if (!any)
        return 0;
    if (scissored)
        set_scissor(win_x, win_y, win_w, win_h);
    // then what Doom's silhouettes hide, from WORLD
    int bound = 0;
    for (const drawseg_t *ds = ds_p - 1; ds >= drawsegs; ds--) {
        if (!sprite_clip_seg(sp, ds, polys, nv, &masked))
            continue;
        for (int k = 0; k < 2; k++) {
            if (nv[k] < 3)
                continue;
            if (!bound) {
                set_atest(0);
                bind_rect(WORLD, 640, 480, FB_PITCH);
                bound = 1;
            }
            emit_screen(polys[k], nv[k]);
            gpu_stats.clips++;
        }
    }
    return 1;
}

WARM static int spr_cmp(const void *a, const void *b)
{
    // Doom's order (R_SortVisSprites): by scale, the earlier vissprite first between equals
    const spr_t *x = a, *y = b;
    if (x->vis->scale != y->vis->scale)
        return x->vis->scale < y->vis->scale ? -1 : 1;
    return x->vis < y->vis ? -1 : 1;
}

// all the sprites, far to near, after the world
WARM static void draw_sprites(void)
{
    nsprs = 0;
    for (const vissprite_t *vs = vissprites; vs < vissprite_p && nsprs < MAXVISSPRITES; vs++) {
        float gx = fx2f(vs->gx) - v_x, gy = fx2f(vs->gy) - v_y;
        float d = gx * v_cos + gy * v_sin;
        if (d < 4)
            continue;
        sprs[nsprs].vis = vs;
        sprs[nsprs].d = d;
        if (sprite_rect(&sprs[nsprs]))
            nsprs++;
    }
    if (!nsprs || (gpu_debug & 4))
        return;
    qsort(sprs, nsprs, sizeof sprs[0], spr_cmp);
    // copy the part of the view that clipped sprites cover to WORLD
    float x0 = 1e9f, y0 = 1e9f, x1 = -1e9f, y1 = -1e9f;
    for (int i = 0; i < nsprs; i++)
        if (!(gpu_debug & 128) && sprite_occluders(&sprs[i], 0)) {
            x0 = fminv(x0, sprs[i].x0);
            y0 = fminv(y0, sprs[i].y0);
            x1 = fmaxv(x1, sprs[i].x1);
            y1 = fmaxv(y1, sprs[i].y1);
        }
    uint32_t backbuf = draw_buf();
    if (x1 > x0) {
        set_target(WORLD);
        set_scissor(win_x, win_y, win_w, win_h);
        set_atest(0);
        bind_rect(backbuf, 640, 480, FB_PITCH);
        screen_quad(x0, y0, x1, y1, x0, y0, x1, y1);
        set_target(backbuf);
        set_scissor(win_x, win_y, win_w, win_h);
    }
    for (int i = 0; i < nsprs; i++) {
        draw_sprite(&sprs[i]);
        if (x1 > x0)
            sprite_occluders(&sprs[i], 1);
    }
}

WARM static void draw_subsector(int ss)
{
    const subsector_t *sub = &subsectors[ss];
    const sector_t *sec = sub->sector;
    p2_t poly[MAXV];
    int n = -1;
    if (gpu_debug & 2)
        goto walls;
    if (sec->floorheight < viewz) {
        n = carve(ss, poly);
        if (n >= 3)
            draw_plane(poly, n, sec->floorheight, sec->floorpic, sec->lightlevel);
    }
    if (sec->ceilingheight > viewz || sec->ceilingpic == skyflatnum) {     // Doom draws a sky ceiling from below too
        if (n < 0)
            n = carve(ss, poly);
        if (n >= 3)
            draw_plane(poly, n, sec->ceilingheight, sec->ceilingpic, sec->lightlevel);
    }
walls:
    if (!(gpu_debug & 1))
        for (int i = 0; i < sub->numlines; i++)
            draw_seg(&segs[sub->firstline + i]);
    gpu_stats.subsectors++;
}

WARM static void draw_psprites(void)
{
    int lightnum = (viewplayer->mo->subsector->sector->lightlevel >> LIGHTSEGSHIFT) + extralight;
    lighttable_t **lights = scalelight[clampi(lightnum, 0, LIGHTLEVELS - 1)];
    float pscale = (float)scaledviewwidth / SCREENWIDTH;
    for (int i = 0; i < NUMPSPRITES; i++) {
        const pspdef_t *psp = &viewplayer->psprites[i];
        if (!psp->state)
            continue;
        const spritedef_t *sd = &sprites[psp->state->sprite];
        const spriteframe_t *fr = &sd->spriteframes[psp->state->frame & FF_FRAMEMASK];
        int lump = fr->lump[0];
        const gtex_t *g = &gt_sprite[lump];
        if (!g->off)
            continue;
        float x0 = (float)scaledviewwidth / 2 + (fx2f(psp->sx) - 160 - fx2f(spriteoffset[lump])) * pscale;
        float x1 = x0 + fx2f(spritewidth[lump]) * pscale;
        float mid = 100.5f - (fx2f(psp->sy) - fx2f(spritetopoffset[lump]));
        float y0 = (float)viewheight / 2 - mid * pscale, y1 = y0 + g->h * pscale;
        int level;
        if (viewplayer->powers[pw_invisibility] > 4 * 32 || (viewplayer->powers[pw_invisibility] & 8))
            level = PAL_FUZZ;
        else if (fixed_level >= 0)
            level = fixed_level;
        else if (psp->state->frame & FF_FULLBRIGHT)
            level = 0;
        else
            level = lt_level(lights[MAXLIGHTSCALE - 1]);
        float s0 = 0, s1 = (float)g->w / (1 << g->lw);
        if (fr->flip[0]) {
            s0 = s1;
            s1 = 0;
        }
        bind_gtex(g, WRAP_CLAMP);
        set_atest(1);
        set_pal(level);
        float X0 = 2 * (viewwindowx + x0), X1 = 2 * (viewwindowx + x1);
        float Y0 = 2.4f * (viewwindowy + y0), Y1 = 2.4f * (viewwindowy + y1);
        screen_quad(X0, Y0, X1, Y1, s0, 0, s1, (float)g->h / (1 << g->lh));
        gpu_stats.sprites++;
    }
}

static int frame_open;
static uint32_t frame_t0;

WARM static void frame_begin(void)
{
    if (frame_open)
        return;
    frame_open = 1;
    frame_t0 = gpu_micros();
    gpu_stats.dwords = gpu_stats.polys = gpu_stats.quads = gpu_stats.subsectors = gpu_stats.sprites = 0;
    gpu_stats.clips = 0;
    gpu_stats.state = 0;
    set_target(draw_buf());
}

WARM void gpu_view_end(void)
{
    if (!gpu_ok)
        return;
    uint32_t t0 = gpu_micros();
    frame_begin();
    v_x = fx2f(viewx);
    v_y = fx2f(viewy);
    v_z = fx2f(viewz);
    v_cos = fx2f(viewcos);
    v_sin = fx2f(viewsin);
    v_ang = (float)viewangle * (6.2831853f / 4294967296.0f);
    win_x = viewwindowx * 2;
    win_w = scaledviewwidth * 2;
    win_y = (int)(viewwindowy * 2.4f + 0.5f);
    win_h = (int)((viewwindowy + viewheight) * 2.4f + 0.5f) - win_y;
    s_cx = (viewwindowx + scaledviewwidth * 0.5f) * 2 + PIX_DX;
    s_cy = (viewwindowy + viewheight * 0.5f) * 2.4f + PIX_DY;
    s_fx = (float)scaledviewwidth;                     // Doom's projection = centerx: 90 degrees across the view
    s_fy = 1.2f * scaledviewwidth;                     // ... and 2.4 / 2 of it vertically (320x200 -> 640x480)
    s_kx = (win_w * 0.5f + 48) / s_fx;
    s_ky = (win_h * 0.5f + 48) / s_fy;
    k_wall = (float)(centerx << detailshift) * 16;
    fixed_level = fixedcolormap ? lt_level(fixedcolormap) : (gpu_debug & 8) ? 0 : -1;

    // clear the view (any gap would show index 0, as Doom's HOM shows garbage) and keep drawing inside it
    set_scissor(win_x, win_y, win_w, win_h);
    set_comb(COMB_CONST, 0xFF000000);
    set_atest(0);
    screen_quad((float)win_x, (float)win_y, (float)(win_x + win_w), (float)(win_y + win_h), 0, 0, 0, 0);
    set_comb(COMB_TEX, 0);

    for (int i = nvisited - 1; i >= 0; i--)
        draw_subsector(visited[i]);
    draw_sprites();
    draw_psprites();
    set_scissor(0, 0, 640, 480);

    // Doom's own screen gets the key colour where the view is: the overlay lets the picture through there
    for (int y = 0; y < viewheight; y++)
        memset(I_VideoBuffer + (viewwindowy + y) * SCREENWIDTH + viewwindowx, KEY, scaledviewwidth);
    view_drawn = 1;
    gpu_stats.emit_us = gpu_micros() - t0;
}

// ---------------------------------------------------------------- status strip

static int strip_on;

COLD static uint8_t nearest(int r, int g, int b)
{
    int best = 0, bd = 1 << 30;
    for (int i = 0; i < 256; i++) {
        if (i == KEY)
            continue;
        int dr = dg_palette[3 * i] - r, dg = dg_palette[3 * i + 1] - g, db = dg_palette[3 * i + 2] - b;
        int d = dr * dr + dg * dg + db * db;
        if (d < bd) {
            bd = d;
            best = i;
        }
    }
    return (uint8_t)best;
}

COLD void gpu_set_status(const char *line0, const char *line1)
{
    strip_on = line0 != NULL;
    if (!strip_on)
        return;
    const char *lines[2] = {line0, line1 ? line1 : ""};
    uint8_t fg[2] = {nearest(255, 255, 255), nearest(255, 220, 64)}, sh = nearest(0, 0, 0);
    static uint32_t rowbuf[640 / 4];
    uint8_t *px = (uint8_t *)rowbuf;
    for (int ln = 0; ln < 2; ln++)
        for (int y = 0; y < 16; y++) {
            memset(px, KEY, 640);
            const char *c = lines[ln];
            for (int col = 0; col < 79 && *c; col++, c++) {
                uint8_t ch = (uint8_t)*c;
                if (ch < 32 || ch >= 127)
                    continue;
                uint8_t bits = font8x16[ch - 32][y], above = y ? font8x16[ch - 32][y - 1] : 0;
                for (int x = 0; x < 8; x++) {
                    if (bits & (0x80 >> x))
                        px[8 * col + x + 2] = fg[ln];
                    else if ((above & (0x80 >> x)) || (x && (bits & (0x80 >> (x - 1)))))
                        px[8 * col + x + 2] = sh;          // a shadow down and right, readable on any wall
                }
            }
            j3_burst32(BAR1 + STRIP + (uint32_t)(16 * ln + y) * 640, rowbuf, 640 / 4);
        }
}

// ---------------------------------------------------------------- the frame

COLD static void recover(void)
{
    gpu_stats.resets++;
    gpu_log("@GPU bringing the card up again (reset %lu)", (unsigned long)gpu_stats.resets);
    pbn = 0;
    if (bring_up())
        dg_video_invalidate();
}

WARM void gpu_frame(const uint8_t *screen)
{
    if (!gpu_ok) {
        recover();
        if (!gpu_ok)
            return;
    }
    uint32_t t0 = gpu_micros();
    dg_video_palette();
    frame_begin();
    // Doom's screen: the dwords that changed go into the overlay texture (dg_video.c, DG_VIDEO_TEXTURE)
    dg_video_frame(screen);
    gpu_stats.ovl_dwords = dg_video_stats.dwords;
    set_comb(COMB_TEXB, 0);
    set_atest(view_drawn ? 2 : 0);
    bind_rect(OVL, 320, 200, 320);
    screen_quad(0, 0, 640, 480, 0, 0, 320, 200);
    if (strip_on) {
        set_atest(2);
        bind_rect(STRIP, 640, STRIP_H, 640);
        screen_quad(0, 0, 640, STRIP_H, 0, 0, 640, STRIP_H);
    }
    set_comb(COMB_TEX, 0);
    if (gpu_present == GPU_COPY) {          // FB1 -> FB0, one textured quad
        set_target(FB0);
        set_atest(0);
        bind_rect(FB1, 640, 480, FB_PITCH);
        screen_quad(0, 0, 640, 480, 0, 0, 640, 480);
    }
    // fence, kick, wait for the card, show the buffer
    gpu_ref++;
    m1(M_REF_CNT, gpu_ref);
    kick();
    uint32_t tw = gpu_micros();
    while (rd(R_USER_REF) != gpu_ref) {
        if (gpu_micros() - tw > 300000) {
            report_errors("frame did not finish");
            gpu_ok = 0;
            break;
        }
    }
    gpu_stats.wait_us = gpu_micros() - tw;
    if (gpu_ok && gpu_present == GPU_FLIP) {
        j3_mem_write32(R_PCRTC_START, back ? FB1 : FB0);
        back ^= 1;
        // The CRTC takes the new start at the next frame: until the raster wraps, the buffer we are about to
        // draw into is still on screen (tearing at 70 fps on a 60 Hz mode). Wait for the wrap (<= ~17 ms).
        uint32_t tv = gpu_micros(), l0 = rd(R_PCRTC_RASTER) & 0x7ff, l;
        while ((l = rd(R_PCRTC_RASTER) & 0x7ff) >= l0) {
            l0 = l;
            if (gpu_micros() - tv > 25000) {
                static int warned;
                if (!warned++)
                    gpu_log("@GPU vsync wait: PCRTC_RASTER never wrapped (%08lX); flipping without it",
                            (unsigned long)rd(R_PCRTC_RASTER));
                break;
            }
        }
        gpu_stats.vsync_us = gpu_micros() - tv;
    }
    frame_open = 0;
    view_drawn = 0;
    if (present_next >= 0) {
        apply_present(present_next);
        present_next = -1;
    }
    frame_no++;
    gpu_stats.frames++;
    gpu_stats.dwords_total += gpu_stats.dwords;
    gpu_stats.emit_us += gpu_micros() - t0;
}
