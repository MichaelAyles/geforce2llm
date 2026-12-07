// Doom's screen to the GeForce: VBE mode 0x101 (640x480, 8 bits a pixel, linear framebuffer at 0xD0000000, pitch
// 640, palette in the VGA DAC), set from the PC beforehand (host/doom_mode.py).
//
// The link writes about 450,000 dwords a second now (1-2 us each, posted) and about 1M with burst frames, so
// sending whole frames is out of the question (640x400 = 64,000 dwords, 7 fps). A copy of the last frame's 320x200
// pixels is kept; each row is compared a dword (4 pixels) at a time and the changed dwords go out as runs with
// j3_burst32. Runs separated by at most RUN_GAP unchanged dwords are joined (one burst instead of two: worth it
// once bursts have a per-burst cost; with today's single writes 0 is best). The copy is updated only with what was sent, so it always matches the card.
//
// Shared by the Teensy firmware and the host test (test/doom_host), which links a fake j3link that draws into a
// 640x480 buffer and counts the writes.
#include <string.h>
#include "doom_platform.h"
#include "j3link.h"
#include "font8x16.h"

#define SRC_W 320
#define SRC_H 200
#define SRC_DW (SRC_W / 4)          // dwords in a row of Doom's screen
#ifndef RUN_GAP
#define RUN_GAP 1
#endif

dg_video_stats_t dg_video_stats;
int dg_video_mode = DOOM_VIDEO_MODE;
uint32_t dg_video_tex_base;             // DG_VIDEO_TEXTURE: bus address of the 320x200 8-bit texture (pitch 320)

static uint32_t last[SRC_H * SRC_DW] DG_RAM2;   // what the card shows, in Doom's 320x200 layout (dg_video_init clears it)
static int send_all = 1;
static uint32_t out[2 * SRC_DW];        // one run, pixels doubled

static void load_palette(void);

void dg_video_palette(void)
{
    if (dg_palette_changed) {
        dg_palette_changed = 0;
        load_palette();
    }
}

static void load_palette(void)
{
    // the DAC takes 6 bits a component (VBE's default DAC width)
    j3_io_write(0x3C8, 0, 1);
    for (int i = 0; i < 256 * 3; i++)
        j3_io_write(0x3C9, dg_palette[i] >> 2, 1);
    dg_video_stats.palette_loads++;
}

void dg_video_init(void)
{
    static const uint32_t zero[64];
    for (uint32_t a = 0; a < DG_FB_PITCH * DG_FB_HEIGHT; a += sizeof zero)
        j3_burst32(DG_FB_BASE + a, zero, sizeof zero / 4);
    memset(last, 0, sizeof last);
    send_all = 1;
}

void dg_video_invalidate(void)
{
    send_all = 1;
}

// send dwords [x0, x1) of row y
static void send_run(int y, int x0, int x1, const uint32_t *src)
{
    int n = x1 - x0;
    if (dg_video_mode == DG_VIDEO_TEXTURE) {    // the GPU renderer's overlay texture: 1:1, pitch 320
        j3_burst32(dg_video_tex_base + (uint32_t)y * SRC_W + 4 * x0, src + x0, n);
        dg_video_stats.dwords += n;
        dg_video_stats.runs++;
        return;
    }
    if (dg_video_mode == DG_VIDEO_1X) {
        uint32_t addr = DG_FB_BASE + (uint32_t)((DG_FB_HEIGHT - SRC_H) / 2 + y) * DG_FB_PITCH
                      + (DG_FB_PITCH - SRC_W) / 2 + 4 * x0;
        j3_burst32(addr, src + x0, n);
        dg_video_stats.dwords += n;
        dg_video_stats.runs++;
        return;
    }
    // 2x horizontally: pixels p0 p1 p2 p3 -> p0 p0 p1 p1, p2 p2 p3 p3
    for (int i = 0; i < n; i++) {
        uint32_t w = src[x0 + i];
        out[2 * i]     = (w & 0xFF) * 0x0101u         | ((w >> 8) & 0xFF) * 0x01010000u;
        out[2 * i + 1] = ((w >> 16) & 0xFF) * 0x0101u | (w >> 24) * 0x01010000u;
    }
    if (dg_video_mode == DG_VIDEO_2X1) {
        uint32_t addr = DG_FB_BASE + (uint32_t)((DG_FB_HEIGHT / 2 - SRC_H) / 2 + y) * DG_FB_PITCH + 8 * x0;
        j3_burst32(addr, out, 2 * n);
        dg_video_stats.dwords += 2 * n;
        dg_video_stats.runs++;
    } else {
        uint32_t addr = DG_FB_BASE + (uint32_t)((DG_FB_HEIGHT - 2 * SRC_H) / 2 + 2 * y) * DG_FB_PITCH + 8 * x0;
        j3_burst32(addr, out, 2 * n);
        j3_burst32(addr + DG_FB_PITCH, out, 2 * n);
        dg_video_stats.dwords += 4 * n;
        dg_video_stats.runs += 2;
    }
}

void dg_video_frame(const uint8_t *screen)
{
    if (dg_palette_changed) {
        dg_palette_changed = 0;
        load_palette();
    }
    dg_video_stats.dwords = 0;
    dg_video_stats.runs = 0;
    const int all = send_all;
    send_all = 0;
    for (int y = 0; y < SRC_H; y++) {
        const uint32_t *cur = (const uint32_t *)(screen + y * SRC_W);
        uint32_t *old = last + y * SRC_DW;
        int x = 0;
        while (x < SRC_DW) {
            if (!all && cur[x] == old[x]) {
                x++;
                continue;
            }
            int end = x + 1;                    // one past the last changed dword of the run
            for (int k = x + 1; k < SRC_DW && k - end <= RUN_GAP; k++)
                if (all || cur[k] != old[k])
                    end = k + 1;
            send_run(y, x, end, cur);
            memcpy(old + x, cur + x, 4 * (end - x));
            x = end;
        }
    }
    dg_video_stats.frames++;
    dg_video_stats.dwords_total += dg_video_stats.dwords;
}

// Status text in the band under the picture (2x mode: rows 440-479), drawn with an 8x16 font: 80 characters a line,
// two lines. Colours are looked up in Doom's current palette (nearest to the RGB asked for), so the text stays
// readable whatever palette is loaded; it is redrawn whenever it is called, so a palette change is picked up on
// the next call. Each pixel row of the line goes out as one burst (160 dwords).
static uint8_t nearest(uint8_t r, uint8_t g, uint8_t b)
{
    int best = 0, bd = 1 << 30;
    for (int i = 0; i < 256; i++) {
        int dr = dg_palette[3 * i] - r, dg = dg_palette[3 * i + 1] - g, db = dg_palette[3 * i + 2] - b;
        int d = dr * dr + dg * dg + db * db;
        if (d < bd) { bd = d; best = i; }
    }
    return (uint8_t)best;
}

void dg_video_text(int line, const char *text, uint8_t r, uint8_t g, uint8_t b)
{
    if (dg_video_mode != DG_VIDEO_2X2 || line < 0 || line > 1) return;
    const int top = (DG_FB_HEIGHT + 2 * SRC_H) / 2;          // first row under the picture: 440
    const int y0 = top + 3 + 19 * line;
    const uint8_t fg = nearest(r, g, b), bg = nearest(0, 0, 0);
    static uint32_t row[DG_FB_PITCH / 4];
    uint8_t *px = (uint8_t *)row;
    for (int y = 0; y < 16; y++) {
        memset(px, bg, DG_FB_PITCH);
        const char *c = text;
        for (int col = 0; col < DG_FB_PITCH / 8 && *c; col++, c++) {
            uint8_t ch = (uint8_t)*c;
            uint8_t bits = (ch >= 32 && ch < 127) ? font8x16[ch - 32][y] : 0;
            for (int x = 0; x < 8; x++)
                if (bits & (0x80 >> x)) px[8 * col + x] = fg;
        }
        j3_burst32(DG_FB_BASE + (uint32_t)(y0 + y) * DG_FB_PITCH, row, DG_FB_PITCH / 4);
    }
}
