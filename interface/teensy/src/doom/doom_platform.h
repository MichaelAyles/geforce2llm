// Doom on the Teensy 4.1, video through the GeForce: what the platform (doomgeneric_teensy.cpp on the Teensy,
// test/doom_host/host_main.c on the PC) and the shared code (dg_video.c, wad_image.c) provide to each other and
// to the Doom core (core/, doomgeneric with the changes listed in core/README.geforce2llm).
#pragma once
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// Big buffers that need not be in the fastest RAM: RAM2 (OCRAM, cached) on the Teensy. Not zeroed at startup.
#if defined(__arm__) && defined(TEENSYDUINO)
#define DG_RAM2 __attribute__((section(".dmabuffers"), used))
#else
#define DG_RAM2
#endif
// Data that is never written, but not declared const: kept in flash on the Teensy (a write would fault).
#if defined(__arm__) && defined(TEENSYDUINO)
#define DG_FLASH_DATA __attribute__((section(".progmem")))
#else
#define DG_FLASH_DATA
#endif

// ---- the WAD: one memory-mapped image (wad_image.h), set by the platform before doomgeneric_Create
extern const uint8_t *dg_wad;
extern uint32_t dg_wad_size;

// ---- memory: the zone (Z_Init). The platform may add a second region with Z_AddRegion afterwards.
unsigned char *DG_ZoneBase(int *size);
void DG_ZoneExtra(void);                         // called at the end of Z_Init: may call Z_AddRegion

// ---- I_Quit / I_Error end here (the Teensy blinks and keeps serving the WAD upload command; the host exits)
void DG_Exit(int code);

// ---- 8-bit video (core/i_video.c): the palette, 8 bits a component after gamma correction, and a flag the
// platform clears once it has loaded it into the DAC. The pixels are I_VideoBuffer, 320x200 palette indices.
extern uint8_t dg_palette[256 * 3];
extern volatile int dg_palette_changed;
extern uint8_t *I_VideoBuffer;

// ---- the frame push (dg_video.c): Doom's 320x200 8-bit screen into the card's linear framebuffer, VBE mode
// 0x101 (640x480, 8 bits a pixel, pitch 640) at physical 0xD0000000, through j3link. Only the dwords that changed
// since the last frame are sent, as runs (j3_burst32).
enum {
    DG_VIDEO_2X2 = 0,        // 640x400, centred (rows 40..439): each changed dword goes to two rows
    DG_VIDEO_1X = 1,         // 320x200, centred: a quarter of the writes, a small picture
    DG_VIDEO_2X1 = 2,        // 640x200 in rows 20..219, for a mode whose CRTC doubles every scan line (doom_mode.py
                             // --doublescan, untested): the 2x2 picture for half the writes
    DG_VIDEO_TEXTURE = 3,    // the GPU renderer (gpu_render.c): the changed dwords go 1:1 into a 320x200 texture in
                             // VRAM at dg_video_tex_base, which the 3D engine draws over its picture
};
extern uint32_t dg_video_tex_base;
#ifndef DOOM_VIDEO_MODE
#define DOOM_VIDEO_MODE DG_VIDEO_2X2
#endif
#define DG_FB_BASE   0xD0000000u
#define DG_FB_PITCH  640
#define DG_FB_HEIGHT 480

typedef struct {
    uint32_t frames;         // frames pushed
    uint32_t dwords;         // dwords written for the last frame (pixels only)
    uint32_t runs;           // bursts for the last frame
    uint64_t dwords_total;
    uint32_t palette_loads;  // DAC loads (769 I/O writes each)
} dg_video_stats_t;
extern dg_video_stats_t dg_video_stats;
extern int dg_video_mode;    // DG_VIDEO_*, from DOOM_VIDEO_MODE

void dg_video_init(void);                       // clear the whole framebuffer to colour 0, forget the last frame
void dg_video_frame(const uint8_t *screen);     // load the palette if it changed, send the changed pixels
void dg_video_invalidate(void);                 // send every pixel next frame
void dg_video_palette(void);                    // load the palette into the DAC if it changed
// a line (0 or 1) of status text under the picture, in the palette colour nearest to r,g,b (2x mode only)
void dg_video_text(int line, const char *text, uint8_t r, uint8_t g, uint8_t b);

#ifdef __cplusplus
}
#endif
