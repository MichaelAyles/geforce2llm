// Doom drawn by the GeForce2 MX's 3D engine (gpu_render.c). The Teensy keeps the game, the BSP walk and the input;
// it writes the card's pushbuffer itself through the J3 link. See gpu_render.c for the design.
#pragma once
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

extern int dg_gpu_active;           // 1: R_RenderPlayerView takes the GPU path and DG_DrawFrame calls gpu_frame

int  gpu_init(void);                // bring the card up (nv11_init.h), upload palettes and every texture: 0 if ok
void gpu_shutdown(void);            // back to the software renderer's framebuffer (scanout at VRAM 0)
void gpu_resume(void);              // after gpu_shutdown: the GPU path again (textures stay in VRAM)

enum { GPU_FLIP, GPU_COPY, GPU_DIRECT };
extern int gpu_debug;               // bits that leave parts of the view out (gpu_render.c)
extern int gpu_present;             // how frames reach the screen (gpu_render.c); -DGPU_PRESENT=... sets the default
void gpu_set_present(int mode);

// hooks in the Doom core (each marked "geforce2llm")
void gpu_level_setup(void);         // P_SetupLevel, after the level's BSP is loaded
void gpu_view_begin(void);          // R_RenderPlayerView, before the BSP walk
void gpu_visit_subsector(int num);  // R_Subsector: visible subsectors, front to back
void gpu_view_end(void);
int *gpu_node_bbox(int node, int side);   // R_RenderBSPNode: box of the floor area under a node child (fixed_t)            // R_RenderPlayerView, after the BSP walk: draws the view

void gpu_frame(const uint8_t *screen);   // DG_DrawFrame: Doom's 320x200 screen as the overlay, kick, flip

typedef struct {
    uint32_t frames;
    uint32_t dwords;            // pushbuffer dwords of the last frame
    uint32_t ovl_dwords;        // overlay texture dwords of the last frame (changed pixels of the 320x200 screen)
    uint32_t polys, quads, subsectors, sprites, state;   // last frame
    uint32_t clips;             // last frame: polygons restored over sprites from the sprite-less view
    uint32_t wait_us;           // last frame: time waiting for the card to finish
    uint32_t vsync_us;          // last frame: time waiting for the raster to wrap after a flip
    uint32_t emit_us;           // last frame: time spent in gpu_view_end + gpu_frame (geometry, emission, link)
    uint32_t resets;            // the card stuck and was brought up again
    uint32_t upload_bytes, upload_ms;
    uint64_t dwords_total;
} gpu_stats_t;
extern gpu_stats_t gpu_stats;

// the on-screen statistics line (top of the screen, over the picture); NULL hides it
void gpu_set_status(const char *line0, const char *line1);

// platform: microseconds (micros() on the Teensy, simulated on the host) and console output
uint32_t gpu_micros(void);
void gpu_log(const char *fmt, ...);

#ifdef __cplusplus
}
#endif
