// The NV11 stand-in for the DOOM_GPU host build (nv11_fake.c)
#pragma once
#include <stdint.h>

typedef struct {
    uint64_t dwords, methods, prims, triangles, pixels, binds, vram_writes, reg_writes, reg_reads;
    uint64_t errors, bad_format, stray_vertices, nested_begin;
    uint64_t stale_reads;      // texels read from a texture the engine or the host wrote after it was bound
} nvf_stats_t;
extern nvf_stats_t nvf_stats;
extern uint8_t *nvf_vram;
extern uint32_t nvf_crtc_start;

int nvf_write(uint32_t addr, uint32_t v);      // 1 if the address is the card's (BAR0 / BAR1)
int nvf_read(uint32_t addr, uint32_t *v);
