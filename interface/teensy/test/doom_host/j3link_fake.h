#pragma once
#include <stdint.h>

#define FAKE_FB_BASE  0xD0000000u
#define FAKE_FB_W     640
#define FAKE_FB_H     480
#define FAKE_FB_PITCH 640

typedef struct {
    uint64_t mem_writes, mem_reads, io_writes, bursts, stray_writes;
} fake_counts_t;

extern uint8_t fake_fb[FAKE_FB_PITCH * FAKE_FB_H];
extern uint8_t fake_dac[256 * 3];
extern fake_counts_t fake_counts;

int fake_write_ppm(const char *path);      // the framebuffer through the DAC, as the monitor would show it
