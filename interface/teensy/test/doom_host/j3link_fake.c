// A stand-in for lib/j3link on the PC: the card's 640x480 8-bit framebuffer (VBE mode 0x101 at 0xD0000000, pitch
// 640) and VGA DAC in memory, and counters of what the Teensy would send over the link.
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "j3link.h"
#include "j3link_fake.h"
#ifdef DOOM_GPU
#include "nv11_fake.h"
#endif

uint8_t fake_fb[FAKE_FB_PITCH * FAKE_FB_H];
uint8_t fake_dac[256 * 3];          // 6-bit components, as the DAC holds them
fake_counts_t fake_counts;

static int dac_index, dac_sub;
static int enabled;

// NVF_TRACE=file: record every link access (12-byte records: type, size, port, addr, value; type 1 memory write,
// 2 memory read with the value returned, 3 I/O write, 4 screenshot taken: value = frame, followed by a 64-byte
// path) so gpu/nv11sim/doomtrace.py can replay exactly what the Teensy sent into the simulated NV11.
static FILE *trace;
static int trace_tried;
static void tr(uint8_t type, uint8_t size, uint16_t port, uint32_t addr, uint32_t v)
{
    if (!trace_tried) {
        const char *p = getenv("NVF_TRACE");
        trace_tried = 1;
        trace = p ? fopen(p, "wb") : NULL;
    }
    if (trace) {
        uint8_t r[12] = {type, size, (uint8_t)port, (uint8_t)(port >> 8)};
        memcpy(r + 4, &addr, 4);
        memcpy(r + 8, &v, 4);
        fwrite(r, 1, 12, trace);
    }
}

void j3_init(void) {}
int j3_enable(void) { enabled = 1; return 1; }
void j3_release(void) { enabled = 0; }
int j3_enabled(void) { return enabled; }
int j3_ready(void) { return 1; }

void j3_mem_write32(uint32_t addr, uint32_t v)
{
    fake_counts.mem_writes++;
    tr(1, 4, 0, addr, v);
#ifdef DOOM_GPU
    if (nvf_write(addr, v))         // the whole card: VRAM (the framebuffer is its first 300 KB) and registers
        return;
#endif
    if (addr >= FAKE_FB_BASE && addr + 4 <= FAKE_FB_BASE + sizeof fake_fb && !(addr & 3))
        memcpy(fake_fb + (addr - FAKE_FB_BASE), &v, 4);     // little-endian, as on PCI
    else
        fake_counts.stray_writes++;
}

void j3_burst32(uint32_t addr, const uint32_t *words, uint32_t n)
{
    fake_counts.bursts++;
    for (uint32_t i = 0; i < n; i++)
        j3_mem_write32(addr + 4 * i, words[i]);
}

uint32_t j3_mem_read(uint32_t addr, int size)
{
    (void)size;
    fake_counts.mem_reads++;
#ifdef DOOM_GPU
    uint32_t v;
    if (nvf_read(addr, &v)) {
        tr(2, (uint8_t)size, 0, addr, v);
        return v;
    }
#endif
    tr(2, (uint8_t)size, 0, addr, 0xFFFFFFFFu);
    return 0xFFFFFFFFu;
}

void j3_io_write(uint16_t port, uint32_t v, int size)
{
    fake_counts.io_writes++;
    tr(3, (uint8_t)size, port, 0, v);
    if (size != 1)
        return;
    if (port == 0x3C8) {
        dac_index = v & 0xFF;
        dac_sub = 0;
    } else if (port == 0x3C9) {
        fake_dac[3 * dac_index + dac_sub] = v & 0x3F;
        if (++dac_sub == 3) {
            dac_sub = 0;
            dac_index = (dac_index + 1) & 0xFF;
        }
    }
}

int fake_write_ppm(const char *path)
{
    FILE *f = fopen(path, "wb");
    if (!f)
        return -1;
    tr(4, 0, 0, 0, 0);
    if (trace) {
        char p[64] = {0};
        strncpy(p, path, sizeof p - 1);
        fwrite(p, 1, sizeof p, trace);
        fflush(trace);
    }
    fprintf(f, "P6\n%d %d\n255\n", FAKE_FB_W, FAKE_FB_H);
    for (int y = 0; y < FAKE_FB_H; y++)
        for (int x = 0; x < FAKE_FB_W; x++) {
#ifdef DOOM_GPU
            const uint8_t *c = fake_dac + 3 * nvf_vram[nvf_crtc_start + y * FAKE_FB_PITCH + x];
#else
            const uint8_t *c = fake_dac + 3 * fake_fb[y * FAKE_FB_PITCH + x];
#endif
            uint8_t rgb[3] = {(uint8_t)(c[0] << 2 | c[0] >> 4), (uint8_t)(c[1] << 2 | c[1] >> 4),
                              (uint8_t)(c[2] << 2 | c[2] >> 4)};
            fwrite(rgb, 1, 3, f);
        }
    fclose(f);
    return 0;
}
