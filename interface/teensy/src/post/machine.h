// The PC around the video BIOS: x86emu (x86emu/, X.Org) plus a small fake PC BIOS, with the card's own resources
// forwarded through lib/j3link. A C port of host/post.py's Machine, so the Teensy can POST the card by itself.
//
// Built two ways: in the Teensy firmware (src/post/main.cpp, the USB commands) and natively on the PC by
// test/post_replay, which links a j3link stub that replays vbios/post.trace. The platform supplies the plat_*
// functions below.
#pragma once
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// where the card is said to be, and the BARs the firmware assigns (as host/agp.py setup() does)
#define PM_BUS        1
#define PM_DEVFN      0x00
#define PM_BAR0_BASE  0xE0000000u   // registers, 16 MB
#define PM_BAR0_SIZE  0x01000000u
#define PM_BAR1_BASE  0xD0000000u   // framebuffer, prefetchable
#define PM_BAR1_SIZE  0x08000000u

#define PM_ROM_MAX    0x10000u      // the shadow at C0000 is 64 KB

// why a run stopped
enum {
    PM_RETURNED = 0,     // came back to the far call's / int's return address (normal)
    PM_HALTED = 1,       // hlt somewhere else, or an opcode x86emu does not know (it halts on those)
    PM_UNMAPPED = 2,     // memory access outside RAM, ROM, VGA memory and the BARs
    PM_TIMEOUT = 3,      // ran longer than the time limit
    PM_NO_MEMORY = 4,    // the RAM page pool ran out
    PM_BAD_ROM = 5,      // signature or checksum wrong, or too big
    PM_NOT_LOADED = 6,   // int call before a ROM was loaded
    PM_LINK_DOWN = 7,    // the J3 link is not enabled (the firmware checks this, not the machine)
};

// registers, in the order they travel over USB (little-endian, no padding: 48 bytes)
typedef struct {
    uint32_t eax, ebx, ecx, edx, esi, edi, ebp, esp;
    uint16_t cs, ip, ds, es, ss, fs, gs, flags;
} pm_regs;

typedef struct {
    uint8_t  stop;                  // PM_*
    uint32_t n_io;                  // IO port accesses that went to the card (every read of a poll counts)
    uint32_t n_mem;                 // memory accesses that went to the card
    uint32_t n_polls;               // retrace poll loops run as one j3_io_poll8() each
    uint32_t n_cfg;                 // config space accesses (int 1Ah or ports CF8/CFC)
    uint32_t ms;                    // run time
    uint32_t pages;                 // RAM pages in use (4 KB each) after the run
    uint32_t int10;                 // the int 10h vector, segment << 16 | offset
    pm_regs  regs;                  // registers when it stopped
} pm_result;

// The ROM goes straight into the 64 KB shadow at C0000 (the USB command reads it into this buffer).
uint8_t *pm_rom_buffer(void);
// Check the ROM in the shadow (len bytes), reset RAM, the registers and the fake BIOS. PM_RETURNED if fine,
// else PM_BAD_ROM (a line saying why is logged).
int pm_load(uint32_t len);
// POST: far call C000:0003 with AX = bus/devfn, as a PC BIOS does. timeout_ms 0 means no limit.
void pm_post(pm_result *r, uint32_t timeout_ms);
// Software interrupt n through the vector, as a program would call it, with the registers in *in (all but
// CS, IP, SS, SP, FS, GS and flags, which the call sets up).
void pm_int(uint8_t n, const pm_regs *in, pm_result *r, uint32_t timeout_ms);
// Memory as the emulated CPU sees it (VGA memory and the BARs are read from / written to the card).
// Returns 0 if part of the range is unmapped or the page pool ran out.
int pm_mapped(uint32_t addr, uint32_t n);
int pm_read(uint32_t addr, uint8_t *buf, uint32_t n);
int pm_write(uint32_t addr, const uint8_t *buf, uint32_t n);
int pm_loaded(void);
// Size and assign BAR0/BAR1 and turn on IO + memory decode (host/agp.py setup()); logs what it found.
void pm_setup_bars(void);

// --- supplied by the platform
uint64_t plat_ns(void);              // monotonic time, nanoseconds
void     plat_delay_us(uint32_t us);
void     plat_log(const char *line); // one line of text, ending in '\n'

#ifdef __cplusplus
}
#endif
