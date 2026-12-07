// POST firmware: the USB bridge (src/bridge, so every host/teensy.py command still works) plus the commands below,
// which run the card's video BIOS on the Teensy itself in an x86 emulator (machine.c, x86emu/). The ROM comes from
// the PC at run time; nothing of it is kept in the firmware. host/teensy_post.py drives these commands.
//
// PC protocol, in the style of the bridge's. Numbers are little-endian.
// 'X' and 'N' answer with log text first: lines ending in '\n' (progress, POST codes, anything unusual), then one
// 0 byte, then the binary reply. A run that has not finished within its time limit (0 = the default: 60 s for a
// POST, 10 s for an int) stops with stop = 3.
//   'X' u8 flags, u16 timeout_s, u32 len, len bytes of ROM
//                       -> log, 0, 'X' + result   load the ROM into the shadow at C0000 (signature and checksum
//                                                 checked), reset the emulated PC, far call C000:0003 (the POST)
//                          flags bit 0: first size and assign BAR0 (E0000000) / BAR1 (D0000000) and turn on IO and
//                                       memory decode, as host/agp.py setup() does over JTAG
//   'N' u8 int, u16 timeout_s, u32 EAX EBX ECX EDX ESI EDI EBP, u16 DS ES
//                       -> log, 0, 'N' + result   software interrupt through the vector, on the state the POST
//                                                 left (int 10h: set a mode, VBE calls); SS:SP is 0000:7000, so put
//                                                 buffers at 0000:8000 and up
//   'M' u32 addr, u16 n -> 'M' u8 ok, n bytes    read memory as the emulated CPU sees it (RAM, ROM shadow; VGA
//                                                 memory and the BARs come from the card); ok 0: unmapped (zeros)
//   'W' u32 addr, u16 n, n bytes -> 'W' u8 ok    write it
// result (77 bytes): u8 stop (0 returned, 1 halted / unknown opcode, 2 unmapped access, 3 time limit, 4 out of RAM
//   pages, 5 bad ROM, 6 no ROM loaded, 7 J3 link not enabled), u32 card IO accesses, u32 card memory accesses,
//   u32 poll loops, u32 config accesses, u32 ms, u32 RAM pages used, u32 int 10h vector (segment << 16 | offset),
//   then the registers: u32 EAX EBX ECX EDX ESI EDI EBP ESP, u16 CS IP DS ES SS FS GS FLAGS
#include <Arduino.h>
#include <string.h>
#include "j3link.h"
#include "machine.h"

static void put16(uint16_t v) { Serial.write(v & 0xFF); Serial.write(v >> 8); }
static void put32(uint32_t v) { put16(v & 0xFFFF); put16(v >> 16); }
static bool get(void *p, size_t n) { return Serial.readBytes((char *)p, n) == n; }
static uint16_t get16() { uint8_t b[2] = {0}; get(b, 2); return b[0] | (b[1] << 8); }
static uint32_t get32() { uint8_t b[4] = {0}; get(b, 4); return b[0] | (b[1] << 8) | (b[2] << 16) | ((uint32_t)b[3] << 24); }

// ------------------------------------------------------------------ platform, for machine.c
extern "C" {

// the cycle counter, widened to 64 bits; called often enough (every 64K emulated accesses at most) never to miss
// a wrap, which comes every 7 s at 600 MHz
uint64_t plat_ns(void) {
    static uint32_t last;
    static uint64_t cycles;
    uint32_t now = ARM_DWT_CYCCNT;
    cycles += (uint32_t)(now - last);
    last = now;
    return cycles * 1000u / (F_CPU_ACTUAL / 1000000u);
}

void plat_delay_us(uint32_t us) {
    while (us > 1000000) { delayMicroseconds(1000000); plat_ns(); us -= 1000000; }
    delayMicroseconds(us);
    plat_ns();
}

void plat_log(const char *line) {
    Serial.write(line, strlen(line));
    Serial.send_now();
}

}  // extern "C"

// ------------------------------------------------------------------ commands

static void put_result(char op, const pm_result &r) {
    Serial.write((uint8_t)0);                            // end of the log text
    Serial.write(op);
    Serial.write(r.stop);
    put32(r.n_io); put32(r.n_mem); put32(r.n_polls); put32(r.n_cfg); put32(r.ms); put32(r.pages); put32(r.int10);
    const pm_regs &g = r.regs;
    put32(g.eax); put32(g.ebx); put32(g.ecx); put32(g.edx); put32(g.esi); put32(g.edi); put32(g.ebp); put32(g.esp);
    put16(g.cs); put16(g.ip); put16(g.ds); put16(g.es); put16(g.ss); put16(g.fs); put16(g.gs); put16(g.flags);
}

static void fail(char op, uint8_t why) {
    pm_result r;
    memset(&r, 0, sizeof r);
    r.stop = why;
    put_result(op, r);
}

// the link must be driven before the card can be reached; try once if the PC has not enabled it yet
static bool link_up(void) {
    if (j3_enabled() || j3_enable()) return true;
    plat_log("J3 link not enabled and READY does not come up (FPGA unpowered, or not running the link?)\n");
    return false;
}

static void cmd_post(void) {
    uint8_t flags = 0;
    get(&flags, 1);
    uint32_t timeout_s = get16(), len = get32();
    // the ROM goes straight into the shadow; anything past 64 KB is read and dropped, so the stream stays in step
    uint8_t *rom = pm_rom_buffer();
    uint32_t got = 0;
    while (got < len) {
        static uint8_t sink[512];
        uint32_t k = len - got;
        uint8_t *dst = got < PM_ROM_MAX ? rom + got : sink;
        uint32_t room = got < PM_ROM_MAX ? PM_ROM_MAX - got : sizeof sink;
        if (k > room) k = room;
        if (k > 4096) k = 4096;
        size_t n = Serial.readBytes((char *)dst, k);
        got += n;
        if (n != k) break;                               // the PC stopped sending
    }
    if (got != len) {
        char s[80];
        snprintf(s, sizeof s, "ROM: %lu of %lu bytes arrived\n", (unsigned long)got, (unsigned long)len);
        plat_log(s);
        return fail('X', PM_BAD_ROM);
    }
    if (pm_load(len) != PM_RETURNED) return fail('X', PM_BAD_ROM);
    if (!link_up()) return fail('X', PM_LINK_DOWN);
    if (flags & 1) pm_setup_bars();
    pm_result r;
    pm_post(&r, (timeout_s ? timeout_s : 60) * 1000u);
    put_result('X', r);
}

static void cmd_int(void) {
    uint8_t n = 0;
    get(&n, 1);
    uint32_t timeout_s = get16();
    pm_regs in;
    memset(&in, 0, sizeof in);
    in.eax = get32(); in.ebx = get32(); in.ecx = get32(); in.edx = get32();
    in.esi = get32(); in.edi = get32(); in.ebp = get32();
    in.ds = get16(); in.es = get16();
    if (!pm_loaded()) {
        plat_log("no ROM loaded: POST first ('X')\n");
        return fail('N', PM_NOT_LOADED);
    }
    if (!link_up()) return fail('N', PM_LINK_DOWN);
    pm_result r;
    pm_int(n, &in, &r, (timeout_s ? timeout_s : 10) * 1000u);
    put_result('N', r);
}

static uint8_t chunk[4096];

static void cmd_read(void) {
    uint32_t addr = get32(), n = get16();
    bool ok = pm_mapped(addr, n);
    Serial.write('M');
    Serial.write(ok ? 1 : 0);
    for (uint32_t done = 0; done < n;) {
        uint32_t k = n - done > sizeof chunk ? sizeof chunk : n - done;
        if (!ok) memset(chunk, 0, k);
        else pm_read(addr + done, chunk, k);
        Serial.write(chunk, k);
        done += k;
    }
}

static void cmd_write(void) {
    uint32_t addr = get32(), n = get16();
    bool ok = true;
    for (uint32_t done = 0; done < n;) {
        uint32_t k = n - done > sizeof chunk ? sizeof chunk : n - done;
        if (!get(chunk, k)) { ok = false; break; }       // the PC stopped mid-command
        if (!pm_write(addr + done, chunk, k)) ok = false;
        done += k;
    }
    Serial.write('W');
    Serial.write(ok ? 1 : 0);
}

extern "C" int app_command(int op) {
    switch (op) {
    case 'X': cmd_post(); return 1;
    case 'N': cmd_int(); return 1;
    case 'M': cmd_read(); return 1;
    case 'W': cmd_write(); return 1;
    }
    return 0;
}
