// The PC around the video BIOS: see machine.h. Follows host/post.py (Machine, Card) closely, so a POST here makes
// the same card accesses in the same order as the recorded one (vbios/post.trace); test/post_replay checks that.
//
// Memory map (what the emulated CPU sees):
//   00000-9FFFF  RAM, allocated in 4 KB pages on first write (reads of untouched pages give 0). A POST uses the
//                IVT/BDA page and the stack page below 0:7000; int 10h callers add their buffers.
//   A0000-BFFFF  legacy VGA memory: forwarded to the card
//   C0000-CFFFF  the ROM shadow (writable: the BIOS patches its own shadow)
//   D0000-FFFFF  RAM pages again (F000 holds the fake BIOS's iret stubs, its hlt and the date/model bytes)
//   BAR0, BAR1   forwarded to the card (reachable with 32-bit addressing, which x86emu allows in real mode)
//   anything else stops the run, as Unicorn does for unmapped memory in post.py
#include "machine.h"
#include "j3link.h"
#include "x86emu/x86emu.h"
#include "x86emu/x86emu/prim_ops.h"
#include <stdarg.h>
#include <stdio.h>
#include <string.h>

// The two big buffers go to OCRAM (RAM2) on the Teensy, leaving the tightly coupled RAM for code and stack.
// That section is not cleared at start-up: pm_load() clears what it uses.
#if defined(__IMXRT1062__)
#define BIGMEM __attribute__((section(".dmabuffers"), aligned(32)))
#else
#define BIGMEM
#endif

#define STUB_SEG    0xF000
#define STUB_OFF    0x1000            // F000:1000 + 4n: default handler for int n (iret)
#define RET_OFF     0x0F00            // F000:0F00: hlt, where the far call into the BIOS returns
#define STACK_TOP   0x7000            // calls run on 0000:7000, as in post.py
#define POOL_PAGES  16                // 64 KB of RAM pages; a POST uses 5, an int 10h call a few more
#define REPORT_EVERY 250000           // a progress line every so many card accesses

static uint8_t shadow[PM_ROM_MAX] BIGMEM;
static uint8_t pool[POOL_PAGES][4096] BIGMEM;
static uint8_t *page[256];            // 4 KB pages of the first megabyte; NULL: not written yet (or VGA memory)
static uint32_t pool_used;
static int loaded;

static uint32_t cf8;                  // PCI config mechanism #1 address register
static uint8_t pit_b[2];              // latched PIT count, low byte first
static int pit_n, pit_i;
static uint64_t t0;                   // the machine's start: the PIT, port 0x61 and the tick count run from here
static int dirty;                     // card writes since the last fence (a read, or j3_ping())

static uint8_t post_codes[20];        // the last POST codes written to port 0x80 (ring)
static uint32_t n_post_codes;
static struct { uint16_t port; uint32_t n; } unknown[16];   // other ports touched

// per run
static int stop;                      // PM_* once something has halted the run, else -1
static uint32_t n_io, n_mem, n_polls, n_cfg, next_report, since_check, n_int_msgs, n_unmapped_msgs;
static uint64_t run_start, deadline;

static void say(const char *fmt, ...) __attribute__((format(printf, 1, 2)));
static void say(const char *fmt, ...) {
    char s[160];
    va_list ap;
    va_start(ap, fmt);
    int n = vsnprintf(s, sizeof s - 1, fmt, ap);
    va_end(ap);
    if (n < 0) return;
    if (n > (int)sizeof s - 2) n = sizeof s - 2;
    if (n == 0 || s[n - 1] != '\n') { s[n++] = '\n'; s[n] = 0; }
    plat_log(s);
}

// x86emu reports a few things (an unknown 0F xx opcode) through printk
void printk(const char *fmt, ...) {
    char s[160];
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(s, sizeof s, fmt, ap);
    va_end(ap);
    say("  x86emu: %s", s);
}

static void halt(int why) {
    if (stop < 0) stop = why;
    X86EMU_halt_sys();                // x86emu stops before the next instruction
}

static uint64_t elapsed_ns(void) { return plat_ns() - t0; }

// called on every memory and port access: the time limit is checked every 64K of them, so it costs nothing
static inline void tick(void) {
    if (++since_check >= 65536) {
        since_check = 0;
        if (deadline && plat_ns() > deadline && stop < 0) {
            say("  time limit reached at %04X:%04X", M.x86.R_CS, M.x86.R_IP);
            halt(PM_TIMEOUT);
        }
    }
}

static void progress(void) {
    if (n_io + n_mem >= next_report) {
        next_report += REPORT_EVERY;
        say("  ... %lu IO + %lu memory accesses, %lu ms", (unsigned long)n_io, (unsigned long)n_mem,
             (unsigned long)((plat_ns() - run_start) / 1000000));
    }
}

// A timer access is the start (or end) of a delay: the card writes before it must have run first, so the delay
// falls between the same writes on the card as on a real PC (post.py flushes its queue here for the same reason).
static void fence(void) {
    if (dirty) { j3_ping(NULL, NULL); dirty = 0; }
}

static uint32_t ones(int size) { return size == 4 ? 0xFFFFFFFFu : (1u << (8 * size)) - 1; }

// ------------------------------------------------------------------ memory

static inline int is_vga(uint32_t a) { return a - 0xA0000u < 0x20000u; }
static inline int is_card(uint32_t a) {
    return is_vga(a) || a - PM_BAR0_BASE < PM_BAR0_SIZE || a - PM_BAR1_BASE < PM_BAR1_SIZE;
}

// the page holding a (below 1 MB, not VGA memory); allocated on a write, NULL on a read of an untouched page
static uint8_t *ram_page(uint32_t a, int write) {
    uint8_t *p = page[a >> 12];
    if (!p && write) {
        if (pool_used == POOL_PAGES) {
            if (stop < 0) say("  out of RAM pages (%d): write to %05lX", POOL_PAGES, (unsigned long)a);
            halt(PM_NO_MEMORY);
            return NULL;
        }
        p = page[a >> 12] = pool[pool_used++];
        memset(p, 0, 4096);
    }
    return p;
}

static void unmapped(uint32_t a, int size, int write) {
    if (n_unmapped_msgs++ < 8)
        say("  unmapped %s at 0x%08lX (size %d) from %04X:%04X", write ? "write" : "read", (unsigned long)a, size,
             M.x86.R_CS, M.x86.R_IP);
    halt(PM_UNMAPPED);
}

static uint32_t mem_rd(uint32_t a, int size) {
    tick();
    if (a < 0x100000 && !is_vga(a)) {
        if ((a & 0xFFF) + size > 0x1000) {                   // straddles a page: a byte at a time
            uint32_t v = 0;
            for (int i = 0; i < size; i++) v |= mem_rd(a + i, 1) << (8 * i);
            return v;
        }
        const uint8_t *p = page[a >> 12];
        if (!p) return 0;
        p += a & 0xFFF;
        if (size == 1) return p[0];
        if (size == 2) return p[0] | (p[1] << 8);
        return p[0] | (p[1] << 8) | (p[2] << 16) | ((uint32_t)p[3] << 24);
    }
    if (is_card(a) && is_card(a + size - 1)) {
        uint32_t v = j3_mem_read(a, size);                   // all ones if nobody claims it, as on a PC
        dirty = 0;
        n_mem++;
        progress();
        return v;
    }
    if (a < 0x100000) {                                      // straddles the edge of VGA memory
        uint32_t v = 0;
        for (int i = 0; i < size; i++) v |= mem_rd(a + i, 1) << (8 * i);
        return v;
    }
    unmapped(a, size, 0);
    return ones(size);
}

static void mem_wr(uint32_t a, int size, uint32_t v) {
    tick();
    if (a < 0x100000 && !is_vga(a)) {
        if ((a & 0xFFF) + size > 0x1000) {
            for (int i = 0; i < size; i++) mem_wr(a + i, 1, v >> (8 * i));
            return;
        }
        uint8_t *p = ram_page(a, 1);
        if (!p) return;
        p += a & 0xFFF;
        p[0] = v;
        if (size >= 2) p[1] = v >> 8;
        if (size == 4) { p[2] = v >> 16; p[3] = v >> 24; }
        return;
    }
    if (is_card(a) && is_card(a + size - 1)) {
        j3_mem_write(a, v, size);
        dirty = 1;
        n_mem++;
        progress();
        return;
    }
    if (a < 0x100000) {
        for (int i = 0; i < size; i++) mem_wr(a + i, 1, v >> (8 * i));
        return;
    }
    unmapped(a, size, 1);
}

static u8 emu_rdb(u32 a) { return mem_rd(a, 1); }
static u16 emu_rdw(u32 a) { return mem_rd(a, 2); }
static u32 emu_rdl(u32 a) { return mem_rd(a, 4); }
static void emu_wrb(u32 a, u8 v) { mem_wr(a, 1, v); }
static void emu_wrw(u32 a, u16 v) { mem_wr(a, 2, v); }
static void emu_wrl(u32 a, u32 v) { mem_wr(a, 4, v); }

// RAM/ROM only, never the card, not counted: for looking at code and the vector table
static uint8_t peek(uint32_t a) {
    if (a >= 0x100000 || is_vga(a)) return 0xFF;
    const uint8_t *p = page[a >> 12];
    return p ? p[a & 0xFFF] : 0;
}
static uint16_t peek16(uint32_t a) { return peek(a) | (peek(a + 1) << 8); }
static void poke(uint32_t a, uint8_t v) {
    uint8_t *p = ram_page(a, 1);
    if (p) p[a & 0xFFF] = v;
}
static void poke16(uint32_t a, uint16_t v) { poke(a, v); poke(a + 1, v >> 8); }

// ------------------------------------------------------------------ IO

static uint32_t cfg_rd(uint8_t reg, int size) {
    uint32_t v = j3_cfg_read(reg, size);
    dirty = 0;
    n_cfg++;
    return v;
}

static void cfg_wr(uint8_t reg, int size, uint32_t v) {
    j3_cfg_write(reg, v, size);                              // non-posted: it waits for the card
    dirty = 0;
    n_cfg++;
}

static int cf8_is_card(void) {
    return (cf8 & 0x80000000u) && ((cf8 >> 16) & 0xFF) == PM_BUS && ((cf8 >> 8) & 0xFF) == PM_DEVFN;
}

static void pit_latch(void) {
    uint64_t ticks = elapsed_ns() * 1193182u / 1000000000u;
    uint16_t c = 0xFFFF - (uint16_t)ticks;                   // the counter runs down
    pit_b[0] = c & 0xFF;
    pit_b[1] = c >> 8;
    pit_n = 2;
    pit_i = 0;
}

static void note_port(uint16_t port) {
    for (unsigned i = 0; i < sizeof unknown / sizeof unknown[0]; i++) {
        if (unknown[i].n && unknown[i].port == port) { unknown[i].n++; return; }
        if (!unknown[i].n) { unknown[i].port = port; unknown[i].n = 1; return; }
    }
}

// Is this in the head of a tight poll loop, `in al,dx; test al,imm; je/jne <the in>`? The VBIOS waits for retrace
// and display enable this way; such a loop runs as one j3_io_poll8() next to the card. x86emu has already
// stepped IP past the in (one byte, EC) when it calls the port hook.
static int poll_loop(uint8_t *imm, int *stop_nonzero) {
    uint32_t lin = ((uint32_t)M.x86.R_CS << 4) + (uint16_t)(M.x86.R_IP - 1);
    if (peek(lin) == 0xEC && peek(lin + 1) == 0xA8 && (peek(lin + 3) == 0x74 || peek(lin + 3) == 0x75) &&
        peek(lin + 4) == 0xFB) {                             // rel8 -5: back to the in
        *imm = peek(lin + 2);
        *stop_nonzero = peek(lin + 3) == 0x74;              // je loops while zero, so it stops on non-zero
        return 1;
    }
    return 0;
}

static uint32_t io_in(uint16_t port, int size) {
    tick();
    if (port >= 0x3B0 && port <= 0x3DF) {
        uint32_t v;
        uint8_t imm;
        int stop_nonzero;
        if (size == 1 && poll_loop(&imm, &stop_nonzero)) {
            uint32_t tries = 0;
            v = j3_io_poll8(port, imm, stop_nonzero, 2000000, &tries);
            n_io += tries;
            n_polls++;
        } else {
            v = j3_io_read(port, size);
            n_io++;
        }
        dirty = 0;
        progress();
        return v;
    }
    if (port >= 0xCFC && port <= 0xCFF)
        return cf8_is_card() ? cfg_rd((cf8 & 0xFC) | (port & 3), size) : ones(size);
    if (port == 0xCF8) return cf8 & ones(size);
    if (port == 0x61) {                                      // bit 4 toggles every 15.09 us (DRAM refresh)
        fence();                                             // a delay is starting: writes before it must land first
        return 0x20 | (((elapsed_ns() / 15085) & 1) << 4);
    }
    if (port >= 0x40 && port <= 0x42) {                      // counter read: low byte then high byte
        fence();
        if (!pit_n) pit_latch();
        pit_n--;
        return pit_b[pit_i++];
    }
    if (port == 0x71 || port == 0x60 || port == 0x64 || port == 0x21 || port == 0xA1) return 0;
    note_port(port);
    return ones(size);
}

static void io_out(uint16_t port, int size, uint32_t v) {
    tick();
    if (port >= 0x3B0 && port <= 0x3DF) {
        j3_io_write(port, v, size);
        dirty = 1;
        n_io++;
        progress();
        return;
    }
    if (port == 0xCF8 && size == 4) { cf8 = v; return; }
    if (port >= 0xCFC && port <= 0xCFF) {
        if (cf8_is_card()) cfg_wr((cf8 & 0xFC) | (port & 3), size, v);
        return;
    }
    if (port == 0x80) { post_codes[n_post_codes++ % 20] = v; return; }
    switch (port) {
    case 0x43:
        if ((v & 0x30) == 0) pit_latch();                    // counter latch command
        return;
    case 0x40: case 0x41: case 0x42: case 0x61: case 0x70: case 0x20: case 0x21: case 0xA0: case 0xA1:
    case 0x60: case 0x64:
        return;
    }
    note_port(port);
}

static u8 emu_inb(X86EMU_pioAddr p) { return io_in(p, 1); }
static u16 emu_inw(X86EMU_pioAddr p) { return io_in(p, 2); }
static u32 emu_inl(X86EMU_pioAddr p) { return io_in(p, 4); }
static void emu_outb(X86EMU_pioAddr p, u8 v) { io_out(p, 1, v); }
static void emu_outw(X86EMU_pioAddr p, u16 v) { io_out(p, 2, v); }
static void emu_outl(X86EMU_pioAddr p, u32 v) { io_out(p, 4, v); }

// ------------------------------------------------------------------ fake PC BIOS

static void set_cf(int on) { if (on) M.x86.R_FLG |= F_CF; else M.x86.R_FLG &= ~F_CF; }

static void pci_ok(void) { M.x86.R_AX &= 0x00FF; set_cf(0); }

static void pci_bios(uint8_t fn) {
    uint16_t bx = M.x86.R_BX, di = M.x86.R_DI;
    int mine = bx == (PM_BUS << 8 | PM_DEVFN);
    if (fn == 0x01) {                                        // installation check
        M.x86.R_EDX = 0x20494350;                            // "PCI "
        M.x86.R_AX = 0x0001;
        M.x86.R_BX = 0x0210;
        M.x86.R_CX = PM_BUS;
        set_cf(0);
    } else if (fn == 0x02) {                                 // find device CX=device DX=vendor SI=index
        // the card's IDs as post.py has them (a GeForce2 MX); asking the card would add accesses the trace lacks
        if (M.x86.R_DX == 0x10DE && M.x86.R_CX == 0x0110 && M.x86.R_SI == 0) {
            M.x86.R_BX = PM_BUS << 8 | PM_DEVFN;
            pci_ok();
        } else {
            M.x86.R_AX = 0x8600;
            set_cf(1);
        }
    } else if (fn == 0x03) {                                 // find class ECX, SI=index
        if ((M.x86.R_ECX & 0xFFFFFF) == 0x030000 && M.x86.R_SI == 0) {
            M.x86.R_BX = PM_BUS << 8 | PM_DEVFN;
            pci_ok();
        } else {
            M.x86.R_AX = 0x8600;
            set_cf(1);
        }
    } else if (fn >= 0x08 && fn <= 0x0A) {                   // read config byte / word / dword
        int size = fn == 0x08 ? 1 : fn == 0x09 ? 2 : 4;
        uint32_t v = mine ? cfg_rd(di, size) : ones(size);
        if (size == 4) M.x86.R_ECX = v;
        else if (size == 2) M.x86.R_CX = v;
        else M.x86.R_CX = (M.x86.R_CX & 0xFF00) | (v & 0xFF);
        pci_ok();
    } else if (fn >= 0x0B && fn <= 0x0D) {                   // write config byte / word / dword
        int size = fn == 0x0B ? 1 : fn == 0x0C ? 2 : 4;
        if (mine) cfg_wr(di, size, M.x86.R_ECX & ones(size));
        pci_ok();
    } else {
        say("  PCI BIOS function %02X not implemented", fn);
        M.x86.R_AX = 0x8100;
        set_cf(1);
    }
}

// a software interrupt whose vector still points at our iret stub: serve it here
static void service(int n) {
    uint16_t ax = M.x86.R_AX;
    uint8_t ah = ax >> 8, al = ax & 0xFF;
    if (n == 0x1A && ah == 0xB1) {
        pci_bios(al);
    } else if (n == 0x1A && ah == 0x00) {                    // tick count
        fence();
        uint32_t ticks = (uint32_t)(elapsed_ns() / 1000 * 182065 / 10000000);   // 18.2065 Hz
        M.x86.R_CX = ticks >> 16;
        M.x86.R_DX = ticks & 0xFFFF;
        M.x86.R_AX = 0;
    } else if (n == 0x15 && ah == 0x86) {                    // wait CX:DX microseconds
        uint32_t us = ((uint32_t)M.x86.R_CX << 16) | M.x86.R_DX;
        fence();
        plat_delay_us(us);
        set_cf(0);
    } else if (n == 0x15) {
        M.x86.R_AX = (0x86 << 8) | al;                       // unsupported
        set_cf(1);
    } else if (n == 0x16 && (ah == 0x01 || ah == 0x11)) {    // keyboard status: nothing waiting (ZF set)
        M.x86.R_FLG |= F_ZF;
    } else {
        if (n_int_msgs++ < 32)
            say("  int %02Xh AX=%04X from %04X:%04X: not implemented, ignored", n, ax, M.x86.R_CS, M.x86.R_IP);
        set_cf(1);
    }
}

static int is_stub(uint16_t seg, uint16_t off) { return seg == STUB_SEG && off >= STUB_OFF && off < STUB_OFF + 1024; }

// every int goes through here (x86emu calls the table entry instead of using the vector)
static void on_int(int n) {
    M.x86.intr &= ~INTR_SYNCH;            // raised by x86emu itself (divide error): it leaves clearing it to us
    uint16_t off = peek16(n * 4), seg = peek16(n * 4 + 2);
    if (is_stub(seg, off)) {
        service(n);                                          // handled here; execution continues after the int
        return;
    }
    // a real handler (the video BIOS's own int 10h, say): push FLAGS, CS, IP and jump through the vector
    push_word((u16)M.x86.R_FLG);
    M.x86.R_FLG &= ~(F_IF | F_TF);
    push_word(M.x86.R_CS);
    push_word(M.x86.R_IP);
    M.x86.R_CS = seg;
    M.x86.R_EIP = off;
}

static void fake_bios(void) {
    for (int n = 0; n < 256; n++) {                          // every vector -> F000:1000+4n, which holds iret
        poke16(n * 4, STUB_OFF + 4 * n);
        poke16(n * 4 + 2, STUB_SEG);
        uint32_t s = STUB_SEG * 16 + STUB_OFF + 4 * n;
        poke(s, 0xCF); poke(s + 1, 0x90); poke(s + 2, 0x90); poke(s + 3, 0x90);
    }
    poke(STUB_SEG * 16 + RET_OFF, 0xF4);                    // hlt
    poke16(0x410, 0x0021);                                   // equipment: 80x25 colour, FPU-less, floppy
    poke16(0x413, 640);                                      // base memory KB
    poke16(0x463, 0x3D4);                                    // CRTC base
    const char *date = "12/07/26";                           // BIOS date
    for (int i = 0; i < 8; i++) poke(0xFFFF5 + i, date[i]);
    poke(0xFFFFE, 0xFC);                                     // model byte: AT
}

// ------------------------------------------------------------------ public

uint8_t *pm_rom_buffer(void) { return shadow; }
int pm_loaded(void) { return loaded; }

int pm_load(uint32_t len) {
    loaded = 0;
    if (len < 512 || len > PM_ROM_MAX || shadow[0] != 0x55 || shadow[1] != 0xAA) {
        say("ROM: no 55 AA signature, or size %lu outside 512..%lu", (unsigned long)len, (unsigned long)PM_ROM_MAX);
        return PM_BAD_ROM;
    }
    uint32_t size = shadow[2] * 512u, sum = 0;
    if (size == 0 || size > len) {
        say("ROM: header says %lu bytes, %lu sent", (unsigned long)size, (unsigned long)len);
        return PM_BAD_ROM;
    }
    for (uint32_t i = 0; i < size; i++) sum += shadow[i];
    if (sum & 0xFF) {
        say("ROM: checksum over %lu bytes is %02lX, not 00", (unsigned long)size, (unsigned long)(sum & 0xFF));
        return PM_BAD_ROM;
    }
    memset(shadow + len, 0, PM_ROM_MAX - len);

    memset(page, 0, sizeof page);
    pool_used = 0;
    for (int i = 0; i < 16; i++) page[0xC0 + i] = shadow + 4096 * i;

    static X86EMU_memFuncs mf = {emu_rdb, emu_rdw, emu_rdl, emu_wrb, emu_wrw, emu_wrl};
    static X86EMU_pioFuncs pf = {emu_inb, emu_inw, emu_inl, emu_outb, emu_outw, emu_outl};
    static X86EMU_intrFuncs it[256];
    memset(&M, 0, sizeof M);
    X86EMU_setupMemFuncs(&mf);
    X86EMU_setupPioFuncs(&pf);
    for (int i = 0; i < 256; i++) it[i] = on_int;
    X86EMU_setupIntrFuncs(it);
    M.x86.R_FLG = F_ALWAYS_ON;

    stop = -1;
    fake_bios();
    cf8 = 0;
    pit_n = 0;
    dirty = 0;
    n_post_codes = 0;
    memset(unknown, 0, sizeof unknown);
    t0 = plat_ns();
    loaded = 1;
    return PM_RETURNED;
}

static void get_regs(pm_regs *r) {
    r->eax = M.x86.R_EAX; r->ebx = M.x86.R_EBX; r->ecx = M.x86.R_ECX; r->edx = M.x86.R_EDX;
    r->esi = M.x86.R_ESI; r->edi = M.x86.R_EDI; r->ebp = M.x86.R_EBP; r->esp = M.x86.R_ESP;
    r->cs = M.x86.R_CS; r->ip = M.x86.R_IP; r->ds = M.x86.R_DS; r->es = M.x86.R_ES;
    r->ss = M.x86.R_SS; r->fs = M.x86.R_FS; r->gs = M.x86.R_GS; r->flags = M.x86.R_FLG & 0xFFFF;
}

static void begin(uint32_t timeout_ms) {
    stop = -1;
    n_io = n_mem = n_polls = n_cfg = since_check = n_int_msgs = n_unmapped_msgs = 0;
    next_report = REPORT_EVERY;
    run_start = plat_ns();
    deadline = timeout_ms ? run_start + (uint64_t)timeout_ms * 1000000u : 0;
}

static void finish(pm_result *r) {
    fence();
    deadline = 0;                                            // pm_read()/pm_write() between runs have no limit
    if (stop < 0) {
        // x86emu stopped by itself: our hlt at F000:0F00 (IP is past it), or a hlt / unknown opcode elsewhere
        if (M.x86.R_CS == STUB_SEG && M.x86.R_IP == RET_OFF + 1) {
            stop = PM_RETURNED;
        } else {
            uint32_t lin = ((uint32_t)M.x86.R_CS << 4) + (uint16_t)(M.x86.R_IP - 1);
            say("  stopped at %04X:%04X: %02X %02X %02X %02X (hlt, or an opcode x86emu does not know)",
                 M.x86.R_CS, (uint16_t)(M.x86.R_IP - 1), peek(lin), peek(lin + 1), peek(lin + 2), peek(lin + 3));
            stop = PM_HALTED;
        }
    }
    memset(r, 0, sizeof *r);
    r->stop = stop;
    r->n_io = n_io; r->n_mem = n_mem; r->n_polls = n_polls; r->n_cfg = n_cfg;
    r->ms = (uint32_t)((plat_ns() - run_start) / 1000000);
    r->pages = pool_used;
    r->int10 = ((uint32_t)peek16(0x42) << 16) | peek16(0x40);
    get_regs(&r->regs);
    if (n_post_codes) {
        char s[100];
        int k = 0;
        uint32_t first = n_post_codes > 20 ? n_post_codes - 20 : 0;
        for (uint32_t i = first; i < n_post_codes; i++) k += snprintf(s + k, sizeof s - k, " %02X", post_codes[i % 20]);
        say("  POST codes:%s", s);
    }
    for (unsigned i = 0; i < sizeof unknown / sizeof unknown[0] && unknown[i].n; i++)
        say("  other port touched: %X x%lu", unknown[i].port, (unsigned long)unknown[i].n);
    memset(unknown, 0, sizeof unknown);
    n_post_codes = 0;
}

void pm_post(pm_result *r, uint32_t timeout_ms) {
    begin(timeout_ms);
    if (!loaded) { stop = PM_NOT_LOADED; finish(r); return; }
    say("POST: far call C000:0003, AX=%04X", PM_BUS << 8 | PM_DEVFN);
    M.x86.R_SS = 0;
    M.x86.R_ESP = STACK_TOP - 4;
    poke16(STACK_TOP - 4, RET_OFF);                          // far return address: F000:0F00 (hlt)
    poke16(STACK_TOP - 2, STUB_SEG);
    M.x86.R_EAX = PM_BUS << 8 | PM_DEVFN;
    M.x86.R_DS = 0x40;
    M.x86.R_ES = 0;
    M.x86.R_CS = 0xC000;
    M.x86.R_EIP = 0x0003;
    X86EMU_exec();
    finish(r);
}

void pm_int(uint8_t n, const pm_regs *in, pm_result *r, uint32_t timeout_ms) {
    begin(timeout_ms);
    if (!loaded) { stop = PM_NOT_LOADED; finish(r); return; }
    uint16_t off = peek16(n * 4), seg = peek16(n * 4 + 2);
    // as software calls it: FLAGS, CS, IP on the stack (the iret lands on the hlt), then through the vector
    poke16(STACK_TOP - 6, RET_OFF);
    poke16(STACK_TOP - 4, STUB_SEG);
    poke16(STACK_TOP - 2, 0x0002);
    M.x86.R_SS = 0;
    M.x86.R_ESP = STACK_TOP - 6;
    M.x86.R_EAX = in->eax; M.x86.R_EBX = in->ebx; M.x86.R_ECX = in->ecx; M.x86.R_EDX = in->edx;
    M.x86.R_ESI = in->esi; M.x86.R_EDI = in->edi; M.x86.R_EBP = in->ebp;
    M.x86.R_DS = in->ds; M.x86.R_ES = in->es;
    M.x86.R_FLG = F_ALWAYS_ON;
    if (is_stub(seg, off)) {                                 // nobody hooked it: our own handler, as if it ran
        service(n);
        M.x86.R_ESP = STACK_TOP;
        M.x86.R_CS = STUB_SEG;
        M.x86.R_EIP = RET_OFF + 1;
    } else {
        M.x86.R_CS = seg;
        M.x86.R_EIP = off;
        X86EMU_exec();
    }
    finish(r);
}

static int mapped(uint32_t a) { return a < 0x100000 || is_card(a); }

int pm_mapped(uint32_t addr, uint32_t n) {
    for (uint32_t i = 0; i < n; i++)
        if (!mapped(addr + i)) return 0;
    return 1;
}

int pm_read(uint32_t addr, uint8_t *buf, uint32_t n) {
    if (!pm_mapped(addr, n)) return 0;
    while (n) {
        int size = (is_card(addr) && !(addr & 3) && n >= 4) ? 4 : 1;   // the card a dword at a time where it can
        uint32_t v = mem_rd(addr, size);
        for (int i = 0; i < size; i++) buf[i] = v >> (8 * i);
        addr += size; buf += size; n -= size;
    }
    return 1;
}

int pm_write(uint32_t addr, const uint8_t *buf, uint32_t n) {
    if (!pm_mapped(addr, n)) return 0;
    int was = stop;
    stop = -1;
    while (n) {
        int size = (is_card(addr) && !(addr & 3) && n >= 4) ? 4 : 1;
        uint32_t v = 0;
        for (int i = 0; i < size; i++) v |= (uint32_t)buf[i] << (8 * i);
        mem_wr(addr, size, v);
        if (stop == PM_NO_MEMORY) { stop = was; return 0; }
        addr += size; buf += size; n -= size;
    }
    stop = was;
    fence();
    return 1;
}

static uint32_t bar_size(uint8_t reg, uint32_t *probe) {
    uint32_t old = j3_cfg_read(reg, 4);
    j3_cfg_write(reg, 0xFFFFFFFF, 4);
    uint32_t v = j3_cfg_read(reg, 4);
    j3_cfg_write(reg, old, 4);
    uint32_t mask = v & ((v & 1) ? ~0x3u : ~0xFu);
    *probe = v;
    return mask ? ~mask + 1 : 0;
}

void pm_setup_bars(void) {
    static const struct { uint8_t reg; uint32_t base; const char *what; } bars[2] = {
        {0x10, PM_BAR0_BASE, "BAR0 registers"}, {0x14, PM_BAR1_BASE, "BAR1 framebuffer"}};
    for (int i = 0; i < 2; i++) {
        uint32_t probe, size = bar_size(bars[i].reg, &probe);
        j3_cfg_write(bars[i].reg, bars[i].base, 4);
        say("%s: %lu MB (%smem), at 0x%08lX", bars[i].what, (unsigned long)(size >> 20),
             (probe & 8) ? "prefetchable " : "", (unsigned long)j3_cfg_read(bars[i].reg, 4));
    }
    uint32_t cmd = j3_cfg_read(0x04, 4);
    j3_cfg_write(0x04, (cmd & 0xFFFF) | 0x3, 2);             // the command word only: leave the status bits alone
    say("command: 0x%04lX (IO + memory decode)", (unsigned long)(j3_cfg_read(0x04, 4) & 0xFFFF));
}
