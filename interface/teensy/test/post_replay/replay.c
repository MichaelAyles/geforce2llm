// PC test of the Teensy POST code (src/post/machine.c + x86emu): runs the VBIOS natively with a j3link stub that
// replays a recorded POST (vbios/post.trace, written by host/post.py). Every card access the emulator makes must
// be the next line of the trace: same kind, size, port/address and, for a write, value. Reads return the recorded
// value. Timer ports, the PIT, CMOS and int 15h/1Ah are not card accesses and never appear in the trace.
//
//   make                       build and run against ../../../vbios/ms8816.rom and post.trace
//   build/post_replay ROM TRACE [STATE]
//
// STATE (vbios/state_after_post.bin: RAM 0-9FFFF then C0000-FFFFF after post.py's POST) is compared with the
// emulator's memory afterwards. Exit status 0 only if the whole trace matched and was used up.
#include "machine.h"
#include "j3link.h"
#include "x86emu/x86emu.h"
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

enum { K_IN, K_OUT, K_RD, K_WR, K_CFGRD, K_CFGWR, K_POLL };
static const char *kind_name[] = {"IN", "OUT", "RD", "WR", "CFGRD", "CFGWR", "POLL"};

typedef struct {
    int kind, size;
    uint32_t addr, val;
    uint32_t imm, tries;     // POLL
    int stop_nonzero;        // POLL
} access_t;

static FILE *trace;
static char line[256], prev_lines[8][256];
static unsigned long line_no, matched;
static int free_run;         // after the trace: accept anything, reads give all ones
static unsigned long free_accesses;

static void stop_with(const char *fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    printf("\nMISMATCH at trace line %lu (after %lu matched): ", line_no, matched);
    vprintf(fmt, ap);
    va_end(ap);
    printf("\n  emulator at %04X:%04X\n  trace before it:\n", M.x86.R_CS, M.x86.R_IP);
    for (int i = 7; i >= 0; i--)
        if (prev_lines[i][0]) printf("    %s", prev_lines[i]);
    printf("  trace line: %s", line);
    exit(1);
}

static int next(access_t *a) {
    for (int i = 7; i > 0; i--) memcpy(prev_lines[i], prev_lines[i - 1], sizeof line);
    memcpy(prev_lines[0], line, sizeof line);
    if (!fgets(line, sizeof line, trace)) { line[0] = 0; return 0; }
    line_no++;
    char *tok[12];
    int n = 0;
    char buf[256];
    strcpy(buf, line);
    for (char *t = strtok(buf, " \t\r\n"); t && n < 12; t = strtok(NULL, " \t\r\n")) tok[n++] = t;
    if (n < 5) { printf("trace line %lu: cannot parse: %s", line_no, line); exit(2); }
    const char *op = tok[1];
    memset(a, 0, sizeof *a);
    a->addr = strtoul(tok[2], NULL, 16);
    if (!strcmp(op, "POLL")) {                         // POLL 03DA & 01 == 0: 8 reads, = 05
        a->kind = K_POLL;
        a->size = 1;
        a->imm = strtoul(tok[4], NULL, 16);
        a->stop_nonzero = !strcmp(tok[5], "!=");
        a->tries = strtoul(tok[7], NULL, 10);
        a->val = strtoul(tok[10], NULL, 16);
        return 1;
    }
    static const struct { const char *p; int kind; } kinds[] = {
        {"CFGRD", K_CFGRD}, {"CFGWR", K_CFGWR}, {"OUT", K_OUT}, {"IN", K_IN}, {"RD", K_RD}, {"WR", K_WR}};
    for (unsigned i = 0; i < sizeof kinds / sizeof kinds[0]; i++) {
        size_t l = strlen(kinds[i].p);
        if (!strncmp(op, kinds[i].p, l)) {
            a->kind = kinds[i].kind;
            a->size = atoi(op + l);
            a->val = strtoul(tok[4], NULL, 16);
            return 1;
        }
    }
    printf("trace line %lu: unknown access: %s", line_no, line);
    exit(2);
}

// the emulator made access (kind, size, addr[, val]): check it against the next trace line
static access_t expect(int kind, int size, uint32_t addr, uint32_t val) {
    access_t a;
    if (free_run) { free_accesses++; memset(&a, 0, sizeof a); a.val = 0xFFFFFFFF; a.tries = 1; return a; }
    if (!next(&a)) {
        line_no++;
        stop_with("%s%d %X: the trace has ended", kind_name[kind], size, addr);
    }
    int is_write = kind == K_OUT || kind == K_WR || kind == K_CFGWR;
    if (a.kind != kind || a.size != size || a.addr != addr || (is_write && a.val != val))
        stop_with("emulator did %s%d %X%s%X", kind_name[kind], size, addr, is_write ? " : " : "", is_write ? val : 0);
    matched++;
    if (matched % 500000 == 0) { printf("  [replay] %lu lines matched\n", matched); fflush(stdout); }
    return a;
}

// ------------------------------------------------------------------ the j3link API, replayed
void j3_init(void) {}
int j3_enable(void) { return 1; }
void j3_release(void) {}
int j3_enabled(void) { return 1; }
int j3_ready(void) { return 1; }
uint32_t j3_check_pins(void) { return 0; }
void j3_set_delay(uint32_t c) { (void)c; }
uint32_t j3_get_delay(void) { return 16; }

void j3_mem_write(uint32_t addr, uint32_t v, int size) { expect(K_WR, size, addr, v); }
void j3_mem_write32(uint32_t addr, uint32_t v) { expect(K_WR, 4, addr & ~3u, v); }
void j3_io_write(uint16_t port, uint32_t v, int size) { expect(K_OUT, size, port, v); }
void j3_cfg_write(uint8_t reg, uint32_t v, int size) { expect(K_CFGWR, size, reg, v); }
void j3_burst32(uint32_t addr, const uint32_t *w, uint32_t n) {
    for (uint32_t i = 0; i < n; i++) expect(K_WR, 4, addr + 4 * i, w[i]);
}

uint32_t j3_mem_read(uint32_t addr, int size) { return expect(K_RD, size, addr, 0).val; }
uint32_t j3_io_read(uint16_t port, int size) { return expect(K_IN, size, port, 0).val; }
uint32_t j3_cfg_read(uint8_t reg, int size) { return expect(K_CFGRD, size, reg, 0).val; }
int j3_read(uint8_t cmd, uint32_t addr, uint8_t be_n, uint32_t *rdata) {
    (void)cmd; (void)addr; (void)be_n; (void)rdata;
    printf("j3_read() is not replayed\n");
    exit(2);
}

uint8_t j3_io_poll8(uint16_t port, uint8_t mask, int stop_nonzero, uint32_t max_tries, uint32_t *tries) {
    (void)max_tries;
    access_t a = expect(K_POLL, 1, port, 0);
    if (!free_run && (a.imm != mask || a.stop_nonzero != !!stop_nonzero))
        stop_with("emulator polled %X & %02X %s 0", port, mask, stop_nonzero ? "!=" : "==");
    if (tries) *tries = a.tries;
    return a.val;
}

int j3_ping(uint16_t *ran, uint16_t *failed) {
    if (ran) *ran = 0;
    if (failed) *failed = 0;
    return 1;
}
void j3_send_raw(const uint8_t f[11]) { (void)f; }
int j3_read_raw(uint8_t r[6]) { (void)r; return 0; }
void j3_read_mode(int on) { (void)on; }
uint8_t j3_wiretest(uint8_t l, uint8_t m) { (void)l; (void)m; return 0; }
void j3_stats(j3_stats_t *s) { memset(s, 0, sizeof *s); }

// ------------------------------------------------------------------ platform
uint64_t plat_ns(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (uint64_t)t.tv_sec * 1000000000u + t.tv_nsec;
}
void plat_delay_us(uint32_t us) {
    struct timespec t = {us / 1000000, (long)(us % 1000000) * 1000};
    nanosleep(&t, NULL);
}
void plat_log(const char *s) { fputs(s, stdout); fflush(stdout); }

// ------------------------------------------------------------------
static const char *stop_name(int s) {
    static const char *n[] = {"returned", "halted", "unmapped access", "time limit", "out of RAM pages", "bad ROM",
                              "no ROM loaded", "link down"};
    return s >= 0 && s < 8 ? n[s] : "?";
}

static void show(const pm_result *r) {
    printf("  stop: %s; %lu IO (%lu poll loops) + %lu memory + %lu config accesses in %lu ms; %lu RAM pages\n",
           stop_name(r->stop), (unsigned long)r->n_io, (unsigned long)r->n_polls, (unsigned long)r->n_mem,
           (unsigned long)r->n_cfg, (unsigned long)r->ms, (unsigned long)r->pages);
    printf("  EAX=%08X EBX=%08X ECX=%08X EDX=%08X ESI=%08X EDI=%08X EBP=%08X ESP=%08X\n", r->regs.eax, r->regs.ebx,
           r->regs.ecx, r->regs.edx, r->regs.esi, r->regs.edi, r->regs.ebp, r->regs.esp);
    printf("  CS:IP=%04X:%04X DS=%04X ES=%04X SS=%04X FLAGS=%04X; int 10h vector %04X:%04X\n", r->regs.cs, r->regs.ip,
           r->regs.ds, r->regs.es, r->regs.ss, r->regs.flags, r->int10 >> 16, r->int10 & 0xFFFF);
}

static int compare_state(const char *path) {
    FILE *f = fopen(path, "rb");
    if (!f) { printf("state: cannot open %s (skipped)\n", path); return 0; }
    static uint8_t want[0xA0000 + 0x40000], got[sizeof want];
    size_t n = fread(want, 1, sizeof want, f);
    fclose(f);
    if (n != sizeof want) { printf("state: %s is %zu bytes, expected %zu (skipped)\n", path, n, sizeof want); return 0; }
    pm_read(0, got, 0xA0000);
    pm_read(0xC0000, got + 0xA0000, 0x40000);
    unsigned long diffs = 0;
    for (size_t i = 0; i < sizeof want; i++) {
        if (want[i] == got[i]) continue;
        uint32_t a = i < 0xA0000 ? i : i - 0xA0000 + 0xC0000;
        if (diffs++ < 16) printf("  state differs at %05X: post.py %02X, here %02X\n", a, want[i], got[i]);
    }
    printf("state after POST vs %s: %lu bytes differ (of %zu)\n", path, diffs, sizeof want);
    return diffs != 0;
}

int main(int argc, char **argv) {
    if (argc < 3) { fprintf(stderr, "usage: %s ROM TRACE [STATE]\n", argv[0]); return 2; }
    FILE *f = fopen(argv[1], "rb");
    if (!f) { perror(argv[1]); return 2; }
    size_t len = fread(pm_rom_buffer(), 1, PM_ROM_MAX + 1, f);
    fclose(f);
    if (!(trace = fopen(argv[2], "r"))) { perror(argv[2]); return 2; }

    if (pm_load(len) != PM_RETURNED) return 1;
    pm_result r;
    pm_post(&r, 0);
    show(&r);

    access_t a;
    unsigned long left = 0;
    while (next(&a)) left++;
    printf("replay: %lu trace lines matched, %lu left unused, POST %s\n", matched, left, stop_name(r.stop));
    int bad = r.stop != PM_RETURNED || left != 0;
    if (argc > 3) bad |= compare_state(argv[3]);

    // past the trace: an int 10h call through the same path as the USB command, the card replaced by all ones.
    // Only checks that a call goes in and comes back; the values mean nothing without the card.
    free_run = 1;
    pm_regs in = {0};
    in.eax = 0x4F00;                                        // VBE controller info into 0000:8000
    in.es = 0x0000;
    in.edi = 0x8000;
    pm_write(0x8000, (const uint8_t *)"VBE2", 4);
    pm_int(0x10, &in, &r, 5000);
    uint8_t sig[4];
    pm_read(0x8000, sig, 4);
    printf("int 10h AX=4F00 with the card answering all ones (%lu accesses): AX=%04X, signature %.4s\n",
           free_accesses, r.regs.eax & 0xFFFF, (char *)sig);
    show(&r);
    bad |= r.stop != PM_RETURNED;

    printf(bad ? "FAILED\n" : "OK\n");
    return bad;
}
