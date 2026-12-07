// J3 link implementation: see j3link.h and interface/fpga/teensy_link.v for the wire protocol.
#include "j3link.h"
#include <Arduino.h>
#include <string.h>

static const uint8_t PIN_D[4] = {19, 18, 14, 15};
static const uint8_t PIN_DIR = 40, PIN_READY = 41, PIN_CLK = 17, PIN_VALID = 16;
static const uint32_t B_D = 0xFu << 16, B_DIR = 1u << 20, B_READY = 1u << 21, B_CLK = 1u << 22, B_VALID = 1u << 23;
static const uint32_t B_OUT = B_D | B_DIR | B_CLK | B_VALID;
static const uint8_t OUTS[] = {19, 18, 14, 15, 40, 17, 16};

static uint32_t others;            // GPIO6 bits that are not ours, kept as they were
static uint32_t clk_lvl = 0;       // B_CLK or 0
static uint32_t delay_cyc = 16;    // 0 rejected frames down to 8 (2026-12-07); 16 keeps a margin
static bool enabled = false;
static uint32_t since_check = 0;   // frames since READY (FIFO room) was last checked
static j3_stats_t st;

static inline void wait_cycles(uint32_t t0, uint32_t n) { while (ARM_DWT_CYCCNT - t0 < n) {} }

extern "C" {

int j3_ready(void) { return (GPIO6_PSR & B_READY) ? 1 : 0; }
int j3_enabled(void) { return enabled; }
void j3_set_delay(uint32_t c) { delay_cyc = c < 8 ? 8 : c; }
uint32_t j3_get_delay(void) { return delay_cyc; }
void j3_stats(j3_stats_t *s) { *s = st; }

uint32_t j3_check_pins(void) {
    uint32_t bad = 0;
    for (int i = 0; i < 4; i++)
        if (portOutputRegister(PIN_D[i]) != &GPIO6_DR || digitalPinToBitMask(PIN_D[i]) != (1u << (16 + i))) bad |= 1u << i;
    if (portOutputRegister(PIN_DIR) != &GPIO6_DR || digitalPinToBitMask(PIN_DIR) != B_DIR) bad |= 1u << 4;
    if (portOutputRegister(PIN_READY) != &GPIO6_DR || digitalPinToBitMask(PIN_READY) != B_READY) bad |= 1u << 5;
    if (portOutputRegister(PIN_CLK) != &GPIO6_DR || digitalPinToBitMask(PIN_CLK) != B_CLK) bad |= 1u << 6;
    if (portOutputRegister(PIN_VALID) != &GPIO6_DR || digitalPinToBitMask(PIN_VALID) != B_VALID) bad |= 1u << 7;
    return bad;
}

void j3_release(void) {
    for (int i = 0; i < 4; i++) pinMode(PIN_D[i], INPUT);
    pinMode(PIN_DIR, INPUT); pinMode(PIN_CLK, INPUT); pinMode(PIN_VALID, INPUT); pinMode(PIN_READY, INPUT);
    enabled = false;
}

void j3_init(void) {
    ARM_DEMCR |= ARM_DEMCR_TRCENA;
    ARM_DWT_CTRL |= ARM_DWT_CTRL_CYCCNTENA;
    j3_release();
}

int j3_enable(void) {
    if (j3_check_pins()) { j3_release(); return 0; }
    others = GPIO6_DR & ~B_OUT;
    clk_lvl = 0;
    GPIO6_DR = others | B_DIR;                 // levels first, then switch the pins to outputs
    for (int i = 0; i < 4; i++) pinMode(PIN_D[i], OUTPUT);
    pinMode(PIN_DIR, OUTPUT); pinMode(PIN_CLK, OUTPUT); pinMode(PIN_VALID, OUTPUT);
    pinMode(PIN_READY, INPUT);
    // gentle drivers in place of series resistors: DSE 2 (~75 ohm, about the cable's impedance), slow
    for (uint8_t p : OUTS) *portControlRegister(p) = IOMUXC_PAD_DSE(2) | IOMUXC_PAD_SPEED(0);
    enabled = true;
    since_check = 0;
    // interlock: only a powered FPGA running the link holds READY high in write mode
    delayMicroseconds(20);
    if (!j3_ready()) { j3_release(); return 0; }
    return 1;
}

static bool wait_room(void) {               // write mode: READY = the FPGA has room for 64 frames
    uint32_t t0 = millis();
    while (!j3_ready())
        if (millis() - t0 > 50) { st.ready_timeouts++; return false; }
    return true;
}

// 22 nibbles, least significant first; VALID with the first
static void send_frame(const uint8_t *f) {
    if (++since_check >= 32 || !j3_ready()) { since_check = 0; if (!wait_room()) return; }
    uint32_t t = ARM_DWT_CYCCNT;
    for (int i = 0; i < 22; i++) {
        uint32_t nib = (i & 1) ? (f[i >> 1] >> 4) : (f[i >> 1] & 0xF);
        clk_lvl ^= B_CLK;
        uint32_t v = others | B_DIR | clk_lvl | (nib << 16) | (i == 0 ? B_VALID : 0);
        wait_cycles(t, delay_cyc);
        GPIO6_DR = v;
        t = ARM_DWT_CYCCNT;
    }
    wait_cycles(t, delay_cyc);
    st.frames++;
}

uint8_t j3_wiretest(uint8_t lv, uint8_t dm) {
    if (!(dm & 0x10) || !(lv & 0x10)) dm &= ~0x0F;           // DIR not driven high: leave D alone
    uint32_t v = ((lv & 0x0F) << 16) | ((lv & 0x10) ? B_DIR : 0) | ((lv & 0x20) ? B_CLK : 0) | ((lv & 0x40) ? B_VALID : 0);
    uint32_t m = ((dm & 0x0F) << 16) | ((dm & 0x10) ? B_DIR : 0) | ((dm & 0x20) ? B_CLK : 0) | ((dm & 0x40) ? B_VALID : 0);
    if (!enabled) others = GPIO6_DR & ~B_OUT;
    for (uint8_t p : OUTS) *portControlRegister(p) = IOMUXC_PAD_DSE(2) | IOMUXC_PAD_SPEED(0);
    GPIO6_DR = (GPIO6_DR & ~B_OUT) | v;
    GPIO6_GDIR = (GPIO6_GDIR & ~B_OUT) | (m & ~B_D);         // everything but D first
    delayMicroseconds(5);
    if ((m & B_D) && j3_ready()) GPIO6_GDIR |= m & B_D;
    enabled = false;
    delayMicroseconds(5);
    return (GPIO6_PSR >> 16) & 0xFF;
}

void j3_send_raw(const uint8_t frame[11]) { if (enabled) send_frame(frame); }

void j3_read_mode(int on) {
    uint32_t t = ARM_DWT_CYCCNT;
    if (on) {
        GPIO6_GDIR &= ~B_D;                    // let go of D first
        wait_cycles(t, 60);
        GPIO6_DR = others | clk_lvl;           // DIR low: the FPGA drives D after it has seen this
    } else {
        GPIO6_DR = others | B_DIR | clk_lvl;   // DIR high: the FPGA lets go of D ~4 samples later
        wait_cycles(t, 120);
        GPIO6_GDIR |= B_D;
    }
    wait_cycles(ARM_DWT_CYCCNT, 120);
}

// 12 nibbles; each CLK toggle asks for the next, READY == CLK says it is on D
int j3_read_raw(uint8_t r[6]) {
    for (int i = 0; i < 12; i++) {
        clk_lvl ^= B_CLK;
        GPIO6_DR = others | clk_lvl;
        uint32_t want = clk_lvl ? B_READY : 0, t0 = millis();
        while ((GPIO6_PSR & B_READY) != want)
            if (millis() - t0 > 50) { st.response_timeouts++; return 0; }
        uint32_t psr = GPIO6_PSR;              // once more, after READY: D settled with it
        uint8_t nib = (psr >> 16) & 0xF;
        if (i & 1) r[i >> 1] |= nib << 4; else r[i >> 1] = nib;
    }
    return 1;
}

static void build(uint8_t f[11], uint8_t cmd, uint32_t addr, uint32_t wdata, uint8_t be_n, uint8_t flags) {
    // [31:0] wdata  [63:32] addr  [67:64] be_n  [71:68] cmd  [75:72] flags  [79:76] 0xA  [87:80] sum of bytes 0-9
    f[0] = wdata; f[1] = wdata >> 8; f[2] = wdata >> 16; f[3] = wdata >> 24;
    f[4] = addr; f[5] = addr >> 8; f[6] = addr >> 16; f[7] = addr >> 24;
    f[8] = (be_n & 0xF) | (cmd << 4);
    f[9] = (flags & 0xF) | 0xA0;
    uint8_t s = 0;
    for (int i = 0; i < 10; i++) s += f[i];
    f[10] = s;
}

static void post(uint8_t cmd, uint32_t addr, uint32_t wdata, uint8_t be_n) {
    if (!enabled) return;
    uint8_t f[11];
    build(f, cmd, addr, wdata, be_n, 0);
    send_frame(f);
}

// one frame with the respond flag, then its answer
static int transact(uint8_t cmd, uint32_t addr, uint32_t wdata, uint8_t be_n, uint32_t *rdata) {
    if (!enabled) { st.link_errors++; return J3_LINK_ERROR; }
    uint8_t f[11], r[6];
    build(f, cmd, addr, wdata, be_n, 1);
    send_frame(f);
    j3_read_mode(1);
    int ok = j3_read_raw(r);
    j3_read_mode(0);
    if (!ok || (r[4] >> 4) != 5) { st.link_errors++; return J3_LINK_ERROR; }
    *rdata = r[0] | (r[1] << 8) | (r[2] << 16) | ((uint32_t)r[3] << 24);
    return r[4] & 7;
}

void j3_mem_write32(uint32_t addr, uint32_t v) { post(J3_MEM_WRITE, addr & ~3u, v, 0); }

void j3_mem_write(uint32_t addr, uint32_t v, int size) {
    while (size > 0) {                         // split at dword boundaries
        uint32_t lane = addr & 3, n = 4 - lane;
        if ((int)n > size) n = size;
        uint8_t be = ((1u << n) - 1) << lane;
        post(J3_MEM_WRITE, addr & ~3u, (v << (8 * lane)), 0xF & ~be);
        v >>= 8 * n; addr += n; size -= n;
    }
}

void j3_io_write(uint16_t port, uint32_t v, int size) {
    uint32_t lane = port & 3;
    uint8_t be = ((1u << size) - 1) << lane;
    post(J3_IO_WRITE, port, v << (8 * lane), 0xF & ~be);
}

void j3_cfg_write(uint8_t reg, uint32_t v, int size) {
    uint32_t lane = reg & 3, d;
    uint8_t be = ((1u << size) - 1) << lane;
    transact(J3_CFG_WRITE, (1u << 16) | (reg & 0xFC), v << (8 * lane), 0xF & ~be, &d);   // non-posted
}

// burst: one header frame (marker B, wdata = count), then 9 nibbles a word: 8 data + check (sum + index) mod 16
void j3_burst(uint8_t cmd, uint32_t addr, uint8_t be_n, const uint32_t *w, uint32_t n, int fixed) {
    if (!enabled) return;
    while (n) {
        uint32_t k = n > 65535 ? 65535 : n;
        uint8_t f[11];
        build(f, cmd, addr, k, be_n, fixed ? 2 : 0);
        f[9] = (f[9] & 0x0F) | 0xB0;
        uint8_t s = 0;
        for (int i = 0; i < 10; i++) s += f[i];
        f[10] = s;
        send_frame(f);
        for (uint32_t i = 0; i < k; i++) {
            if (!j3_ready() && !wait_room()) return;   // FIFO full for 50 ms: give up; the next VALID ends the burst
            uint32_t v = w[i], c = i;
            uint32_t t = ARM_DWT_CYCCNT;
            for (int j = 0; j < 9; j++) {
                uint32_t nib;
                if (j < 8) { nib = (v >> (4 * j)) & 0xF; c += nib; } else nib = c & 0xF;
                clk_lvl ^= B_CLK;
                uint32_t o = others | B_DIR | clk_lvl | (nib << 16);
                wait_cycles(t, delay_cyc);
                GPIO6_DR = o;
                t = ARM_DWT_CYCCNT;
            }
            wait_cycles(t, delay_cyc);
        }
        st.frames += k;
        since_check = 32;                      // check READY before the next frame
        w += k; n -= k;
        if (!fixed) addr += 4 * k;
    }
}

void j3_burst32(uint32_t addr, const uint32_t *w, uint32_t n) { j3_burst(J3_MEM_WRITE, addr & ~3u, 0, w, n, 0); }

int j3_read(uint8_t cmd, uint32_t addr, uint8_t be_n, uint32_t *rdata) { return transact(cmd, addr, 0, be_n, rdata); }

uint32_t j3_mem_read(uint32_t addr, int size) {
    uint32_t v = 0;
    int got = 0;
    while (got < size) {
        uint32_t lane = addr & 3, n = 4 - lane;
        if ((int)n > size - got) n = size - got;
        uint8_t be = ((1u << n) - 1) << lane;
        uint32_t d;
        int s = transact(J3_MEM_READ, addr & ~3u, 0, 0xF & ~be, &d);
        if (s != J3_OK) d = 0xFFFFFFFF;
        v |= ((d >> (8 * lane)) & ((n == 4) ? 0xFFFFFFFF : ((1u << (8 * n)) - 1))) << (8 * got);
        addr += n; got += n;
    }
    return v;
}

uint32_t j3_io_read(uint16_t port, int size) {
    uint32_t lane = port & 3, d;
    uint8_t be = ((1u << size) - 1) << lane;
    if (transact(J3_IO_READ, port, 0, 0xF & ~be, &d) != J3_OK) d = 0xFFFFFFFF;
    d >>= 8 * lane;
    return size == 4 ? d : d & ((1u << (8 * size)) - 1);
}

uint32_t j3_cfg_read(uint8_t reg, int size) {
    uint32_t d, lane = reg & 3;
    if (transact(J3_CFG_READ, (1u << 16) | (reg & 0xFC), 0, 0, &d) != J3_OK) d = 0xFFFFFFFF;
    d >>= 8 * lane;
    return size == 4 ? d : d & ((1u << (8 * size)) - 1);
}

uint8_t j3_io_poll8(uint16_t port, uint8_t mask, int stop_nonzero, uint32_t max_tries, uint32_t *tries) {
    uint32_t n = 0;
    uint8_t v = 0xFF;
    uint32_t t0 = millis();
    while (n < max_tries && millis() - t0 < 2000) {
        v = j3_io_read(port, 1);
        n++;
        if (((v & mask) != 0) == (stop_nonzero != 0)) break;
    }
    if (tries) *tries = n;
    return v;
}

int j3_ping(uint16_t *ran, uint16_t *failed) {
    uint32_t d = 0;
    int s = transact(0, 0, 0, 0, &d);
    if (ran) *ran = d & 0xFFFF;
    if (failed) *failed = d >> 16;
    return s == J3_LINK_ERROR ? 0 : 1;
}

}  // extern "C"
