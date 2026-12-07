// Teensy 4.1 bridge between the PC (USB serial, 480 Mbit/s) and the FPGA's J3 link (interface/fpga/teensy_link.v).
//
// Wiring (hw/placement page, "Teensy 4.1 cable"; GND to J3.9 and J3.10). 100 ohm series resistors are recommended;
// without them the drivers are set weak and slow (enable_pins), which does most of the same job:
//   pin 19 D0  pin 18 D1  pin 14 D2  pin 15 D3   (GPIO6 bits 16-19: one store puts a nibble out)
//   pin 40 DIR (bit 20)   pin 41 READY (bit 21, input)   pin 17 CLK (bit 22)   pin 16 VALID (bit 23)
//
// The pins stay inputs until the PC sends 'E' 1, so a Teensy plugged in while the FPGA runs some other design
// never drives against it.
//
// PC protocol (host/teensy.py). Every command starts with one byte; numbers are little-endian.
//   'I'                 -> 'I' + 31-byte ident string (NUL padded) + u32 GPIO6 masks check (0 = pins as expected)
//   'E' u8 on           -> 'E' u8 bit0 READY, bit1 driving   drive the link (released again at once if READY does
//                                                not come up: FPGA unpowered or not running the link) or release
//   'D' u16 cycles      -> 'D'                       CPU cycles (600 MHz) between nibble stores, default 16
//   'F' u16 n, n x 11 bytes                          frames to the FPGA (no reply; errors are counted, see 'S')
//   'R' u16 n           -> 'R' u16 got, got x 6 bytes   read n responses (stops early on a 50 ms timeout)
//   'P' u8 levels, u8 mask -> 'P' u8 pins        wiring test (host/teensy.py wiretest)
//   'Q' u8 mode, u32 mask, u32 want, u32 max, 11-byte frame -> 'Q' u32 tries, u8 done, 6-byte response
//                       poll a read on the Teensy until (data & mask) == want (mode 0) / != want (mode 1)
//   'S'                 -> 'S' u32 frames, u32 ready timeouts, u32 response timeouts, u8 enabled, u8 READY, u16 delay
#include <Arduino.h>

static const uint8_t PIN_D[4] = {19, 18, 14, 15};
static const uint8_t PIN_DIR = 40, PIN_READY = 41, PIN_CLK = 17, PIN_VALID = 16;
static const uint32_t B_D = 0xFu << 16, B_DIR = 1u << 20, B_READY = 1u << 21, B_CLK = 1u << 22, B_VALID = 1u << 23;
static const uint32_t B_OUT = B_D | B_DIR | B_CLK | B_VALID;

static uint32_t others;          // GPIO6 bits that are not ours, kept as they were
static uint32_t clk_lvl = 0;     // B_CLK or 0
static uint32_t delay_cyc = 16;   // 0 rejected frames down to 8 (2026-12-07); 16 keeps a margin
static bool enabled = false;
static uint32_t n_frames = 0, n_ready_to = 0, n_resp_to = 0;
static uint8_t buf[11 * 256];

static inline void wait_cycles(uint32_t t0, uint32_t n) { while (ARM_DWT_CYCCNT - t0 < n) {} }
static inline bool ready() { return GPIO6_PSR & B_READY; }

static uint32_t check_pins() {
    // the masks the core reports for our pins must be the GPIO6 bits this code assumes
    uint32_t bad = 0;
    for (int i = 0; i < 4; i++)
        if (portOutputRegister(PIN_D[i]) != &GPIO6_DR || digitalPinToBitMask(PIN_D[i]) != (1u << (16 + i))) bad |= 1u << i;
    if (portOutputRegister(PIN_DIR) != &GPIO6_DR || digitalPinToBitMask(PIN_DIR) != B_DIR) bad |= 1u << 4;
    if (portOutputRegister(PIN_READY) != &GPIO6_DR || digitalPinToBitMask(PIN_READY) != B_READY) bad |= 1u << 5;
    if (portOutputRegister(PIN_CLK) != &GPIO6_DR || digitalPinToBitMask(PIN_CLK) != B_CLK) bad |= 1u << 6;
    if (portOutputRegister(PIN_VALID) != &GPIO6_DR || digitalPinToBitMask(PIN_VALID) != B_VALID) bad |= 1u << 7;
    return bad;
}

static void release_pins() {
    for (int i = 0; i < 4; i++) pinMode(PIN_D[i], INPUT);
    pinMode(PIN_DIR, INPUT); pinMode(PIN_CLK, INPUT); pinMode(PIN_VALID, INPUT); pinMode(PIN_READY, INPUT);
    enabled = false;
}

static void enable_pins() {
    others = GPIO6_DR & ~B_OUT;
    clk_lvl = 0;
    GPIO6_DR = others | B_DIR;                 // levels first, then switch the pins to outputs
    for (int i = 0; i < 4; i++) pinMode(PIN_D[i], OUTPUT);
    pinMode(PIN_DIR, OUTPUT); pinMode(PIN_CLK, OUTPUT); pinMode(PIN_VALID, OUTPUT);
    pinMode(PIN_READY, INPUT);
    // gentle drivers in place of the series resistors: DSE 2 (~75 ohm output impedance at 3.3 V, about the
    // cable's impedance, so the driver source-terminates the line), low speed, slow slew
    static const uint8_t outs[] = {19, 18, 14, 15, 40, 17, 16};
    for (uint8_t p : outs) *portControlRegister(p) = IOMUXC_PAD_DSE(2) | IOMUXC_PAD_SPEED(0);
    enabled = true;
}

static bool wait_ready_write() {               // write mode: READY = the FPGA has room for 64 frames
    uint32_t t0 = millis();
    while (!ready())
        if (millis() - t0 > 50) { n_ready_to++; return false; }
    return true;
}

// one frame = 22 nibbles, least significant first; VALID with the first
static void send_frame(const uint8_t *f) {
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
    n_frames++;
}

static void read_mode(bool on) {
    uint32_t t = ARM_DWT_CYCCNT;
    if (on) {
        GPIO6_GDIR &= ~B_D;                    // let go of D first
        wait_cycles(t, 60);
        GPIO6_DR = others | clk_lvl;           // DIR low: the FPGA drives D after it has seen this
    } else {
        GPIO6_DR = others | B_DIR | clk_lvl;   // DIR high: the FPGA lets go of D ...
        wait_cycles(t, 120);                   // ... ~4 samples later; 200 ns is plenty
        GPIO6_GDIR |= B_D;
    }
    wait_cycles(ARM_DWT_CYCCNT, 120);
}

// one response = 12 nibbles; each CLK toggle asks for the next, READY == CLK says it is on D
static bool read_response(uint8_t *r) {
    for (int i = 0; i < 12; i++) {
        clk_lvl ^= B_CLK;
        GPIO6_DR = others | clk_lvl;
        uint32_t want = clk_lvl ? B_READY : 0, t0 = millis();
        uint32_t psr;
        while (((psr = GPIO6_PSR) & B_READY) != want)
            if (millis() - t0 > 50) { n_resp_to++; return false; }
        psr = GPIO6_PSR;                       // once more, after READY: D settled with it
        uint8_t nib = (psr >> 16) & 0xF;
        if (i & 1) r[i >> 1] |= nib << 4; else r[i >> 1] = nib;
    }
    return true;
}

static void put16(uint16_t v) { Serial.write(v & 0xFF); Serial.write(v >> 8); }
static void put32(uint32_t v) { put16(v & 0xFFFF); put16(v >> 16); }
static uint16_t get16() { uint8_t b[2]; Serial.readBytes((char *)b, 2); return b[0] | (b[1] << 8); }

void setup() {
    ARM_DEMCR |= ARM_DEMCR_TRCENA;
    ARM_DWT_CTRL |= ARM_DWT_CTRL_CYCCNTENA;
    release_pins();
    pinMode(LED_BUILTIN, OUTPUT);
    Serial.begin(0);
    Serial.setTimeout(1000);
}

void loop() {
    digitalWriteFast(LED_BUILTIN, enabled);
    if (!Serial.available()) return;
    int op = Serial.read();
    switch (op) {
    case 'I': {
        char id[31] = "geforce2llm teensy link v1";
        Serial.write('I'); Serial.write((uint8_t *)id, sizeof id); put32(check_pins());
        break;
    }
    case 'E': {
        uint8_t on = 0; Serial.readBytes((char *)&on, 1);
        // interlock: a powered FPGA running the link holds READY high in write mode (room for frames). If it is
        // not up within 20 us (FPGA unpowered, other design, cable off), let go again at once.
        if (on && !check_pins()) {
            enable_pins();
            delayMicroseconds(20);
            if (!ready()) release_pins();
        } else release_pins();
        Serial.write('E'); Serial.write((ready() ? 1 : 0) | (enabled ? 2 : 0));
        break;
    }
    case 'P': {
        // wiring test: u8 levels {VALID, CLK, DIR, D3..D0} (bits 6..0), u8 drive mask (same bits); drives those
        // pins (D only while DIR is driven high and READY confirms it, so never against the FPGA), keeps driving until the next 'P' or
        // 'E', and answers with GPIO6 bits 16-23 as read back: {VALID, CLK, READY, DIR, D3..D0}
        uint8_t a[2]; Serial.readBytes((char *)a, 2);
        uint8_t lv = a[0], dm = a[1];
        if (!(dm & 0x10) || !(lv & 0x10)) dm &= ~0x0F;           // DIR not driven high: leave D alone
        uint32_t v = others | ((lv & 0x0F) << 16) | ((lv & 0x10) ? B_DIR : 0) | ((lv & 0x20) ? B_CLK : 0) |
                     ((lv & 0x40) ? B_VALID : 0);
        uint32_t m = ((dm & 0x0F) << 16) | ((dm & 0x10) ? B_DIR : 0) | ((dm & 0x20) ? B_CLK : 0) | ((dm & 0x40) ? B_VALID : 0);
        if (!enabled) others = GPIO6_DR & ~B_OUT;
        static const uint8_t outs[] = {19, 18, 14, 15, 40, 17, 16};
        for (uint8_t p : outs) *portControlRegister(p) = IOMUXC_PAD_DSE(2) | IOMUXC_PAD_SPEED(0);
        GPIO6_DR = (GPIO6_DR & ~B_OUT) | (v & B_OUT);
        // everything but D first; D only once READY says the FPGA has seen DIR high and let go of D
        GPIO6_GDIR = (GPIO6_GDIR & ~B_OUT) | (m & ~B_D);
        delayMicroseconds(5);
        if ((m & B_D) && ready()) GPIO6_GDIR |= m & B_D;
        enabled = false;                                         // 'F'/'R' need a proper 'E' 1 first
        delayMicroseconds(5);
        Serial.write('P'); Serial.write((uint8_t)((GPIO6_PSR >> 16) & 0xFF));
        break;
    }
    case 'Q': {
        // poll: u8 mode, u32 mask, u32 want, u32 max tries, then one 11-byte frame (a read with the respond flag).
        // Runs the frame again and again until (rdata & mask) == want (mode 0) or != want (mode 1), max tries are
        // used, or 2 s pass. -> 'Q' u32 tries, u8 done, 6-byte last response. Each try is one response consumed.
        uint8_t h[13], f[11], r[6] = {0};
        Serial.readBytes((char *)h, 13); Serial.readBytes((char *)f, 11);
        uint8_t mode = h[0];
        uint32_t mask, want, maxn, n = 0;
        memcpy(&mask, h + 1, 4); memcpy(&want, h + 5, 4); memcpy(&maxn, h + 9, 4);
        bool done = false;
        uint32_t t0 = millis();
        if (enabled) {
            while (n < maxn && millis() - t0 < 2000) {
                if (!ready()) { if (!wait_ready_write()) break; }
                send_frame(f);
                read_mode(true);
                bool ok = read_response(r);
                read_mode(false);
                if (!ok) break;
                n++;
                uint32_t v = r[0] | (r[1] << 8) | (r[2] << 16) | ((uint32_t)r[3] << 24);
                if (((v & mask) == want) != (mode == 1)) { done = true; break; }
            }
        }
        Serial.write('Q'); put32(n); Serial.write(done ? 1 : 0); Serial.write(r, 6);
        break;
    }
    case 'D':
        delay_cyc = get16();
        Serial.write('D');
        break;
    case 'F': {
        uint32_t n = get16();
        while (n) {
            uint32_t k = n > 256 ? 256 : n;
            size_t got = Serial.readBytes((char *)buf, 11 * k);
            if (got != 11 * k) return;                         // the PC stopped mid-packet: resynchronise on the next op
            if (enabled)
                for (uint32_t i = 0; i < k; i++) {
                    if ((i & 31) == 0 && !wait_ready_write()) break;
                    send_frame(buf + 11 * i);
                }
            n -= k;
        }
        break;
    }
    case 'R': {
        uint32_t n = get16(), got = 0;
        static uint8_t r[6 * 256];
        if (n > 256) n = 256;
        if (enabled) {
            read_mode(true);
            while (got < n && read_response(r + 6 * got)) got++;
            read_mode(false);
        }
        Serial.write('R'); put16(got); Serial.write(r, 6 * got);
        break;
    }
    case 'S':
        Serial.write('S'); put32(n_frames); put32(n_ready_to); put32(n_resp_to);
        Serial.write(enabled); Serial.write(ready() ? 1 : 0); put16(delay_cyc);
        break;
    default:
        break;                                                 // unknown byte: skip it
    }
    Serial.send_now();
}
