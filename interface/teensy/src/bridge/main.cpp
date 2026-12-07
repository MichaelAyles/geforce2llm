// Teensy 4.1 bridge between the PC (USB serial, 480 Mbit/s) and the FPGA's J3 link (lib/j3link, fpga/teensy_link.v).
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
//   'B' u32 addr, u16 n, n x u32                     memory writes to addr, addr+4, ... (burst frames)
//   'R' u16 n           -> 'R' u16 got, got x 6 bytes   read n responses (stops early on a 50 ms timeout)
//   'P' u8 levels, u8 mask -> 'P' u8 pins        wiring test (host/teensy.py wiretest)
//   'Q' u8 mode, u32 mask, u32 want, u32 max, 11-byte frame -> 'Q' u32 tries, u8 done, 6-byte response
//                       poll a read on the Teensy until (data & mask) == want (mode 0) / != want (mode 1)
//   'S'                 -> 'S' u32 frames, u32 ready timeouts, u32 response timeouts, u8 enabled, u8 READY, u16 delay
#include <Arduino.h>
#include <string.h>
#include "j3link.h"

// Builds that add commands of their own (src/post) link this file too and define app_command(): it gets every
// op byte the bridge does not know, reads the rest of the command from Serial and answers. Returns 0 if unknown.
extern "C" int app_command(int op) __attribute__((weak));
extern "C" void app_setup(void) __attribute__((weak));

static uint8_t buf[11 * 256];
static uint32_t words[1024];

static void put16(uint16_t v) { Serial.write(v & 0xFF); Serial.write(v >> 8); }
static void put32(uint32_t v) { put16(v & 0xFFFF); put16(v >> 16); }
static uint16_t get16() { uint8_t b[2]; Serial.readBytes((char *)b, 2); return b[0] | (b[1] << 8); }
static uint32_t get32() { uint8_t b[4]; Serial.readBytes((char *)b, 4); return b[0] | (b[1] << 8) | (b[2] << 16) | ((uint32_t)b[3] << 24); }

void setup() {
    j3_init();
    pinMode(LED_BUILTIN, OUTPUT);
    Serial.begin(0);
    Serial.setTimeout(1000);
    if (app_setup) app_setup();
}

void loop() {
    digitalWriteFast(LED_BUILTIN, j3_enabled());
    if (!Serial.available()) return;
    int op = Serial.read();
    switch (op) {
    case 'I': {
        char id[31] = "geforce2llm teensy link v2";
        Serial.write('I'); Serial.write((uint8_t *)id, sizeof id); put32(j3_check_pins());
        break;
    }
    case 'E': {
        uint8_t on = 0; Serial.readBytes((char *)&on, 1);
        if (on) j3_enable(); else j3_release();
        Serial.write('E'); Serial.write((j3_ready() ? 1 : 0) | (j3_enabled() ? 2 : 0));
        break;
    }
    case 'P': {
        uint8_t a[2]; Serial.readBytes((char *)a, 2);
        uint8_t pins = j3_wiretest(a[0], a[1]);
        Serial.write('P'); Serial.write(pins);
        break;
    }
    case 'Q': {
        // poll: run the frame (a read with the respond flag) again and again until (rdata & mask) == want
        // (mode 0) or != want (mode 1), max tries are used, or 2 s pass. Each try is one response consumed.
        uint8_t h[13], f[11], r[6] = {0};
        Serial.readBytes((char *)h, 13); Serial.readBytes((char *)f, 11);
        uint8_t mode = h[0];
        uint32_t mask, want, maxn, n = 0;
        memcpy(&mask, h + 1, 4); memcpy(&want, h + 5, 4); memcpy(&maxn, h + 9, 4);
        bool done = false;
        uint32_t t0 = millis();
        if (j3_enabled()) {
            while (n < maxn && millis() - t0 < 2000) {
                j3_send_raw(f);
                j3_read_mode(1);
                int ok = j3_read_raw(r);
                j3_read_mode(0);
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
        j3_set_delay(get16());
        Serial.write('D');
        break;
    case 'F': {
        uint32_t n = get16();
        while (n) {
            uint32_t k = n > 256 ? 256 : n;
            size_t got = Serial.readBytes((char *)buf, 11 * k);
            if (got != 11 * k) return;                         // the PC stopped mid-packet: resynchronise on the next op
            if (j3_enabled())
                for (uint32_t i = 0; i < k; i++) j3_send_raw(buf + 11 * i);
            n -= k;
        }
        break;
    }
    case 'B': {
        uint32_t addr = get32(), n = get16();
        while (n) {
            uint32_t k = n > 1024 ? 1024 : n;
            size_t got = Serial.readBytes((char *)words, 4 * k);
            if (got != 4 * k) return;
            if (j3_enabled()) j3_burst32(addr, words, k);
            addr += 4 * k; n -= k;
        }
        break;
    }
    case 'R': {
        uint32_t n = get16(), got = 0;
        static uint8_t r[6 * 256];
        if (n > 256) n = 256;
        if (j3_enabled()) {
            j3_read_mode(1);
            while (got < n && j3_read_raw(r + 6 * got)) got++;
            j3_read_mode(0);
        }
        Serial.write('R'); put16(got); Serial.write(r, 6 * got);
        break;
    }
    case 'S': {
        j3_stats_t s; j3_stats(&s);
        Serial.write('S'); put32(s.frames); put32(s.ready_timeouts); put32(s.response_timeouts);
        Serial.write(j3_enabled()); Serial.write(j3_ready() ? 1 : 0); put16(j3_get_delay());
        break;
    }
    default:
        if (app_command) app_command(op);                      // else: unknown byte, skip it
        break;
    }
    Serial.send_now();
}
