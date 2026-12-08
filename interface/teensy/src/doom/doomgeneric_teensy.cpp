// Doom on the Teensy 4.1, video through the GeForce (doomgeneric platform: DG_Init, DG_DrawFrame, DG_SleepMs,
// DG_GetTicksMs, DG_GetKey, DG_SetWindowTitle, plus doom_platform.h).
//
// Before this runs, the PC POSTs the card and sets VBE mode 0x101 (host/post.py --teensy, then host/doom_mode.py,
// with the bridge firmware), then this firmware is loaded. It does no BIOS calls: it writes pixels into the linear
// framebuffer and the palette into the DAC (dg_video.c).
//
// The WAD lives in a raw region of the program flash, 0x60300000-0x607BFFFF (4.75 MB, under the EEPROM
// emulation area), as a packed image (wad_image.h) that Doom uses in place through the memory-mapped flash: lumps
// are never copied into RAM. The region is filled
//   - over USB serial by host/doom_wad.py (any time: the firmware takes the command in every state), or
//   - from the SD card at boot (DOOM_SD): DOOM1.WAD, DOOM.WAD, DOOMU.WAD, DOOM2.WAD or FREEDOOM1.WAD in the root,
//     copied if the region is empty or holds a different file.
// The header is written last and checked (with a CRC of the whole image) at every boot.
//
// Memory: the Doom zone is RAM2 (DMAMEM, DOOM_ZONE_RAM2_KB) plus whatever RAM1 (DTCM) is left between the end of
// .bss and the stack (keeping DOOM_STACK_KB for the stack); with DOOM_PSRAM, an 8 MB PSRAM chip (EXTMEM) instead.
//
// USB serial protocol (host/doom_keys.py, host/doom_wad.py). Commands start with 0xA5; anything else is ignored.
//   A5 'D' k / A5 'U' k             key k (doomkeys.h code) down / up
//   A5 'W' u32 size u32 crc u32 src_size char name[32], then size bytes   write a packed WAD image to the flash
//                                   region, then reboot. Replies "@WAD OK ..." or "@WAD ERROR ...".
//   A5 'V'                          send every pixel again (after the mode was set again from the PC)
//   A5 'S'                          toggle the once-every-5-s "@STAT" line (frames/s, dwords a frame)
//   A5 'B'                          reboot
//   A5 'G'                          (DOOM_GPU builds) switch between the GeForce's 3D engine and the software
//                                   renderer
//   A5 'F'                          (DOOM_GPU builds) how GPU frames reach the screen, in turn: page flip
//                                   (PCRTC_START, the default), copy FB1 to FB0 on the card, draw into FB0
//   A5 'X' n                        (DOOM_GPU builds) gpu_debug = n, bits that leave parts out (gpu_render.c): 1 walls,
//                                   2 floors and ceilings, 4 sprites, 8 full bright, 128 sprite clipping
// Text from the firmware (Doom's console output, "@..." status lines) goes the other way.
//
// Optional: a USB keyboard on the Teensy's USB host port (DOOM_USBHOST, USBHost_t36).
#include <Arduino.h>
#include <string.h>
#include <stdarg.h>
#include <stdlib.h>
#include "j3link.h"

#ifndef DOOM_USBHOST
#define DOOM_USBHOST 1
#endif
#ifndef DOOM_SD
#define DOOM_SD 1
#endif
#if DOOM_USBHOST
#include <USBHost_t36.h>
#endif
#if DOOM_SD
#include <SD.h>
#endif

// Teensy's keylayouts.h (USB keyboard) defines KEY_ENTER, KEY_F1, ... with other values: Doom's win from here on
#undef KEY_ENTER
#undef KEY_TAB
#undef KEY_BACKSPACE
#undef KEY_PAUSE
#undef KEY_MINUS
#undef KEY_EQUALS
#undef KEY_HOME
#undef KEY_END
#undef KEY_PGUP
#undef KEY_PGDN
#undef KEY_INS
#undef KEY_DEL
#undef KEY_CAPSLOCK
#undef KEY_NUMLOCK
#undef KEY_SCRLCK
#undef KEY_PRTSCR
#undef KEY_ESCAPE
#undef KEY_F1
#undef KEY_F2
#undef KEY_F3
#undef KEY_F4
#undef KEY_F5
#undef KEY_F6
#undef KEY_F7
#undef KEY_F8
#undef KEY_F9
#undef KEY_F10
#undef KEY_F11
#undef KEY_F12

extern "C" {
#include "doomgeneric.h"
#include "doomkeys.h"
#include "z_zone.h"
#include "doom_platform.h"
#include "wad_image.h"
#ifdef DOOM_GPU
#include "gpu_render.h"
#endif
void eepromemu_flash_write(void *addr, const void *data, uint32_t len);
void eepromemu_flash_erase_64K_block(void *addr);
extern unsigned long _flashimagelen, _ebss, _estack;
}

#ifndef DOOM_ZONE_RAM2_KB
#define DOOM_ZONE_RAM2_KB 416
#endif
#ifndef DOOM_STACK_KB
#define DOOM_STACK_KB 24
#endif
#ifndef DOOM_PSRAM_ZONE_KB
#define DOOM_PSRAM_ZONE_KB 6144
#endif

#define WAD_REGION      0x60300000u     // program image must end below this (checked at boot)
#define WAD_REGION_END  0x607C0000u     // EEPROM emulation and the restore program are above
#define WAD_REGION_SIZE (WAD_REGION_END - WAD_REGION)

const uint8_t *dg_wad;
uint32_t dg_wad_size;

#ifdef DOOM_PSRAM
EXTMEM static uint8_t zone_mem[DOOM_PSRAM_ZONE_KB * 1024] __attribute__((aligned(32)));
#else
DMAMEM static uint8_t zone_mem[DOOM_ZONE_RAM2_KB * 1024] __attribute__((aligned(32)));
#endif

static bool stats_on = true;
static uint32_t stat_t0, stat_frames;
static uint64_t stat_dwords;
// the status lines under the picture (dg_video_text), once a second
static uint32_t ov_t0, ov_frames, ov_dwords, ov_send_us;

// ---------------------------------------------------------------- LED

static void blink(uint32_t period_ms)
{
    digitalWriteFast(LED_BUILTIN, (millis() / (period_ms / 2)) & 1);
}

// ---------------------------------------------------------------- key queue

static struct { uint8_t pressed, key; } keyq[64];
static volatile uint8_t kq_head, kq_tail;

static void key_event(int pressed, uint8_t key)
{
    if (!key || (uint8_t)(kq_tail - kq_head) >= 64)
        return;
    keyq[kq_tail & 63].pressed = pressed;
    keyq[kq_tail & 63].key = key;
    kq_tail++;
}

#if DOOM_USBHOST
USBHost usbhost;
USBHub hub1(usbhost);
KeyboardController keyboard(usbhost);

// HID usage -> Doom key (doomkeys.h). Modifiers come as 103 + bit (LCtrl LShift LAlt LGUI RCtrl RShift RAlt RGUI).
static uint8_t hid_to_doom(uint8_t u)
{
    if (u >= 4 && u <= 29) return 'a' + (u - 4);
    if (u >= 30 && u <= 38) return '1' + (u - 30);
    if (u >= 58 && u <= 67) return KEY_F1 + (u - 58);
    switch (u) {
    case 39: return '0';
    case 40: return KEY_ENTER;
    case 41: return KEY_ESCAPE;
    case 42: return KEY_BACKSPACE;
    case 43: return KEY_TAB;
    case 44: return KEY_USE;            // space
    case 45: return KEY_MINUS;
    case 46: return KEY_EQUALS;
    case 47: return '[';
    case 48: return ']';
    case 49: return '\\';
    case 51: return ';';
    case 52: return '\'';
    case 53: return '`';
    case 54: return ',';
    case 55: return '.';
    case 56: return '/';
    case 68: return KEY_F11;
    case 69: return KEY_F12;
    case 72: return KEY_PAUSE;
    case 79: return KEY_RIGHTARROW;
    case 80: return KEY_LEFTARROW;
    case 81: return KEY_DOWNARROW;
    case 82: return KEY_UPARROW;
    case 103 + 0: case 103 + 4: return KEY_FIRE;    // ctrl
    case 103 + 1: case 103 + 5: return KEY_RSHIFT;  // shift: run
    case 103 + 2: case 103 + 6: return KEY_RALT;    // alt: strafe
    }
    return 0;
}

static void usb_press(uint8_t u) { key_event(1, hid_to_doom(u)); }
static void usb_release(uint8_t u) { key_event(0, hid_to_doom(u)); }
#endif

// ---------------------------------------------------------------- flash writer (WAD region)

typedef struct {
    uint32_t addr;          // next byte goes here
    uint32_t erased_to;     // flash below this (and from WAD_REGION) is erased
    uint32_t fill;
    uint8_t page[256] __attribute__((aligned(4)));
} flashw_t;

static void flashw_begin(flashw_t *w)
{
    w->addr = WAD_REGION + WADIMG_DATA_OFFSET;
    w->erased_to = WAD_REGION;
    w->fill = 0;
    eepromemu_flash_erase_64K_block((void *)WAD_REGION);   // the old header goes first: the region is now invalid
    w->erased_to = WAD_REGION + 0x10000;
}

static void flashw_flush(flashw_t *w)
{
    if (!w->fill)
        return;
    uint32_t page_addr = w->addr - w->fill;
    while (page_addr + 256 > w->erased_to) {
        eepromemu_flash_erase_64K_block((void *)w->erased_to);
        w->erased_to += 0x10000;
    }
    eepromemu_flash_write((void *)page_addr, w->page, w->fill);
    w->fill = 0;
}

static int flashw_write(void *ctx, const void *buf, uint32_t n)
{
    flashw_t *w = (flashw_t *)ctx;
    const uint8_t *p = (const uint8_t *)buf;
    while (n) {
        if (w->addr >= WAD_REGION_END)
            return 1;
        uint32_t k = 256 - (w->addr & 255);
        if (k > n) k = n;
        memcpy(w->page + w->fill, p, k);
        w->fill += k;
        w->addr += k;
        p += k;
        n -= k;
        if (!(w->addr & 255))
            flashw_flush(w);
    }
    return 0;
}

static void write_header(uint32_t size, uint32_t crc, uint32_t src_size, uint32_t src_crc, const char *name)
{
    static wadimg_header_t h __attribute__((aligned(4)));
    wadimg_make_header(&h, size, crc, src_size, src_crc, name);
    eepromemu_flash_write((void *)WAD_REGION, &h, sizeof h);
}

// ---------------------------------------------------------------- USB serial commands

static void reboot(void)
{
    Serial.flush();
    delay(100);
    SCB_AIRCR = 0x05FA0004;             // system reset
    while (1) ;
}

static bool read_exact(void *buf, uint32_t n, uint32_t timeout_ms)
{
    uint8_t *p = (uint8_t *)buf;
    uint32_t t0 = millis();
    while (n) {
        int a = Serial.available();
        if (a > 0) {
            int k = Serial.readBytes((char *)p, a < (int)n ? a : (int)n);
            p += k;
            n -= k;
            t0 = millis();
        } else if (millis() - t0 > timeout_ms) {
            return false;
        } else {
            yield();
        }
    }
    return true;
}

// 'W': receive a packed image and write it to the flash region. Doom stops (its WAD is being overwritten); the
// Teensy reboots afterwards whatever happens.
static void upload_wad(void)
{
    struct { uint32_t size, crc, src_size; char name[32]; } h;
    if (!read_exact(&h, sizeof h, 2000)) {
        Serial.println("@WAD ERROR header timeout");
        return;
    }
    h.name[31] = 0;
    if (h.size < 12 || h.size > WAD_REGION_SIZE - WADIMG_DATA_OFFSET) {
        Serial.printf("@WAD ERROR size %lu: the region holds %lu bytes\n", (unsigned long)h.size,
                      (unsigned long)(WAD_REGION_SIZE - WADIMG_DATA_OFFSET));
        return;
    }
    if (0x60000000u + (uint32_t)&_flashimagelen > WAD_REGION) {
        Serial.println("@WAD ERROR the program reaches into the WAD region");
        return;
    }
    j3_release();                       // nothing more goes to the card until the reboot
    Serial.printf("@WAD receiving %lu bytes (%s)\n", (unsigned long)h.size, h.name);
    static flashw_t w;
    flashw_begin(&w);
    DMAMEM static uint8_t buf[4096];
    uint32_t got = 0, crc = 0;
    while (got < h.size) {
        uint32_t k = h.size - got < sizeof buf ? h.size - got : sizeof buf;
        if (!read_exact(buf, k, 5000)) {
            Serial.printf("@WAD ERROR timeout after %lu bytes\n", (unsigned long)got);
            reboot();
        }
        crc = wadimg_crc32(crc, buf, k);
        flashw_write(&w, buf, k);
        got += k;
        digitalWriteFast(LED_BUILTIN, (got >> 16) & 1);
    }
    flashw_flush(&w);
    uint32_t fcrc = wadimg_crc32(0, (const void *)(WAD_REGION + WADIMG_DATA_OFFSET), h.size);
    if (crc != h.crc || fcrc != h.crc) {
        Serial.printf("@WAD ERROR CRC: sent %08lX, received %08lX, in flash %08lX\n", (unsigned long)h.crc,
                      (unsigned long)crc, (unsigned long)fcrc);
        reboot();
    }
    write_header(h.size, h.crc, h.src_size, 0, h.name);
    Serial.printf("@WAD OK %lu bytes, CRC %08lX: rebooting\n", (unsigned long)h.size, (unsigned long)h.crc);
    reboot();
}

#ifdef DOOM_GPU
static bool gpu_ready;                  // gpu_init succeeded once (textures are in VRAM)

static void gpu_toggle(void)
{
    if (dg_gpu_active) {
        gpu_shutdown();
        dg_video_mode = DOOM_VIDEO_MODE;
        dg_video_init();
        Serial.println("@GPU off: software renderer");
    } else if (gpu_ready) {
        gpu_resume();
        Serial.println("@GPU on: the GeForce's 3D engine draws the view");
    }
}

extern "C" uint32_t gpu_micros(void) { return micros(); }

extern "C" void gpu_log(const char *fmt, ...)
{
    char buf[320];
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(buf, sizeof buf, fmt, ap);
    va_end(ap);
    Serial.println(buf);
}
#endif

static void poll_serial(void)
{
    static int state;                   // 0 idle, 1 after A5, 2/3 waiting for the key of D/U, 4 for X's byte
    while (Serial.available()) {
        int c = Serial.read();
        switch (state) {
        case 0:
            if (c == 0xA5) state = 1;
            break;
        case 1:
            state = 0;
            if (c == 'D') state = 2;
            else if (c == 'U') state = 3;
#ifdef DOOM_GPU
            else if (c == 'X') state = 4;
#endif
            else if (c == 'W') upload_wad();
            else if (c == 'V') dg_video_invalidate();
            else if (c == 'S') stats_on = !stats_on;
            else if (c == 'B') reboot();
#ifdef DOOM_GPU
            else if (c == 'G') gpu_toggle();
            else if (c == 'F') gpu_set_present((gpu_present + 1) % 3);
#endif
            else if (c == 0xA5) state = 1;
            break;
        case 2:
        case 3:
            key_event(state == 2, (uint8_t)c);
            state = 0;
            break;
#ifdef DOOM_GPU
        case 4:
            gpu_debug = c;
            Serial.printf("@GPU debug %d\n", c);
            state = 0;
            break;
#endif
        }
    }
}

static void pump_input(void)
{
    poll_serial();
#if DOOM_USBHOST
    usbhost.Task();
#endif
}

// ---------------------------------------------------------------- WAD from the SD card

#if DOOM_SD
static int sd_read(void *ctx, uint32_t off, void *buf, uint32_t n)
{
    File *f = (File *)ctx;
    return !f->seek(off) || f->read(buf, n) != n;
}

static void wad_from_sd(void)
{
    static const char *const names[] = {"DOOM1.WAD", "DOOM.WAD", "DOOMU.WAD", "DOOM2.WAD", "FREEDOOM1.WAD"};
    if (!SD.begin(BUILTIN_SDCARD)) {
        Serial.println("@SD no card");
        return;
    }
    for (const char *name : names) {
        File f = SD.open(name);
        if (!f)
            continue;
        uint32_t size = f.size();
        wadimg_header_t h;
        memcpy(&h, (const void *)WAD_REGION, sizeof h);
        const uint8_t *w;
        uint32_t ws;
        if (!wadimg_check((const uint8_t *)WAD_REGION, WAD_REGION_SIZE, 0, &w, &ws) && h.src_size == size &&
            !strcmp(h.name, name)) {
            Serial.printf("@SD %s is already in flash\n", name);
            f.close();
            return;
        }
        if (0x60000000u + (uint32_t)&_flashimagelen > WAD_REGION) {
            Serial.println("@SD the program reaches into the WAD region");
            f.close();
            return;
        }
        Serial.printf("@SD copying %s (%lu bytes) to flash\n", name, (unsigned long)size);
        static flashw_t fw;
        flashw_begin(&fw);
        uint32_t out_size, out_crc;
        const char *err = wadimg_pack(sd_read, &f, size, flashw_write, &fw, WAD_REGION_SIZE - WADIMG_DATA_OFFSET,
                                      &out_size, &out_crc, zone_mem, sizeof zone_mem);   // zone not in use yet
        flashw_flush(&fw);
        f.close();
        if (err) {
            Serial.printf("@SD %s: %s\n", name, err);
            return;
        }
        write_header(out_size, out_crc, size, 0, name);
        Serial.printf("@SD %s packed to %lu bytes in flash\n", name, (unsigned long)out_size);
        return;
    }
    Serial.println("@SD no WAD on the card");
}
#endif

// ---------------------------------------------------------------- doom_platform.h

unsigned char *DG_ZoneBase(int *size)
{
#ifdef DOOM_PSRAM
    extern uint8_t external_psram_size;     // MB, found by the startup code
    if (external_psram_size * 1024u * 1024u < sizeof zone_mem) {
        Serial.printf("@MEM DOOM_PSRAM build, but %u MB of PSRAM found\n", external_psram_size);
        DG_Exit(-1);
    }
#endif
    *size = sizeof zone_mem;
    return zone_mem;
}

void DG_Exit(int code)
{
    Serial.printf("@DOOM EXIT %d\n", code);
    if (code == 0) {                    // "Quit Game": there is no DOS to go back to, so start Doom again
        Serial.println("@DOOM restarting");
        Serial.flush();
        delay(500);
        SCB_AIRCR = 0x05FA0004;         // system reset
    }
    j3_release();
    while (1) {                         // the WAD upload and reboot commands still work
        blink(code ? 200 : 1000);
        poll_serial();
    }
}

// ---------------------------------------------------------------- doomgeneric

void DG_Init(void)
{
    // the link to the card: retry (fast blink) until the FPGA answers
    while (!j3_enable()) {
        Serial.println("@J3 the FPGA does not answer (READY low): retrying");
        uint32_t t0 = millis();
        while (millis() - t0 < 1000) {
            blink(100);
            poll_serial();
        }
    }
    digitalWriteFast(LED_BUILTIN, 1);
    dg_video_init();
    stat_t0 = ov_t0 = millis();
}

#ifdef DOOM_GPU
static uint32_t ov_gpu_frames0;
static uint64_t ov_gpu_dw0;
#endif

static void overlay(uint32_t now)
{
    uint32_t dt = now - ov_t0;
    if (dt < 1000) return;
    char l0[96], l1[96];
    uint32_t fps10 = ov_frames * 10000u / dt;
    uint32_t dw = ov_frames ? ov_dwords / ov_frames : 0;
    uint32_t kdps = (uint32_t)((uint64_t)ov_dwords * 1000u / dt / 1000u);         // thousand dwords a second
    uint32_t busy = ov_send_us / (dt * 10u);                                      // % of the time spent sending
    j3_stats_t s;
    j3_stats(&s);
    int locked, peak, freeb, largest;
    Z_Stats(&locked, &peak, &freeb, &largest);
    uint32_t up = now / 1000;
    snprintf(l0, sizeof l0, " GeForce2 MX <- FPGA <- Teensy 4.1 | %lu.%lu fps | %lu dw/frame | %lu.%02lu M dw/s",
             (unsigned long)(fps10 / 10), (unsigned long)(fps10 % 10), (unsigned long)dw,
             (unsigned long)(kdps / 1000), (unsigned long)(kdps % 1000 / 10));
    snprintf(l1, sizeof l1, " link %lu frames, %lu waits | sending %lu%% | zone %d/%dK peak %dK | %02lu:%02lu:%02lu",
             (unsigned long)s.frames, (unsigned long)s.ready_timeouts, (unsigned long)busy, locked / 1024,
             (locked + freeb) / 1024, peak / 1024, (unsigned long)(up / 3600), (unsigned long)(up / 60 % 60),
             (unsigned long)(up % 60));
#ifdef DOOM_GPU
    if (dg_gpu_active) {
        uint32_t fr = gpu_stats.frames - ov_gpu_frames0;
        uint32_t gdw = fr ? (uint32_t)((gpu_stats.dwords_total - ov_gpu_dw0) / fr) : 0;
        snprintf(l0, sizeof l0, " GeForce2 MX 3D engine, 640x480 | %lu.%lu fps | %lu push + %lu overlay dw/frame",
                 (unsigned long)(fps10 / 10), (unsigned long)(fps10 % 10), (unsigned long)gdw, (unsigned long)dw);
        snprintf(l1, sizeof l1, " %lu ss %lu quads %lu polys %lu spr | emit %lu us wait %lu us | %luK zone | %02lu:%02lu:%02lu",
                 (unsigned long)gpu_stats.subsectors, (unsigned long)gpu_stats.quads, (unsigned long)gpu_stats.polys,
                 (unsigned long)gpu_stats.sprites, (unsigned long)gpu_stats.emit_us, (unsigned long)gpu_stats.wait_us,
                 (locked + freeb) / 1024, (unsigned long)(up / 3600), (unsigned long)(up / 60 % 60),
                 (unsigned long)(up % 60));
        gpu_set_status(stats_on ? l0 : NULL, l1);
        ov_gpu_frames0 = gpu_stats.frames;
        ov_gpu_dw0 = gpu_stats.dwords_total;
    }
#endif
    dg_video_text(0, l0, 255, 255, 255);
    dg_video_text(1, l1, 255, 220, 64);
    ov_t0 = now;
    ov_frames = ov_dwords = ov_send_us = 0;
}

void DG_DrawFrame(void)
{
    uint32_t us0 = micros();
#ifdef DOOM_GPU
    static bool gpu_tried;
    if (!gpu_tried) {                   // here, not in DG_Init: the textures are loaded (R_Init) by the first frame
        gpu_tried = true;
        gpu_ready = gpu_init() == 0;
        if (!gpu_ready) {
            Serial.println("@GPU bring-up failed: software renderer");
            dg_video_mode = DOOM_VIDEO_MODE;
            dg_video_init();
        }
    }
    if (dg_gpu_active)
        gpu_frame(I_VideoBuffer);           // Doom's screen as the overlay, then kick, wait, flip
    else
#endif
    dg_video_frame(I_VideoBuffer);
    ov_send_us += micros() - us0;
    ov_frames++;
    ov_dwords += dg_video_stats.dwords;
    overlay(millis());
    stat_frames++;
    stat_dwords += dg_video_stats.dwords;
    uint32_t now = millis();
    if (now - stat_t0 >= 5000) {
        if (stats_on) {
            j3_stats_t s;
            j3_stats(&s);
            uint32_t fps10 = stat_frames * 10000u / (now - stat_t0);
            Serial.printf("@STAT %lu.%lu frames/s, %lu dwords a frame, %lu link frames, %lu READY timeouts\n",
                          (unsigned long)(fps10 / 10), (unsigned long)(fps10 % 10),
                          (unsigned long)(stat_frames ? stat_dwords / stat_frames : 0), (unsigned long)s.frames,
                          (unsigned long)s.ready_timeouts);
#ifdef DOOM_GPU
            if (dg_gpu_active) {
                static uint32_t f0;
                static uint64_t d0;
                uint32_t fr = gpu_stats.frames - f0;
                Serial.printf("@GPUSTAT %lu push dwords a frame (last %lu: %lu ss, %lu quads, %lu polys, %lu sprites, "
                              "%lu state), emit %lu us, wait %lu us, vsync %lu us, %lu resets\n",
                              (unsigned long)(fr ? (gpu_stats.dwords_total - d0) / fr : 0),
                              (unsigned long)gpu_stats.dwords, (unsigned long)gpu_stats.subsectors,
                              (unsigned long)gpu_stats.quads, (unsigned long)gpu_stats.polys,
                              (unsigned long)gpu_stats.sprites, (unsigned long)gpu_stats.state,
                              (unsigned long)gpu_stats.emit_us, (unsigned long)gpu_stats.wait_us,
                              (unsigned long)gpu_stats.vsync_us, (unsigned long)gpu_stats.resets);
                f0 = gpu_stats.frames;
                d0 = gpu_stats.dwords_total;
            }
#endif
        }
        stat_t0 = now;
        stat_frames = 0;
        stat_dwords = 0;
    }
    pump_input();
}

void DG_SleepMs(uint32_t ms)
{
    uint32_t t0 = millis();
    do {
        pump_input();
    } while (millis() - t0 < ms);
}

uint32_t DG_GetTicksMs(void)
{
    return millis();
}

int DG_GetKey(int *pressed, unsigned char *key)
{
    pump_input();
    if (kq_head == kq_tail)
        return 0;
    *pressed = keyq[kq_head & 63].pressed;
    *key = keyq[kq_head & 63].key;
    kq_head++;
    return 1;
}

void DG_SetWindowTitle(const char *title)
{
    Serial.printf("@TITLE %s\n", title);
}

// ---------------------------------------------------------------- no file system
// Doom opens its config file and savegames with stdio: every open fails (defaults are used, saving says it
// could not), and the newlib calls behind it need these.
#include <errno.h>
extern "C" {
int _open(const char *path, int flags, int mode) { (void)path; (void)flags; (void)mode; errno = ENOENT; return -1; }
int _unlink(const char *path) { (void)path; errno = ENOENT; return -1; }
int _link(const char *a, const char *b) { (void)a; (void)b; errno = ENOENT; return -1; }
int mkdir(const char *path, mode_t mode) { (void)path; (void)mode; errno = ENOSYS; return -1; }
}

// ---------------------------------------------------------------- Arduino

void setup()
{
    j3_init();
    pinMode(LED_BUILTIN, OUTPUT);
    Serial.begin(0);
    uint32_t t0 = millis();
    while (!Serial && millis() - t0 < 1500) ;   // give the PC a moment to open the port (console output)
#if DOOM_USBHOST
    usbhost.begin();
    keyboard.attachRawPress(usb_press);
    keyboard.attachRawRelease(usb_release);
#endif
    Serial.printf("@DOOM Teensy 4.1 Doom (doomgeneric), video through the GeForce. Program %lu KB of flash, WAD "
                  "region 0x%08lX-0x%08lX\n", (unsigned long)((uint32_t)&_flashimagelen / 1024),
                  (unsigned long)WAD_REGION, (unsigned long)WAD_REGION_END);

    if (0x60000000u + (uint32_t)&_flashimagelen > WAD_REGION) {
        Serial.println("@DOOM ERROR the program has grown into the WAD region: move WAD_REGION up");
        DG_Exit(-1);
    }
#if DOOM_SD
    wad_from_sd();
#endif
    const char *err;
    while ((err = wadimg_check((const uint8_t *)WAD_REGION, WAD_REGION_SIZE, 1, &dg_wad, &dg_wad_size))) {
        Serial.printf("@WAD none in flash (%s): send one with host/doom_wad.py\n", err);
        t0 = millis();
        while (millis() - t0 < 3000) {
            blink(1000);
            poll_serial();              // 'W' writes it and reboots
        }
    }
    const wadimg_header_t *h = (const wadimg_header_t *)WAD_REGION;
    Serial.printf("@WAD %s, %lu bytes at 0x%08lX\n", h->name, (unsigned long)dg_wad_size, (unsigned long)dg_wad);

    static char arg0[] = "doom";
    static char *argv[16] = {arg0};
    int argc = 1;
#ifdef DOOM_ARGS
    static char args[] = DOOM_ARGS;     // e.g. -DDOOM_ARGS='"-warp 1 1"'
    for (char *s = strtok(args, " "); s && argc < 15; s = strtok(NULL, " "))
        argv[argc++] = s;
#endif
    doomgeneric_Create(argc, argv);     // Z_Init (DG_ZoneBase) ... DG_Init ... the first frame
}

// called by Z_Init once the zone is set up: hand it what RAM1 has left
void DG_ZoneExtra(void)
{
#ifndef DOOM_PSRAM
    uint32_t lo = ((uint32_t)&_ebss + 32 + 31) & ~31u;          // past the 32-byte stack-overflow trap
    uint32_t hi = (uint32_t)&_estack - DOOM_STACK_KB * 1024;
    if (hi > lo + 4096) {
        Z_AddRegion((void *)lo, hi - lo);
        Serial.printf("@MEM zone: %u KB RAM2 + %lu KB RAM1 (0x%08lX-0x%08lX), stack %u KB\n",
                      (unsigned)(sizeof zone_mem / 1024), (unsigned long)((hi - lo) / 1024), (unsigned long)lo,
                      (unsigned long)hi, (unsigned)DOOM_STACK_KB);
    } else {
        Serial.printf("@MEM zone: %u KB RAM2, no RAM1 to spare\n", (unsigned)(sizeof zone_mem / 1024));
    }
#else
    Serial.printf("@MEM zone: %u KB PSRAM\n", (unsigned)(sizeof zone_mem / 1024));
#endif
}

void loop()
{
    doomgeneric_Tick();
}
