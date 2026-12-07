// J3 link: the Teensy 4.1 side of the FPGA's host link (interface/fpga/teensy_link.v). Shared by every Teensy
// build: the USB bridge (src/bridge), the on-Teensy VBIOS POST (src/post) and Doom (src/doom).
//
// Wiring (hw/placement page, "Teensy 4.1 cable"):
//   pin 19 D0  pin 18 D1  pin 14 D2  pin 15 D3   (GPIO6 bits 16-19)
//   pin 40 DIR (bit 20)   pin 41 READY (bit 21, input)   pin 17 CLK (bit 22)   pin 16 VALID (bit 23)
//
// Every call goes to the GeForce as a PCI transaction run by the FPGA (a single 32-bit data phase). Writes are
// posted: they queue in the FPGA (512 deep) and these calls return as soon as the frame is on the wire, about
// 1-2 us. Reads wait for the answer: about 4 us. Transactions reach the card in the order they were issued.
//
// Pins stay inputs until j3_enable(), which drives them only if the FPGA answers (READY high in write mode)
// within 20 us, so a Teensy wired to an unpowered FPGA, or one running another design, never drives against it.
#pragma once
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// PCI commands (the FPGA's record cmd field)
enum { J3_IO_READ = 0x2, J3_IO_WRITE = 0x3, J3_MEM_READ = 0x6, J3_MEM_WRITE = 0x7, J3_CFG_READ = 0xA, J3_CFG_WRITE = 0xB };
// PCI status of a read
enum { J3_OK = 0, J3_MASTER_ABORT = 1, J3_RETRY = 2, J3_TARGET_ABORT = 3, J3_TIMEOUT = 4, J3_LINK_ERROR = -1 };

void     j3_init(void);                      // cycle counter on, pins released (call once at start)
int      j3_enable(void);                    // drive the link; 1 if the FPGA answered, 0 (pins released) if not
void     j3_release(void);                   // every pin back to an input
int      j3_enabled(void);
int      j3_ready(void);                     // READY level now
uint32_t j3_check_pins(void);                // 0 if the core's pin masks are the GPIO6 bits assumed here
void     j3_set_delay(uint32_t cycles);      // CPU cycles between nibble stores (default 16; must be >= 14)
uint32_t j3_get_delay(void);

// --- writes (posted)
void j3_mem_write32(uint32_t addr, uint32_t v);                    // addr dword aligned
void j3_mem_write(uint32_t addr, uint32_t v, int size);            // size 1/2/4, any alignment (split as needed)
void j3_io_write(uint16_t port, uint32_t v, int size);             // size 1/2/4
void j3_cfg_write(uint8_t reg, uint32_t v, int size);              // the card's config space (bus 0 dev on AD16)
void j3_burst32(uint32_t addr, const uint32_t *words, uint32_t n); // n dwords at addr, addr+4, ... (memory)
// the general form: any write cmd and byte enables; fixed = every word to the same address (e.g. the DAC data port)
// Bursts need FPGA build 7 or later. 9 nibbles a word instead of 22: about 2.4x the rate of single writes.
void j3_burst(uint8_t cmd, uint32_t addr, uint8_t be_n, const uint32_t *words, uint32_t n, int fixed);

// --- reads (round trip)
int      j3_read(uint8_t cmd, uint32_t addr, uint8_t be_n, uint32_t *rdata);  // PCI status, or J3_LINK_ERROR
uint32_t j3_mem_read(uint32_t addr, int size);   // all ones on a master abort, as a PC chipset returns
uint32_t j3_io_read(uint16_t port, int size);
uint32_t j3_cfg_read(uint8_t reg, int size);
// read an 8-bit port until (value & mask) != 0 (stop_nonzero) or == 0; returns the value, *tries the reads used
uint8_t  j3_io_poll8(uint16_t port, uint8_t mask, int stop_nonzero, uint32_t max_tries, uint32_t *tries);

// fence: returns once every earlier transaction has run; the executor's 16-bit run / failed counters
int j3_ping(uint16_t *ran, uint16_t *failed);

// --- raw frames, for the USB bridge
void j3_send_raw(const uint8_t frame[11]);       // one 22-nibble frame as built by host/teensy.py frame()
int  j3_read_raw(uint8_t resp[6]);               // one 12-nibble response; 0 on timeout
void j3_read_mode(int on);                       // switch D direction around raw reads
// wiring test: levels {VALID, CLK, DIR, D3..D0} (bits 6..0), drive mask (same bits). D is driven only while DIR
// is driven high and READY confirms it. Leaves the link disabled (j3_enable again). Returns GPIO6 bits 16-23.
uint8_t j3_wiretest(uint8_t levels, uint8_t mask);

// counters
typedef struct { uint32_t frames, ready_timeouts, response_timeouts, link_errors; } j3_stats_t;
void j3_stats(j3_stats_t *s);

#ifdef __cplusplus
}
#endif
