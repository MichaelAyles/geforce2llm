# interface

The PC-side and FPGA-side software that drives the GeForce2 MX on the carrier. It will eventually run an LLM
on the card. For now the goal is bring-up: read the card's registers, then POST it and get "hello world" out of
its VGA port onto the USB capture card.

```
fpga/          PCI host for the DE0-Nano (Quartus 21.1.1 in a container)
  top.v          PLL, forwarded AGP_CLK, power-good / reset sequencing (spec section 8), executor
  pci_host.v     minimal single-transfer PCI master (one data phase per transaction, hardware retry)
  jtag_link.v    Virtual JTAG node: source / probe registers and a streamed record FIFO
  teensy_link.v  the J3 link from a Teensy 4.1 (frames in, responses out)
  sim/           iverilog test of teensy_link.v (cd fpga/sim; iverilog -g2012 -o tb.vvp tb.v dcfifo_model.v ../teensy_link.v; vvp tb.vvp)
  gen_pins.py    pins.qsf from the pin plan, cross-checked against the PCB
teensy/        Teensy 4.1 firmware (PlatformIO), all on lib/j3link (the J3 link as a C API):
  src/bridge/    USB serial <-> J3, driven by host/teensy.py (pio run -e bridge -t upload)
  src/post/      the bridge plus the VBIOS POST run on the Teensy (pio run -e post)
  src/doom/      Doom, drawing through the GeForce (pio run -e doom)
host/
  agp.py         config / memory / IO transactions over JTAG
  teensy.py      the same over the Teensy link
  post.py        POST the card: its VBIOS in an x86 emulator, with every access forwarded to the card
  modes.py       set display modes on a POSTed card, fill each with one colour, grab a frame of each
  replay.py      replay a recorded POST trace without the emulator
  say.py         write text into VGA text memory
  grab.py        one frame from the capture card to a PNG
vbios/         the card's VBIOS dump, traces and saved state (gitignored: NVIDIA/MSI firmware)
captures/      frames grabbed from the card's VGA output (first light, hello world)
```

## Use

```
make -C fpga            # build (first time: pulls docker.io/raetro/quartus:21.1.1)
make -C fpga program    # load into FPGA RAM only; a USB power cycle restores the flash image
python3 host/agp.py status
python3 host/agp.py id  # expect vendor 0x10DE, device 0x0110 (GeForce2 MX/MX 400) or 0x0111
python3 host/agp.py setup   # map BAR0 at 0xE0000000, BAR1 at 0xD0000000, enable decode
python3 host/agp.py boot    # PMC_BOOT_0
python3 host/grab.py frame.png
```

The card is driven only while `CARD_PGOOD` has been high for 10 ms. Then RST# is held for 200 ms with the
clock running, released, and the host waits ~1 s (2^25 clocks) before the first config cycle. The carrier's
Nano's LEDs show, from LED0: power good, reset released, ready, busy, last status ok, INTA#, REQ#, heartbeat.
From build 5 the carrier's debug header J3 carries the Teensy link instead of status LEDs.

## Links

JTAG (agp.py) streams about 15,000 writes a second but needs a full round trip of a few ms per read. The
Teensy 4.1 on J3 (teensy.py) is the fast path: USB high speed to the Teensy, then a 4-bit clocked link into the
FPGA (fpga/teensy_link.v has the frame format). Both feed the same executor and can be used together.

Teensy cable: hw/placement page, "Teensy 4.1 cable · J3" panel (100 ohm in series in each signal wire, ground
only, no power wires). The firmware leaves every pin as an input until `teensy.py enable`.

```
cd teensy && pio run -e bridge -t upload   # flash (press the Teensy's button the first time)
python3 host/teensy.py ident         # firmware and pin check
python3 host/teensy.py enable        # drive the link (FPGA build 5 or later must be loaded)
python3 host/teensy.py ping          # round trip through the FPGA executor
python3 host/teensy.py id            # config read of the card's ID over the link
python3 host/teensy.py bench 100000  # raw link throughput, one frame per record
python3 host/teensy.py bburst 1000000 # burst frames (build 7): framebuffer writes, 9 nibbles a word
```

## Road to "hello world"

Done 2026-12-07: `post.py --teensy`, then `modes.py 12 --text "hello world"` (captures/2026-12-07-hello-world.png).
The VGA-to-HDMI converter shows 640x480 at 60 Hz but not text mode's 720x400 at 70 Hz, so the text is drawn by
the BIOS in mode 12h. The capture card restarts its HDMI link whenever a stream opens: grab.py waits 5 s.

1. Config read of the vendor/device ID. Done: 0x011010DE (GeForce2 MX/MX 400, MSI MS-8816).
2. Map BAR0 (registers) and BAR1 (framebuffer), enable memory and IO decode, read the PMC boot register.
   Done: `agp.py setup`, `agp.py boot` reads PMC_BOOT_0 = 0x011000A1 (NV11 A1).
3. Read the VBIOS through the expansion ROM BAR.
4. POST the card: run the VBIOS init in an x86 emulator on the PC, forwarding its IO and memory accesses over
   the link.
5. Set VGA text mode 3, write "hello world" to 0xB8000, capture it.
