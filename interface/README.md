# interface

The PC-side and FPGA-side software that drives the GeForce2 MX on the carrier. It will eventually run an LLM
on the card. For now the goal is bring-up: read the card's registers, then POST it and get "hello world" out of
its VGA port onto the USB capture card.

```
fpga/          PCI host for the DE0-Nano (Quartus 21.1.1 in a container)
  top.v          PLL, forwarded AGP_CLK, power-good / reset sequencing (spec section 8), JTAG link
  pci_host.v     minimal single-transfer PCI master (one data phase per transaction)
  gen_pins.py    pins.qsf from the pin plan, cross-checked against the PCB
host/
  agp.py         config / memory / IO transactions over JTAG (Sources and Probes)
  grab.py        one frame from the capture card to a PNG
```

## Use

```
make -C fpga            # build (first time: pulls docker.io/raetro/quartus:21.1.1)
make -C fpga program    # load into FPGA RAM only; a USB power cycle restores the flash image
python3 host/agp.py status
python3 host/agp.py id  # expect vendor 0x10DE, device 0x0110 (GeForce2 MX/MX 400) or 0x0111
python3 host/grab.py frame.png
```

The card is driven only while `CARD_PGOOD` has been high for 10 ms. Then RST# is held for 200 ms with the
clock running, released, and the host waits ~1 s (2^25 clocks) before the first config cycle. The carrier's
debug LEDs show, from DBG0: power good, reset released, ready, busy, last status ok, INTA#, REQ#, heartbeat.

The JTAG link is slow (a few ms per transaction), which is fine for config space and a VBIOS POST, but not
for bulk transfers. A faster link comes later.

## Known board fault

AD2 and AD4 are shorted (found by `fpga/shorttest`, most likely solder between card fingers A62 and A63 on the
carrier's bottom face). Until it is fixed, `agp.py` refuses transactions that would drive those two lines to
different levels and flags read data where they differ. Config register 0x00 is safe either way.

## Road to "hello world"

1. Config read of the vendor/device ID.
2. Map BAR0 (registers) and BAR1 (framebuffer), enable memory and IO decode, read the PMC boot register.
3. Read the VBIOS through the expansion ROM BAR.
4. POST the card: run the VBIOS init in an x86 emulator on the PC, forwarding its IO and memory accesses over
   the link.
5. Set VGA text mode 3, write "hello world" to 0xB8000, capture it.
