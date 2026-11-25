# DE0-Nano Larsen scanner: build and program with Quartus 21.1.1 in Docker.
#   make            compile -> output_files/larsen.sof
#   make program    load the .sof into the FPGA over the USB-Blaster (SRAM only; the EPCS flash is untouched,
#                   so a power cycle brings back whatever was there before)
#   make jtag       list the JTAG chain
IMAGE ?= raetro/quartus:21.1.1
UIDGID := $(shell id -u):$(shell id -g)
RUN    := docker run --rm --user $(UIDGID) -e HOME=/tmp -v $(CURDIR):/build -w /build $(IMAGE)
# the USB-Blaster node is root-only on the host, so the programmer runs as root with the USB bus mapped in
RUNUSB := docker run --rm --privileged -v /dev/bus/usb:/dev/bus/usb -v $(CURDIR):/build -w /build $(IMAGE)

output_files/larsen.sof: larsen.v larsen.qsf larsen.sdc
	$(RUN) quartus_sh --flow compile larsen

program: output_files/larsen.sof
	$(RUNUSB) quartus_pgm -m jtag -c 1 -o "p;output_files/larsen.sof@1"

jtag:
	$(RUNUSB) jtagconfig

clean:
	rm -rf db incremental_db output_files *.qpf *.qws

.PHONY: program jtag clean
