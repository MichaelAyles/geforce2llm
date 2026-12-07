# geforce2llm interface FPGA build (PCI host over JTAG), Quartus 21.1.1 in a container.
#   make            compile -> output_files/top.sof
#   make program    load the .sof into the FPGA over the USB-Blaster (SRAM only; the EPCS flash is untouched,
#                   so a power cycle brings back whatever was there before)
#   make flash      write the design into the Nano's EPCS64 configuration flash (through a serial flash loader
#                   image, so the FPGA is reconfigured: the card is reset), so it starts up with it at power-on
#   make jtag       list the JTAG chain
IMAGE  ?= docker.io/raetro/quartus:21.1.1
ENGINE ?= $(shell command -v docker || command -v podman)
# rootless podman maps container root to you; docker needs --user so the build output is yours
USEROPT := $(if $(findstring podman,$(ENGINE)),,--user $(shell id -u):$(shell id -g))
# SELinux (Fedora) needs the bind mount relabelled
MNT    := $(if $(findstring podman,$(ENGINE)),:z,)
RUN    := $(ENGINE) run --rm $(USEROPT) -e HOME=/tmp -v $(CURDIR):/build$(MNT) -w /build $(IMAGE)
# the USB-Blaster node is root-only on the host (docker), so the programmer runs as root with the USB bus mapped in
RUNUSB := $(ENGINE) run --rm --privileged -v /dev/bus/usb:/dev/bus/usb -v $(CURDIR):/build$(MNT) -w /build $(IMAGE)

output_files/top.sof: top.v pci_host.v jtag_link.v teensy_link.v top.qsf top.sdc pins.qsf
	python3 gen_pins.py
	$(RUN) quartus_sh --flow compile top

program: output_files/top.sof
	$(RUNUSB) quartus_pgm -m jtag -c 1 -o "p;output_files/top.sof@1"

output_files/top.jic: output_files/top.sof
	$(RUN) quartus_cpf -c -d EPCS64 -s EP4CE22 output_files/top.sof output_files/top.jic

flash: output_files/top.jic
	$(RUNUSB) quartus_pgm -m jtag -c 1 -o "ipv;output_files/top.jic"
	$(RUNUSB) quartus_pgm -m jtag -c 1 -o "p;output_files/top.sof@1"

jtag:
	$(RUNUSB) jtagconfig

clean:
	rm -rf db incremental_db output_files *.qpf *.qws

.PHONY: program flash jtag clean
