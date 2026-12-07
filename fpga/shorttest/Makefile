# DE0-Nano carrier short test: build, program and run over JTAG with Quartus 21.1.1 in a container.
#   make            compile -> output_files/shorttest.sof
#   make program    load the .sof into the FPGA over the USB-Blaster (SRAM only; the EPCS flash is untouched,
#                   so a power cycle brings back whatever was there before)
#   make run        drive each pin over JTAG, log to run.log and print the report (analyze.py)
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

output_files/shorttest.sof: shorttest.v shorttest.qsf shorttest.sdc
	$(RUN) quartus_sh --flow compile shorttest

program: output_files/shorttest.sof
	$(RUNUSB) quartus_pgm -m jtag -c 1 -o "p;output_files/shorttest.sof@1"

run:
	$(RUNUSB) quartus_stp -t run.tcl $$(python3 analyze.py --dbg-idx) | tee run.log
	python3 analyze.py run.log

jtag:
	$(RUNUSB) jtagconfig

clean:
	rm -rf db incremental_db output_files *.qpf *.qws run.log

.PHONY: program run jtag clean
