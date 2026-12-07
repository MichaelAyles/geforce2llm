# Host test of the Teensy Doom port (see host_main.c). Needs a WAD outside the repository:
#   make WAD=/path/to/doom1.wad test        title screen + attract demo, and E1M1 with scripted movement
#   make WAD=/path/to/doom1.wad zone-min    smallest zone (KB) that gets through the E1M1 run
# Screenshots (PPM, and PNG if Python's PIL is there) and per-frame CSVs go to OUT.
DOOM   := ../../src/doom
CORE   := $(DOOM)/core
J3     := ../../lib/j3link
OUT    ?= out
WAD    ?= $(DOOM_WAD)
# the Teensy's zone: 416 KB of RAM2 + about 85 KB of RAM1 (the @MEM line at boot gives the exact figure). On this
# 64-bit build Doom's structures are bigger than on the Teensy (pointers), so a run that fits here fits there.
ZONE   ?= 416
ZONE2  ?= 85
MODE   ?= 0

CC     ?= gcc
CFLAGS ?= -O2 -g
CFLAGS += -std=gnu99 -fno-strict-aliasing -Wno-unused-result -Wno-format-truncation -Wno-pointer-sign \
          -DCMAP256 -DDOOM_NO_WIPE -DNORMALUNIX -DLINUX -D_DEFAULT_SOURCE \
          -I$(CORE) -I$(DOOM) -I$(J3) -I.

CORE_SRC := $(wildcard $(CORE)/*.c)
SRC      := $(CORE_SRC) $(DOOM)/dg_video.c $(DOOM)/wad_image.c host_main.c j3link_fake.c
OBJ      := $(patsubst %.c,build/%.o,$(notdir $(SRC)))

vpath %.c $(CORE) $(DOOM) .

all: doom_host

doom_host: $(OBJ)
	$(CC) $(CFLAGS) -o $@ $(OBJ) -lm

build/%.o: %.c | build
	$(CC) $(CFLAGS) -w -c $< -o $@

build:
	mkdir -p build

$(OUT):
	mkdir -p $(OUT)

check-wad:
	@test -n "$(WAD)" -a -f "$(WAD)" || { echo "set WAD=/path/to/doom1.wad (not in the repository)"; exit 1; }

# title screen, then the attract loop (demos on E1M5 / E1M3 / E1M7 for the shareware WAD)
title: doom_host check-wad | $(OUT)
	./doom_host --wad $(WAD) --zone $(ZONE) --zone2 $(ZONE2) --mode $(MODE) --frames 1400 --out $(OUT) \
	    --shot 20,200,400,700,1000,1300 --csv $(OUT)/title.csv

# E1M1 (skill 3), walking forward, turning, firing, opening the first door
e1m1: doom_host check-wad | $(OUT)
	./doom_host --wad $(WAD) --zone $(ZONE) --zone2 $(ZONE2) --mode $(MODE) --frames 700 --out $(OUT) \
	    --shot 30,120,250,400,520,690 --csv $(OUT)/e1m1.csv \
	    --key 40:up:70 --key 115:left:12 --key 130:up:60 --key 150:fire:4 --key 200:right:20 \
	    --key 225:up:120 --key 350:use:3 --key 360:up:90 --key 460:left:40 --key 505:fire:20 --key 530:up:150 \
	    -- -warp 1 1 -skill 3

test: title e1m1
	@python3 -c "import PIL" 2>/dev/null && for f in $(OUT)/*.ppm; do \
	    python3 -c "import sys; from PIL import Image; Image.open(sys.argv[1]).save(sys.argv[1][:-4] + '.png')" $$f; \
	    done || true

zone-min: doom_host check-wad
	@lo=100; hi=2000; while [ $$((hi - lo)) -gt 4 ]; do mid=$$(((lo + hi) / 2)); \
	    if ./doom_host --wad $(WAD) --zone $$mid --frames 700 --out . --key 40:up:70 --key 130:up:60 \
	        --key 225:up:120 --key 350:use:3 --key 360:up:90 --key 530:up:150 -- -warp 1 1 >/dev/null 2>&1 && \
	       ./doom_host --wad $(WAD) --zone $$mid --frames 1400 --out . >/dev/null 2>&1; \
	    then hi=$$mid; else lo=$$mid; fi; done; echo "smallest zone that ran both tests: $$hi KB (64-bit host build)"

clean:
	rm -rf build doom_host

.PHONY: all title e1m1 test zone-min clean check-wad
