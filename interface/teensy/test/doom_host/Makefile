# Host test of the Teensy Doom port (see host_main.c). Needs a WAD outside the repository:
#   make WAD=/path/to/doom1.wad test        title screen + attract demo, and E1M1 with scripted movement
#   make WAD=/path/to/doom1.wad zone-min    smallest zone (KB) that gets through the E1M1 run
# Screenshots (PPM, and PNG if Python's PIL is there) and per-frame CSVs go to OUT.
DOOM   := ../../src/doom
CORE   := $(DOOM)/core
J3     := ../../lib/j3link
OUT    ?= out
WAD    ?= $(DOOM_WAD)
# The Teensy's zone is 416 KB of RAM2 + the RAM1 left over (the @MEM line at boot; teensy_size's "free for local
# variables" less the 24 KB stack). This 64-bit build's own zone is made large, and a model of the Teensy's zone
# (zone_model.c) replays every allocation with the Teensy's sizes: a run that fits the model fits the Teensy.
# TZONE2: env doom 115 KB, env doomgpu 106 KB (builds of 2026-12-08).
ZONE   ?= 4096
ZONE2  ?= 0
TZONE  ?= 416
MODE   ?= 0
# GPU=1: the GeForce renderer (src/doom/gpu_render.c, -DDOOM_GPU) against a fake NV11 (nv11_fake.c); built in
# build-gpu/ as doom_host_gpu. make GPU=1 WAD=... test
GPU    ?= 0

CC     ?= gcc
CFLAGS ?= -O2 -g
CFLAGS += -std=gnu99 -fno-strict-aliasing -Wno-unused-result -Wno-format-truncation -Wno-pointer-sign \
          -DCMAP256 -DDOOM_NO_WIPE -DNORMALUNIX -DLINUX -D_DEFAULT_SOURCE -DDG_ZONE_MODEL \
          -I$(CORE) -I$(DOOM) -I$(J3) -I.

CORE_SRC := $(wildcard $(CORE)/*.c)
SRC      := $(CORE_SRC) $(DOOM)/dg_video.c $(DOOM)/wad_image.c host_main.c j3link_fake.c zone_model.c
ifeq ($(GPU),1)
CFLAGS   += -DDOOM_GPU
SRC      += $(DOOM)/gpu_render.c nv11_fake.c
B        := build-gpu
BIN      := doom_host_gpu
TZONE2   ?= 106
else
B        := build
BIN      := doom_host
TZONE2   ?= 115
endif
ZONES    := --zone $(ZONE) --zone2 $(ZONE2) --tzone $(TZONE) --tzone2 $(TZONE2)
OBJ      := $(patsubst %.c,$(B)/%.o,$(notdir $(SRC)))

vpath %.c $(CORE) $(DOOM) .

all: $(BIN)

$(BIN): $(OBJ)
	$(CC) $(CFLAGS) -o $@ $(OBJ) -lm

$(B)/%.o: %.c | $(B)
	$(CC) $(CFLAGS) -w -c $< -o $@

$(B):
	mkdir -p $(B)

$(OUT):
	mkdir -p $(OUT)

check-wad:
	@test -n "$(WAD)" -a -f "$(WAD)" || { echo "set WAD=/path/to/doom1.wad (not in the repository)"; exit 1; }

# title screen, then the attract loop (demos on E1M5 / E1M3 / E1M7 for the shareware WAD)
title: $(BIN) check-wad | $(OUT)
	./$(BIN) --wad $(WAD) $(ZONES) --mode $(MODE) --frames 1400 --out $(OUT) \
	    --shot 20,200,400,700,1000,1300 --csv $(OUT)/title.csv

# E1M1 (skill 3), walking forward, turning, firing, opening the first door
e1m1: $(BIN) check-wad | $(OUT)
	./$(BIN) --wad $(WAD) $(ZONES) --mode $(MODE) --frames 700 --out $(OUT) \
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
	rm -rf build build-gpu doom_host doom_host_gpu

.PHONY: all title e1m1 test zone-min clean check-wad
