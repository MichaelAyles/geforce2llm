# Native build of the Teensy POST code (src/post) with a j3link stub that replays vbios/post.trace: see replay.c.
#   make          build and run the replay (needs the local ROM and trace in interface/vbios, which stay uncommitted)
#   make build    build only
#   make clean
POST   := ../../src/post
VBIOS  := ../../../vbios
ROM    ?= $(VBIOS)/ms8816.rom
TRACE  ?= $(VBIOS)/post.trace
STATE  ?= $(VBIOS)/state_after_post.bin
CC     ?= cc
CFLAGS ?= -O2 -g -Wall -Wextra -Wno-unused-parameter
CFLAGS += -I$(POST) -I$(POST)/x86emu -I../../lib/j3link

SRCS := replay.c $(POST)/machine.c $(addprefix $(POST)/x86emu/,decode.c fpu.c ops.c ops2.c prim_ops.c sys.c)
BIN  := build/post_replay

run: $(BIN)
	./$(BIN) $(ROM) $(TRACE) $(STATE)

build: $(BIN)

$(BIN): $(SRCS) $(POST)/machine.h $(wildcard $(POST)/x86emu/*.h $(POST)/x86emu/x86emu/*.h)
	@mkdir -p build
	$(CC) $(CFLAGS) -o $@ $(SRCS)

clean:
	rm -rf build

.PHONY: run build clean
