"""Shared constants, error types and the hazard policy of the NV11 simulator."""
import os
import struct
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
GPU_DIR = os.path.dirname(HERE)
if GPU_DIR not in sys.path:
    sys.path.insert(0, GPU_DIR)

import nv11  # noqa: E402  (register map and method numbers: one source of truth with the driver)

BAR0 = nv11.BAR0
BAR1 = nv11.BAR1
VRAM_SIZE = 32 << 20
PRAMIN_SIZE = 0x100000

# DMA pusher / CACHE1
CACHE1_SLOTS = 128               # MEASURED (jump trick): CACHE1 holds 128 entries
CACHE1_MAX_FILL = 127            # FITTED: ring of 128 slots, full at 127 (gives the measured 96-NOP threshold)

# PGRAPH_INTR bits (nouveau gr/regs.h)
INTR_NOTIFY, INTR_MISSING_HW, INTR_CONTEXT_SWITCH, INTR_ERROR = 1 << 0, 1 << 4, 1 << 12, 1 << 20
# NSOURCE bits
NS_DATA_ERROR, NS_PROTECTION_ERROR, NS_RANGE_EXCEPTION, NS_LIMIT_COLOR = 1 << 1, 1 << 2, 1 << 3, 1 << 4
NS_ILLEGAL_MTHD, NS_DMA_R_PROTECTION, NS_DMA_W_PROTECTION, NS_FORMAT_EXCEPTION = 1 << 6, 1 << 7, 1 << 8, 1 << 9
# NSTATUS bits (NV10)
NST_STATE_IN_USE, NST_INVALID_STATE, NST_BAD_ARGUMENT, NST_PROTECTION_FAULT = 1 << 23, 1 << 24, 1 << 25, 1 << 26
# PFIFO_INTR
PFIFO_CACHE_ERROR, PFIFO_DMA_PUSHER = 1 << 0, 1 << 12
# DMA_STATE error codes (bits 31:29)
DMA_ERR_CALL_SUBR_ACTIVE, DMA_ERR_INVALID_MTHD, DMA_ERR_RET_SUBR_INACTIVE, DMA_ERR_INVALID_CMD = 1, 2, 3, 4
DMA_ERR_MEM_FAULT = 6

CLASSES_ON_NV11 = {0x96, 0x62, 0x4A, 0x5F, 0x9F, 0x39, 0x43, 0x44, 0x89, 0x8A, 0x52, 0x19, 0x30, 0x12, 0x72, 0x57,
                   0x64, 0x65, 0x66, 0x42, 0x5C, 0x5D, 0x5E, 0x60, 0x61, 0x63, 0x7B, 0x93, 0x94, 0x95, 0x9E, 0x76,
                   0x77}       # nouveau gr/nv15.c nv15_gr.sclass (+ the NV04 legacy classes); 0x56 and 0x99 are NOT here
CLASSES_MODELLED = {0x96, 0x62, 0x4A, 0x5F, 0x9F}


def f2u(x):
    return struct.unpack("<I", struct.pack("<f", float(x)))[0]


def u2f(v):
    return struct.unpack("<f", struct.pack("<I", v & 0xFFFFFFFF))[0]


class SimError(Exception):
    """Base of everything the simulator raises on its own behalf (never a card error: those are latched in the
    card's registers exactly as the hardware would, for the host code to find)."""


class SimUnsupported(SimError):
    """The stream uses something the simulator does not model. The card would do *something*; we refuse to
    guess. The message names the state."""


class SimHazard(SimError):
    """A stream that the card is known to run wrongly (stale texture cache, a render read back before it landed,
    a computed JUMP parsed before its pixel was written). Raised under the 'raise' policy."""

    def __init__(self, kind, msg, state=None):
        super().__init__(f"{kind}: {msg}")
        self.kind, self.state = kind, state or {}


class HazardPolicy:
    """What to do when the stream hits a known failure mode of the card:
      raise    raise SimHazard at once (default: the stream is wrong; fix it)
      record   append to .events, carry on with the correct (fresh) data
      emulate  append to .events, carry on with what the card is believed to return (stale words / data);
               only the pusher's early JUMP fetch is emulated faithfully; texture hazards fall back to 'record'
    """

    def __init__(self, mode=None):
        self.mode = mode or os.environ.get("NV11SIM_HAZARDS", "raise")
        assert self.mode in ("raise", "record", "emulate"), self.mode
        self.events = []

    def hit(self, kind, msg, state=None):
        self.events.append((kind, msg, state or {}))
        if self.mode == "raise":
            raise SimHazard(kind, msg, state)
        return self.mode == "emulate"
