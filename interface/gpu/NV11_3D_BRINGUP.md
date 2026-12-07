# NV11 (GeForce2 MX) 3D engine bring-up by raw MMIO

Goal: render with the celsius 3D engine into an offscreen VRAM surface, with no OS driver, from the
host link (`TeensyAgp.rd32/wr32/burst32`). `nv11.py` in this directory does every step below. Running
`python3 nv11.py` (dry run, the default) prints every register access and decodes every pushbuffer
command. `selftest_dryrun.txt` is that output.

Card: PCI 10DE:0110, `PMC_BOOT_0 = 0x011000A1`. BAR0 (registers, 16 MB) is at 0xE0000000 and BAR1
(VRAM, linear) is at 0xD0000000. The VBIOS has POSTed the card. Link costs: a read is about 4 us, a
write 0.5 to 1 us, and a burst write about 2M dwords/s. This makes polling cheap enough, but per-pixel
readback of a 256x256 surface takes about 0.25 s.

All register offsets below are BAR0 offsets, so add 0xE0000000. VRAM offsets are BAR1 offsets.

## Sources (cloned during the research; paths are relative to each repository)

| short name | what |
|---|---|
| nouveau | Linux `drivers/gpu/drm/nouveau/nvkm/...` (engine/gr/nv10.c, nv15.c, nv04.c, regs.h; engine/fifo/nv04.c, nv10.c, regsnv04.h; subdev/instmem/nv04.c; core/ramht.c; engine/dma/usernv04.c; subdev/fb/nv10.c, ramnv10.c; subdev/mc/nv04.c; engine/device/base.c), plus `nouveau_dma.[ch]`, `nv10_fence.c`, `include/nvhw/class/cl006e.h` |
| xf86-nv | xf86-video-nv `src/nv_hw.c` (`NVLoadStateExt`), `nv_xaa.c` (`NVResetGraphics`, `NVSync`, `NVDmaWait`), `nv_dma.h`, `nv_local.h`, `riva_hw.h` |
| xf86-nouveau | xf86-video-nouveau `src/nv10_exa.c` (`NVAccelInitNV10TCL`, `NV10EXAPrepareComposite`, `NV10EXAComposite`) |
| Mesa | mesa-21.3.9 `src/mesa/drivers/dri/nouveau/` (nv10_context.c `nv10_hwctx_init`, nv10_state_fb.c, nv10_state_frag.c, nv10_state_tex.c, nv10_state_tnl.c, nv04_surface.c, nv10_3d.xml.h, nv01_2d.xml.h) and `src/gallium/drivers/nouveau/nv30/nv30_transfer.c` (swizzle) |
| envytools | `docs/hw/fifo/dma-pusher.rst`, `puller.rst`; `rnndb/fifo/nv4_pfifo.xml`, `graph/nv4_pgraph.xml`, `graph/nv10_3d.xml` |

Where the sources disagree, both values are given and the one used is marked.

---

## a. Detection, VRAM size, post-POST state

| step | access | expected | source |
|---|---|---|---|
| chip | rd `0x000000` PMC_BOOT_0 | `0x011000A1` (bits 31:20 = 0x011) | nouveau engine/device/base.c (chipset = (boot0 >> 20) & 0x1ff, 0x11 gives `nv11_chipset`) |
| engines on? | rd `0x000200` PMC_ENABLE | after POST, at least bit 0 is set. PFIFO is bit 8 and PGRAPH bit 12 | nouveau subdev/mc/nv04.c `nv04_mc_reset[]` |
| VRAM size | rd `0x10020C` PFB_CSTATUS, `& 0xFF000000` | for example 0x02000000 = 32 MB. If 0, the card is not POSTed | nouveau subdev/fb/ramnv10.c `nv10_ram_new` |
| VRAM type | rd `0x100200` PFB_CFG0 bit 0 | 1 = DDR, 0 = SDR | same |
| idle? | rd `0x400700` PGRAPH_STATUS | 0 | nouveau gr/nv04.c `nv04_gr_idle` |

`nv11_chipset` in nouveau uses `.gr = nv15_gr_new` and `.fifo = nv10_fifo_new` (engine/device/base.c).
This decides the class numbers and the RAMFC layout below.

Fixed VRAM layout used by nv11.py. It needs at least 16 MB. The low 8 MB stay with VGA/VBE scanout and
the top 1 MB stays free because RAMIN lives there (see c):

| VRAM offset | size | use |
|---|---|---|
| 0x00800000 | 256 KB | pushbuffer ring (the first 128 B are NOPs) |
| 0x00840000 | 256 B | notifier (bound, never requested) |
| 0x00900000 | 256 KB | render target: 256x256 A8R8G8B8, pitch 1024 |
| 0x00A00000 / 0x00A40000 | 256 KB each | texture 0 / texture 1 |
| 0x00A80000 | 1 KB | palette (INDEX8, unverified) |

## b. PMC: enable and reset the engines

```
wr 0x000140 PMC_INTR_EN_0 = 0x00000000        ; never drive INTA#; we poll every latch
v = rd 0x000200
wr 0x000200 PMC_ENABLE    = v & ~0x00001100   ; PFIFO (bit 8) and PGRAPH (bit 12) into reset
wr 0x000200 PMC_ENABLE    = 0xFFFFFFFF        ; everything on
rd 0x000200                                   ; posting read
```
Sources: nouveau subdev/mc/base.c `nvkm_mc_reset` (disable, then enable the unit's bits);
nv04.c `nv04_mc_init` writes `0xFFFFFFFF`. xf86-nv `NVLoadStateExt` writes `0x140 = 0`, then
`0x200 = 0xFFFF00FF`, then `0xFFFFFFFF`, which resets every engine, PFIFO and PGRAPH included. The
nv11.py sequence touches only PFIFO and PGRAPH, so CRTC/scanout (PCRTC bit 24) and the VBE mode are
not disturbed.

Tiling off. Linear VRAM avoids the NV10 tile and compression logic. There are 8 regions
(nouveau fb/nv10.c `nv10_fb_tile_prog`), each mirrored in PGRAPH (gr/nv10.c `nv10_gr_tile`):
```
for i in 0..7:
  wr 0x100244+16i PFB_TLIMIT = vram-1 ; wr 0x100248+16i PFB_TSIZE = 0 ; wr 0x100240+16i PFB_TILE = 0
  wr 0x400B04+16i PGRAPH_TLIMIT = vram-1 ; wr 0x400B08+16i PGRAPH_TSIZE = 0 ; wr 0x400B00+16i PGRAPH_TILE = 0
```
xf86-nv writes `PFB 0x240+16i = 0` and `0x244 = FbMapSize-1`, then copies PFB 0x240..0x2BC into
PGRAPH 0xB00. PFB_TILE bit 31 is the valid bit.

## c. RAMIN, RAMHT, RAMFC, RAMRO

Instance memory (RAMIN) is reached through the PRAMIN window at **BAR0 0x700000 + offset** (nouveau
instmem/nv04.c `nv04_instobj_wr32`: `0x700000 + iobj->node->offset + offset`). It is backed by the
top of VRAM. nouveau reserves 512 KB and treats 0x0..0x10000 as "probable vbios image", so start at
0x10000.

| item | RAMIN offset | size | nouveau | xf86-nv |
|---|---|---|---|---|
| RAMHT | 0x10000 | 4 KB (512 x 8 B, 9 hash bits) | 0x10000, 32 KB | 0x10000, 4 KB |
| RAMFC | 0x11000 | 0x400 (32 ch x 32 B) | 0x18000 (0x800) | 0x11000 |
| RAMRO | **0x11400** | 512 B | 0x18800 | 0x11200 |
| objects | 0x12000.. | 16 B each | heap | 0x12000.. |

xf86-nv places RAMRO at 0x11200, which falls inside a 32-channel NV10 RAMFC (0x11000..0x113FF). It
works there only because xf86 uses channel 0. nv11.py moves RAMRO to 0x11400.

PFIFO pointer registers (nouveau fifo/nv04.c `nv04_fifo_init`; xf86 writes `0x2210 = 0x03000100`,
`0x2214 = 0x110`, `0x2218 = 0x112`):
```
wr 0x002210 PFIFO_RAMHT = 0x03000100   ; bits 25:24 search=3 (128 B), 17:16 size=(bits-9)=0, 8:4 base>>12 (0x10000>>8)
wr 0x002214 PFIFO_RAMFC = 0x00000110   ; 0x11000 >> 8   (NV10 field: bits 8:2 <<10, so it must be 1 KB aligned)
wr 0x002218 PFIFO_RAMRO = 0x00000114   ; 0x11400 >> 8, bit 16 = 0 means 512 B
```
Clear RAMHT, RAMFC and RAMRO to zero before use (1408 PRAMIN writes, about 1 ms).

**RAMHT entry** (8 bytes, nouveau core/ramht.c, fifo/nv04.c `nv04_eobj_ramht_add`):
```
word0 = handle
word1 = 0x80000000 | chid<<24 | engine<<16 | (instance >> 4)      ; engine 0 = SW/DMA objects, 1 = PGRAPH
slot  = xor-fold(handle in 9-bit chunks) ^ (chid << 5)              ; nvkm_ramht_hash; linear probe on collision
```
Handles 0x80000010..0x80000016 fold to slots 0..6 for channel 0. In the dry run the entries land at
RAMIN 0x10000..0x10037.

**RAMFC entry for channel 0** (NV10, 32 B, nouveau fifo/nv10.c `nv10_chan_ramfc_write`):
`+00 DMA_PUT, +04 DMA_GET, +08 REF_CNT, +0C DMA_INSTANCE (| DCOUNT<<16), +10 DMA_STATE, +14 DMA_FETCH,
+18 ENGINE, +1C PULL1`. nv11.py fills it in and also loads the same values directly into CACHE1, as
xf86-nv does. A context switch never happens because only one channel exists, but a correct RAMFC
means a stray switch-out and switch-in is harmless.

## d. Objects and classes

### DMA objects (context DMA), 16 B
nouveau engine/dma/usernv04.c `nv04_dmaobj_bind`:
```
word0 = class | 0x00003000 (PT_PRESENT | PT_LINEAR, target VRAM=0) | (base & 0xFFF) << 20
        (+0x4000 read-only, +0x8000 write-only)
word1 = limit (length - 1)
word2 = (base & 0xFFFFF000) | 2      ; bit 1 = RW
word3 = word2
```
| handle | class | base | limit | used for |
|---|---|---|---|---|
| 0x80000014 `H_VRAM` | 0x3D (DMA_IN_MEMORY) | 0 | vram-1 | render target, textures, 2D surfaces |
| 0x80000015 `H_NOTIFY` | 0x3D | 0x840000 | 0xFF | DMA_NOTIFY binds |
| 0x80000016 `H_PUSH` | 0x02 (DMA_FROM_MEMORY) | 0x800000 | 0x3FFFF | pushbuffer (CACHE1_DMA_INSTANCE) |

xf86-nv uses `0x00003002` (class 2) for its pushbuffer object and class 0 or 0x3D for the FB
object (`0x00003000`, `0x00003003`). nouveau uses 0x3D for everything. Both work on NV10 (PFIFO checks
only PT_PRESENT and the limit).

### Graphics objects, 16 B
nouveau gr/nv04.c `nv04_gr_object_bind` writes `word0 = class, word1..3 = 0`. nv11.py does the
same. Everything else (DMA bindings, the surface, the operation) is set by methods. This works
because PGRAPH_DEBUG_3 bit 29 (CTX_METHODS) and bit 31 (IGNORE_PATCHVALID) are set.

xf86-nv instead pre-fills the flags for its 2D objects, for example `0x01008062` for surf2d:
PATCH_VALID (bit 24), OPERATION=SRCCOPY (bit 15). word2 = `0x12001200` binds DMA_A/B to instance
0x1200. Bits (envytools rnndb graph/nv4_pgraph.xml NV4_GROBJ_0): 0..7 class, 12 CHROMA, 13 CLIP,
14 SWIZZLE, 15..17 OPERATION, 18 SYNC (NV11+), 19 ENDIAN, 24 PATCH_VALID. If a method-bound object
reports PATCH_EXCEPTION or STATE_INVALID on hardware, fall back to the xf86 words (see Unknowns).

### Classes on NV11 (nouveau gr/nv15.c `nv15_gr.sclass`, which NV11 uses)
| class | name | used |
|---|---|---|
| **0x0096** | NV15_3D "celsius" (NV11/NV15) | 3D: yes, subc 0 |
| 0x0062 | NV10_SURFACE_2D | 2D: subc 1 |
| 0x004A | NV04_GDI_RECTANGLE_TEXT | 2D fill: subc 2 |
| 0x005F / 0x009F | NV04_IMAGE_BLIT / NV15 IMAGE_BLIT | blit: subc 3 (5F) |
| 0x0039 | M2MF | - |
| 0x0043 / 0x0044 | ROP / PATTERN | - |
| 0x0089 / 0x008A | SIFM / IFC (NV10) | - |
| 0x0052 | SWIZZLED_SURFACE | - |
| 0x0056 | NV10_3D: **NV10 (0x10) only** | not on NV11 |
| 0x0099 | NV17_3D: NV17+ | not on NV11 |

Mesa nv10_context.c agrees: chipset 0x10 uses 0x56, chipsets below 0x17 use `NV15_3D_CLASS` 0x96,
and later ones use 0x99. Binding 0x56 or 0x99 on NV11 raises PGRAPH INTR MISSING_HW.

## e. Channel: DMA pushbuffer (chosen) rather than PIO

**Choice: DMA mode, channel 0, pushbuffer in VRAM.** Reasons:
- Every reference driver for NV10 does this: xf86-nv `NVLoadStateExt` and nouveau `nv10_fifo`.
  envytools `fifo/intro.rst` calls PIO mode "slow and fragile", and the envytools PIO and NV4 PFIFO
  pages are empty stubs, so PIO has no documentation to check against.
- Over this link, a pushbuffer is a single `burst32` (2M dwords/s) plus one PUT write. PIO needs
  one 0.5 to 1 us posted write per method, plus free-count reads (4 us each) to avoid CACHE1
  overflow (`riva_hw.h` FifoFree at subchannel +0x10).
- Errors are better localised: `DMA_GET` shows how far the pusher got.

PIO fallback, if DMA fails: put the channel in PIO mode (`PFIFO_MODE` bit 0 = 0, `CACHE1_PUSH1 = 0`),
then write methods to `0x800000 + subc*0x2000 + mthd` and check the free count at
`0x800000 + subc*0x2000 + 0x10` (`>> 2`) before each batch. Object binding still goes through RAMHT.

### PFIFO init (nouveau `nv04_fifo_init` plus xf86-nv `NVLoadStateExt`, which writes `PFIFO[i] = 0x2000 + 4i`)
```
wr 0x002500 CACHES          = 0           ; stop everything
wr 0x003200 CACHE1_PUSH0    = 0
wr 0x003250 CACHE1_PULL0    = 0
wr 0x002040 DELAY_0         = 0x000000FF  ; nouveau
wr 0x002044 DMA_TIMESLICE   = 0x0101FFFF  ; nouveau
wr 0x002210/2214/2218       RAMHT/RAMFC/RAMRO as in c
wr 0x00250C                 = 0x0000FFFF  ; xf86
wr 0x003258 CACHE1_HASH     = 0x0000FFFF  ; xf86
wr 0x003000 CACHE0_PUSH0 = 0 ; 0x003050 CACHE0_PULL0 = 0 ; 0x003054 CACHE0_PULL1 = 1
wr 0x003204 CACHE1_PUSH1    = 0x1F        ; no channel yet
wr 0x002100 PFIFO_INTR      = 0xFFFFFFFF  ; ack everything
wr 0x002140 PFIFO_INTR_EN   = 0xFFFFFFFF  ; nouveau. xf86 writes 0. Harmless with PMC_INTR_EN = 0
```
### Channel 0 (after PGRAPH, see f)
```
burst VRAM 0x800000: 32 x 0x00000000      ; NOP "skips" (nouveau_dma.h NOUVEAU_DMA_SKIPS)
RAMFC[0] = {0x80, 0x80, 0, push_inst, 0, 0x000F0078, 0, 1}
wr 0x002500 CACHES = 0 ; 0x003200 PUSH0 = 0 ; 0x003250 PULL0 = 0
wr 0x003204 CACHE1_PUSH1        = 0x00000100   ; bit 8 = DMA mode, chid 0
wr 0x003240 CACHE1_DMA_PUT      = 0x80
wr 0x003244 CACHE1_DMA_GET      = 0x80
wr 0x003248 CACHE1_REF_CNT      = 0
wr 0x00322C CACHE1_DMA_INSTANCE = push_inst    ; RAMIN offset of H_PUSH >> 4 (0x1202 in the dry run)
wr 0x003228 CACHE1_DMA_STATE    = 0
wr 0x003230 CACHE1_DMA_CTL      = 0
wr 0x003224 CACHE1_DMA_FETCH    = 0x000F0078   ; xf86: TRIG 128 B, SIZE 32 B, MAX_REQS 15
                                               ; nouveau: 0x00086078 (SIZE 128, MAX_REQS 8)
wr 0x003210 CACHE1_PUT = 0 ; 0x003270 CACHE1_GET = 0 ; 0x003280 ENGINE = 0 ; 0x003258 HASH = 0
wr 0x003254 CACHE1_PULL1    = 1
wr 0x003220 CACHE1_DMA_PUSH = 1
wr 0x003200 CACHE1_PUSH0    = 1
wr 0x003250 CACHE1_PULL0    = 1
wr 0x002504 PFIFO_MODE     |= 1                ; channel 0 is DMA (nv04_chan_start)
wr 0x002500 CACHES          = 1
```
### Submitting
- Command header (envytools dma-pusher.rst): `count<<18 | subc<<13 | mthd` (increasing);
  `0x40000000 | ...` for non-increasing (NV10+). Old jump `0x20000000 | byte_offset`. The header
  `0x00000000` is a NOP.
- Write the words into VRAM with `burst32`, then **read one BAR1 word** (xf86-nv `WRITE_PUT` reads
  `FbStart[0]` so the posted VRAM writes land before the doorbell), then
  `wr 0x800040 USER0.DMA_PUT = byte offset`.
- Wrap: wait for idle, write `JUMP 0` at the current position, then set PUT = 0x80. The GPU jumps to 0
  and runs the 32 NOPs. The NOPs exist so the JUMP never targets PUT itself (nouveau_dma.c comment
  "can't jump to your PUT offset").

### Waiting for idle (nv11.py `fence` + `wait_idle`)
1. Append method **0x50 (SET_REFERENCE)** with a counter. This is a puller method on NV10+: it waits
   for the engine to go idle, then stores the value (envytools puller.rst; nouveau nv10_fence.c,
   cl006e.h `NV06E_REFERENCE 0x48`).
2. Poll `0x800044 USER0.DMA_GET` until it equals PUT.
3. Poll `0x800048 USER0.REF` until it equals the counter.
4. Poll `0x400700 PGRAPH_STATUS` until it reads 0 (nouveau `nv04_gr_idle`; xf86 `NVSync` polls
   `PGRAPH 0x700`).
5. Run `check_errors()`.

Each poll is one 4 us read, so a full fence costs about 20 us plus the GPU time.

### Polling for errors (there is no IRQ: all interrupt enables are off at PMC)
`PMC_INTR_0 0x000100` gives the summary (bit 8 PFIFO, bit 12 PGRAPH). Then:

**PFIFO_INTR 0x002100** (regsnv04.h): bit 0 CACHE_ERROR, 4 RUNOUT, 8 RUNOUT_OVERFLOW, 12 DMA_PUSHER,
16 DMA_PT, 20 SEMAPHORE, 24 ACQUIRE_TIMEOUT.
- CACHE_ERROR: `i = (rd 0x3270 CACHE1_GET & 0x7FF) >> 2`, then `METHOD = rd 0x3800+8i` and
  `DATA = rd 0x3804+8i`. `CACHE1_PULL0 0x3250` bit 4 = HASH_FAILED (handle not in RAMHT), bit 8 =
  DEVICE_SOFTWARE (handle bound to engine 0, for example a DMA object passed as OBJECT).
  Recovery (nouveau `nv04_fifo_intr_cache_error`): DMA_PUSH = 0, INTR = 1, PUSH0 bit 0 off,
  CACHE1_GET += 4, PUSH0 bit 0 on, HASH = 0, DMA_PUSH bit 0 on, PULL0 = 1.
- DMA_PUSHER: `CACHE1_DMA_STATE 0x3228` bits 31:29 give the error: 1 CALL_SUBR_ACTIVE,
  2 INVALID_MTHD, 3 RET_SUBR_INACTIVE, 4 INVALID_CMD, 6 MEM_FAULT. Recovery (nouveau
  `nv04_fifo_intr_dma_pusher`): `DMA_GET = DMA_PUT`, `DMA_STATE = 0`, `DMA_PUSH = 1`, INTR = 0x1000.
- RUNOUT: methods spilled to RAMRO. `RUNOUT_STATUS 0x2400`.

**PGRAPH_INTR 0x400100** (gr/regs.h, nv10.c `nv10_gr_intr`): bit 0 NOTIFY, 4 MISSING_HW,
8/9 TLB_PRESENT_A/B, 12 CONTEXT_SWITCH, 16 BUFFER_NOTIFY, 20 ERROR.
- `NSOURCE 0x400108`: 0 NOTIFICATION, 1 DATA_ERROR, 2 PROTECTION_ERROR, 3 RANGE_EXCEPTION,
  4 LIMIT_COLOR, 5 LIMIT_ZETA, 6 ILLEGAL_MTHD, 7 DMA_R_PROTECTION, 8 DMA_W_PROTECTION,
  9 FORMAT_EXCEPTION, 10 PATCH_EXCEPTION, 11 STATE_INVALID, 12 DOUBLE_NOTIFY, 13 NOTIFY_IN_USE,
  14 METHOD_CNT, 15 BFR_NOTIFICATION, 16 DMA_VTX_PROTECTION, 17/18 DMA_WIDTH_A/B.
- `NSTATUS 0x400104` (NV10 bits): 23 STATE_IN_USE, 24 INVALID_STATE, 25 BAD_ARGUMENT,
  26 PROTECTION_FAULT.
- `TRAPPED_ADDR 0x400704` (NV10): chid = bits 24:20, subc = bits 18:16, mthd = bits 12:2.
  `TRAPPED_DATA 0x400708`. The class is `rd 0x400160 + 4*subc & 0xFFF` (CTX_CACHE).
- Ack: `wr INTR = value`, then `wr 0x400720 PGRAPH_FIFO = 1`. PGRAPH stops taking methods after
  an error until this is written.

## f. PGRAPH init and one fixed context

nouveau gr/nv10.c `nv10_gr_init`, with the NV11 branch:
```
wr 0x400100 INTR      = 0xFFFFFFFF
wr 0x400140 INTR_EN   = 0xFFFFFFFF        ; latch everything (PMC keeps INTA# off)
wr 0x400080 DEBUG_0   = 0xFFFFFFFF ; = 0x00000000   ; pulse resets the PGRAPH units
wr 0x400084 DEBUG_1   = 0x00118700
wr 0x400088 DEBUG_2   = 0x25F92AD9        ; xf86-nv: 0x24E00810 (nouveau has it commented out)
wr 0x40008C DEBUG_3   = 0xF5DE0830        ; nouveau 0x55DE0830 | 1<<29 (CTX_METHODS) | 1<<31 (IGNORE_PATCHVALID)
                                          ; xf86-nv: 0x55DE0030
wr 0x400090 DEBUG_4   = 0
wr 0x40014C..0x40015C CTX_SWITCH(0..4) = 0
wr 0x400714 STATE     = 0xFFFFFFFF
CTX_USER 0x400148: bits 28:24 = 0x1F      ; "no channel"
wr 0x400144 CTX_CONTROL = 0x10000100
wr 0x400764 FFINTFC_ST2 = 0x08000000
```
**Fixed context.** nouveau normally loads a channel's PGRAPH state on the CONTEXT_SWITCH interrupt
(`nv10_gr_context_switch` -> `nv10_gr_load_context`). Without interrupts, nv11.py does that work
up front, so the first method from channel 0 finds the channel already current:
1. Write every register in `nv10_gr_ctx_regs[]`, in its order (about 330 registers, listed in
   `Nv11.ctx_regs()`), as 0 except the `nv10_gr_chan_new` defaults: `0x400E88 = 0x08000000`,
   `0x400E9C = 0x4B7FFFFF`, `0x400514 XY_LOGIC_MISC0 = 0x0001FFFF`, `0x400E10 = 0x400E14 = 0x1000`,
   `0x400E30 = 0x400E34 = 0x00080008`, `CTX_USER = chid<<24`.
2. Load the transform-pipe defaults (`nv10_gr_load_pipe` with `nv10_gr_create_pipe` values):
   wait for idle; save XFMODE0/1 (`0x400F40/44`); `XFMODE0 = 0x10000000`, `XFMODE1 = 0`; then
   `PIPE_ADDRESS 0x400F50 = a`, followed by `PIPE_DATA 0x400F54` writes:
   `0x64C0: 4 x 1.0f, 4 x 0`, `0x6AB0: 3 x 1.0f`, `0x6A80: 3 x 0`, `0x0040: 8`, `0x0200: 48 x 0`.
   Wait for idle and restore XFMODE. Then write the blocks 0x6400 (236 words), 0x6800 (188),
   0x6C00 (12), 0x7000 (76), 0x7400, 0x7800 (48 each), 0x4400 (32), 0x0000 (16) and 0x0040 (4), and
   wait for idle. The values are in `Nv11.pipe_defaults()`, copied from `nv10_gr_create_pipe`.
3. `CTX_CONTROL = 0x10010100` (bit 16 = context valid, the value xf86-nv writes),
   `CTX_USER` chid = 0, `FFINTFC_ST2 &= ~0x30000000`, `INTR = 0xFFFFFFFF`,
   `PGRAPH_FIFO 0x400720 = 1` (xf86-nv; nouveau does this after every interrupt).

xf86-nv does only step 3 and leaves the rest of the context as POST left it. That has been enough
for its 2D work for years. Steps 1 and 2 are there because the 3D transform pipe has no other
known-good initial state.

## g. Celsius method sequences

The 3D object is bound on subchannel 0 (`OBJECT = 0x80000010`). The method numbers come from Mesa
nv10_3d.xml.h. The sequence follows Mesa `nv10_hwctx_init` and xf86-nouveau `NVAccelInitNV10TCL`,
which are proven on NV11 by the composite acceleration. The exact words are in
`selftest_dryrun.txt`, stage 4.

### One-time state (`init_3d`)
```
0x180 DMA_NOTIFY = H_NOTIFY ; 0x184/0x188 DMA_TEXTURE0/1 = H_VRAM ; 0x194/0x198 DMA_COLOR/ZETA = H_VRAM
0x100 NOP
0x200 RT_HORIZ = 0, RT_VERT = 0            (xf86-nouveau: 2048<<16; set properly per RT below)
0x2B4 VIEWPORT_CLIP_MODE = 0
0x2C0/0x2E0 VIEWPORT_CLIP_HORIZ/VERT(0) = 0x07FF0800 ; (1..7) = 0
0x290 = 0x00100001 ; 0x3F4 = 0 ; NOP      (unknowns kept exactly as both drivers send them)
0x120 FLIP_SET_READ, SET_WRITE, MAX = 0, 1, 2 ; NOP ; NOP   (class 0x96 only)
0x2A4 FOG_ENABLE 0 ; 0x300 ALPHA_FUNC_ENABLE 0 ; 0x33C ALPHA_FUNC 0x207 (ALWAYS), REF 0
0x228 TEX_ENABLE(0,1) = 0, 0
0x260.. RC_IN_ALPHA(0,1), RC_IN_RGB(0,1), RC_COLOR(0,1) = 0 x 6
0x278.. RC_OUT_ALPHA(0)=0xC00, (1)=0, RC_OUT_RGB(0)=0xC00, (1)=0x18000000, FINAL0=0x300C0000, FINAL1=0x1C80
0x304 BLEND_FUNC_ENABLE 0 ; 0x310 DITHER 0, LIGHTING 0 ; 0x320 LINE_SMOOTH 0
0x328 VERTEX_WEIGHT 0, STENCIL_ENABLE 0
0x344 BLEND SRC 1 (ONE), DST 0 (ZERO), BLEND_COLOR 0, EQUATION 0x8006 (ADD)
0x360 STENCIL_MASK..SHADE_MODEL = 0xFF, 0x207, 0, 0xFF, 0x1E00, 0x1E00, 0x1E00, 0x1D01
0x3A4 NORMALIZE 0 ; 0x2A4 FOG_ENABLE, FOG_COLOR 0,0 ; 0x294 LIGHT_MODEL 0 ; 0x3B8 SEP_SPECULAR 0
0x3BC ENABLED_LIGHTS 0 ; 0x330 POLYGON_OFFSET_* 0,0,0
0x354 DEPTH_FUNC 0x201 ; 0x35C DEPTH_WRITE 0 ; 0x30C DEPTH_TEST 0     <- depth off
0x384 POLYGON_OFFSET factor/units 0,0 ; 0x3EC POINT_SIZE 8 ; 0x318 POINT_PARAMS 0,0 ; 0x380 LINE_WIDTH 8
0x38C POLYGON_MODE front/back 0x1B02 (FILL) ; 0x39C CULL_FACE 0x405, FRONT_FACE 0x901
0x324 POLYGON_SMOOTH 0 ; 0x308 CULL_FACE_ENABLE 0                    <- cull off
0x3C0 TEX_GEN_MODE x 8 = 0 ; 0x3E0 TEX_MATRIX_ENABLE(0,1) = 0
0x680 FOG_COEFF 1.5, -0.09, 0 ; NOP ; 0x29C FOG_MODE 0x802, 2
0x3E8 VIEW_MATRIX_ENABLE = 6
0x358 COLOR_MASK = 0x01010101
0x500 PROJECTION_MATRIX = identity (16 floats)
0x394 DEPTH_RANGE near 0.0, far 65536.0
0x6E8 VIEWPORT_TRANSLATE = -2048.0, -2048.0, 0, 0
vertex defaults: COL_4F 1,1,1,1 ; COL2_3F 0,0,0 ; NOR_3F 0,0,1 ; TX0_4F/TX1_4F 0,0,0,1 ; FOG_1F 0 ; 0xCEC EDGEFLAG 1
```
Stencil is off because 0x32C STENCIL_ENABLE = 0.

### Render target (`set_render_target`): ARGB8 or 16-bit
```
6 x NOP                                      ; Mesa nv10_emit_framebuffer: "nv11 seems to get sad" without them
0x208 RT_FORMAT    = 0x100 (LINEAR) | color  ; A8R8G8B8 = 0x108, X8R8G8B8 = 0x105, R5G6B5 = 0x103, B8 = 0x109
                                             ; depth bits 4: Z24S8 = 0x00, Z16 = 0x10 (unused, no depth test)
0x20C RT_PITCH     = zeta_pitch<<16 | color_pitch   (nv11.py: pitch<<16 | pitch)
0x210 COLOR_OFFSET = VRAM offset (in DMA_COLOR = H_VRAM)
0x200 RT_HORIZ     = w<<16 | 0 ; 0x204 RT_VERT = h<<16 | 0
0x2C0 VIEWPORT_CLIP_HORIZ(0) = (w-1)<<16 | 0x08000800    ; Mesa nv10_emit_scissor/viewport
0x2E0 VIEWPORT_CLIP_VERT(0)  = (h-1)<<16 | 0x08000800
```
For 16 bpp, use `fmt="R5G6B5"`, pitch = w*2 and 2D surf2d FORMAT 4. The self test uses ARGB8.

### Textures (`upload_texture`, `set_texture`): 2 units, NEAREST, no mipmaps
The host writes the texels straight into VRAM through BAR1 (`burst32`). No engine is involved.
```
0x218 TEX_OFFSET(i)  = VRAM offset
0x220 TEX_FORMAT(i)  = WRAP_T<<28 | WRAP_S<<24 (3 = CLAMP_TO_EDGE) | log2h<<20 | log2w<<16
                     | 1<<12 | 5<<4 | format | 1 (DMA0 = DMA_TEXTURE0)
0x230 TEX_NPOT_PITCH(i) = pitch<<16          ; RECT (linear) formats only
0x240 TEX_NPOT_SIZE(i)  = align(w,2)<<16 | h ; RECT only; max 2046
0x248 TEX_FILTER(i)  = 0x11000000            ; MAG NEAREST (1<<28) | MIN NEAREST (1<<24)
0x3E0 TEX_MATRIX_ENABLE(i) = 0
0x228 TEX_ENABLE(i)  = 0x40000000
```
Formats (bits 11:7): RECT (linear, any size, pitch a multiple of 64): A8R8G8B8_RECT 0x900,
R5G6B5_RECT 0x880, A1R5G5B5_RECT 0x800, I8_RECT 0x980. POT (swizzled): A8R8G8B8 0x300,
X8R8G8B8 0x380, R5G6B5 0x280, A4R4G4B4 0x200, L8 0x000, I8 0x080, **INDEX8 0x580 (paletted)**,
DXT1/3/5 0x600/0x700/0x780. POT textures are stored in Morton (swizzled) order. `swizzle_offset()`
copies the Mesa gallium nv30_transfer.c `swizzle2d` (x in the even bits, y in the odd bits, square
blocks of min(w,h)). Disagreement: Mesa nv10_state_tex.c puts `HeightLog2<<20 | WidthLog2<<16`;
xf86-nouveau puts `log2(w)<<20 | log2(h)<<16`. nv11.py follows Mesa and rnndb (BASE_SIZE_U = bits
19:16). The self test uses 256x256 RECT textures, so the order does not matter there.

Paletted textures: INDEX8 exists in the format enum, and `0x250 TEX_PALETTE_OFFSET(i)` exists. Mesa
never uses either, so the palette layout (256 x A8R8G8B8 at a 64 B aligned offset, and possibly a
DMA select in bit 0 like TEX_OFFSET) is a guess. `upload_palette()` and `set_texture(...,
palette=)` implement that guess. Not exercised by the self test.

### Register combiners (`set_combiners`)
Encoding (Mesa nv10_state_frag.c, nv10_3d.xml.h). Each input byte is
`mapping<<5 | usage<<4 | source`, and the bytes are packed `A<<24 | B<<16 | C<<8 | D`.
Sources: 0 zero, 1 const0, 2 const1, 3 fog, 4 primary, 5 secondary, 8 tex0, 9 tex1, 0xC spare0,
0xD spare1. Mappings: 0 UNSIGNED_IDENTITY, 1 UNSIGNED_INVERT, 2 EXPAND_NORMAL (2x-1),
3 EXPAND_NEGATE, 4 HALF_BIAS_NORMAL (x-0.5), 5 HALF_BIAS_NEGATE, 6 SIGNED_IDENTITY, 7 SIGNED_NEGATE.
Constant 1 = `zero|UNSIGNED_INVERT` (0x20). Constant 0.5 = `zero|HALF_BIAS_NEGATE` (0xA0).
RC_OUT: CD_OUT bits 3:0, AB_OUT 7:4, SUM_OUT 11:8 (0xC = spare0), CD_DOT 0x1000, AB_DOT 0x2000,
MUX 0x4000, BIAS 0x8000, SCALE bits 17:16. In `RC_OUT_RGB(1)`, bits 29:27 select the number of
combiners: 0x3<<27 = one combiner (Mesa, and the 0x18000000 that xf86-nouveau uses), 0x5<<27 = two.
`FINAL0 = 0x300C0000` gives the result `A*B + (1-A)*C + D` with A=1 and B=spare0, so out = spare0.
`FINAL1 = 0x1C80` makes alpha = spare0.a, with COLOR_SUM_CLAMP set.

Methods: 0x260/0x264 RC_IN_ALPHA(0/1), 0x268/0x26C RC_IN_RGB(0/1), 0x270/0x274 RC_COLOR(0/1)
(A8R8G8B8 constants), 0x278/0x27C RC_OUT_ALPHA, 0x280/0x284 RC_OUT_RGB, 0x288 FINAL0, 0x28C FINAL1.
Both groups of six are contiguous, so each group is sent as one 6-word method.

| mode | IN_RGB(0) | IN_ALPHA(0) | OUT_RGB(0) | IN_RGB(1) | OUT_RGB(1) |
|---|---|---|---|---|---|
| const (3D clear) | `0x01200000` const0*1 | `0x11300000` | `0xC0` | 0 | `0x18000000` |
| tex0*tex1 | `0x08090000` | `0x18190000` | `0xC0` (AB->spare0) | 0 | `0x18000000` |
| signed DOT3 | `0x48490000` EXPAND(tex0).EXPAND(tex1) | `0x30300000` (1*1) | `0x20C0` AB_DOT->spare0 | `0xCCA020A0` spare0(signed)*0.5 + 1*0.5 | `0x28000C00` SUM->spare0, 2 combiners |

DOT3 output = 0.5 * clamp(dot(2a-1, 2b-1), -1, 1) + 0.5, replicated to RGB, with alpha = 1.
Combiner 1 re-biases the result because the final combiner clamps negative values to 0.

### Blending (`set_blend`)
Additive: `0x344 BLEND_FUNC_SRC = 1 (ONE)`, `0x348 DST = 1 (ONE)`, `0x350 BLEND_EQUATION = 0x8006
(FUNC_ADD)`, `0x304 BLEND_FUNC_ENABLE = 1`. Per channel, the result is `min(255, src + dst)`.
MIN 0x8007, MAX 0x8008, SUBTRACT 0x800A and REVERSE_SUBTRACT 0x800B are also available.

### The quad (`draw_quad`): inline vertices in screen coordinates
With an identity projection, `VIEWPORT_TRANSLATE = (-2048, -2048)` and `VIEW_MATRIX_ENABLE = 6`, a
position equals a pixel (xf86-nouveau `NV10EXAComposite` draws in pixels this way. Mesa uses
translate = vp/2 + x - 2048, which implies the same 2048 bias in the rasteriser).
```
0xDFC VERTEX_BEGIN_END = 8 (QUADS)
per corner (x0,y0) (x1,y0) (x1,y1) (x0,y1):
  0xC90 VERTEX_TX0_2F = s, t       ; texel units for RECT textures
  0xCB8 VERTEX_TX1_2F = s, t
  0xC00 VERTEX_POS_3F = x, y, 0.0  ; written last: emits the vertex
0xDFC VERTEX_BEGIN_END = 0 (STOP)
```
xf86-nouveau sends texture coordinates as `VERTEX_TX0_2I = t<<16 | s` (integer texels). That is a
fallback if the float form misbehaves.

### 2D first-light (`init_2d`, `fill_rect_2d`), from Mesa nv04_surface.c
```
subc1 OBJECT = H_SF2D (0x62); 0x180 DMA_NOTIFY; 0x184/0x188 DMA_IMAGE_SOURCE/DESTIN = H_VRAM
subc2 OBJECT = H_GDI  (0x4A); 0x180 DMA_NOTIFY; 0x198 SURFACE = H_SF2D; 0x2FC OPERATION = 3 (SRCCOPY)
subc1 0x300 FORMAT = 0xB (Y32), 0x304 PITCH = dst<<16|src, 0x308/0x30C OFFSET_SOURCE/DESTIN
subc2 0x300 COLOR_FORMAT = 3 (A8R8G8B8); 0x3FC COLOR1_A = colour; 0x400 POINT = x<<16|y; 0x404 SIZE = w<<16|h
```
This needs no 3D state at all, so it separates "PFIFO and PGRAPH work" from "celsius works".

## h. Completion and readback

After `fence()` and `wait_idle()`, the render target is in VRAM. Read it through BAR1
(`rd32(0xD0000000 + RT + y*pitch + 4x)`). There are no caches to flush, because PGRAPH writes VRAM
directly. Readback costs 4 us a pixel, so the self test samples 85 pixels by default (`--full`
reads all 65536, about 0.3 s). Expected values come from the same integer maths: modulate is
`(a*b + 127)/255` per channel with a tolerance of 2, additive has a tolerance of 3, and DOT3 has a
tolerance of 4.

---

## Unknowns / what to verify first on hardware

Run `nv11.py --teensy --stage N` with N = 1, 2, ... and fix each stage before moving to the next.
Every stage ends with `check_errors()`, which decodes all the latches above.

| # | test | pass looks like | failure signature: likely cause |
|---|---|---|---|
| 1 | `--stage 1`: reads only (BOOT_0, PFB size, INTR, STATUS) | BOOT_0 0x011000A1, size != 0, STATUS 0 | size 0: not POSTed. STATUS != 0 before we touch it: VBIOS left PGRAPH busy, so a reset is needed |
| 1b | **PRAMIN backing** (do by hand before stage 2): write a marker to `0x700000+0x10000`, then search BAR1 near `vram - 512K .. vram` for it | the marker appears at a fixed VRAM offset | not found in the top 1 MB: RAMIN is elsewhere, so the VRAM layout must avoid it |
| 2 | `--stage 2`: engines, RAMIN, context, channel; one SET_REFERENCE | DMA_GET goes 0x80 -> 0x88, REF = 1, no INTR | GET stuck at 0x80 with DMA_PUSHER/MEM_FAULT: H_PUSH object or DMA_INSTANCE wrong, or PRAMIN offset wrong (see 1b). GET stuck with no INTR: PUSH1 mode bit, DMA_PUSH or MODE not set, or the BAR1 posting read missing. REF stays 0: method 0x50 not decoded, so check that CACHE1_PULL0 is enabled |
| 3 | `--stage 3`: 2D GDI fill | RT reads 0xFF204060 | CACHE_ERROR with HASH_FAILED: RAMHT hash, size or search bits wrong. PGRAPH CONTEXT_SWITCH: CTX_CONTROL/CTX_USER not taken, so the fixed-context step failed. MISSING_HW: class not on this chip. PATCH_EXCEPTION / STATE_INVALID: method-bound objects not accepted, so use the xf86 grobj words (`0x01008062`, ... with DMA instance in word2). Nothing drawn but no errors: tiling or surface pitch |
| 4 | `--stage 4`: 3D constant clear | RT reads 0x80402010 everywhere | MISSING_HW at OBJECT: 0x96 wrong (unlikely, three sources agree). ILLEGAL_MTHD: method not on 0x96 (TRAPPED_ADDR gives which). LIMIT_COLOR / DMA_W_PROTECTION: RT outside H_VRAM or misaligned offset or pitch. Nothing drawn: the 2048 bias (try translate 0), the clip registers, or the combiner count bits |
| 5 | `--stage 5`: tex0*tex1 | matches within +-2 | All black: TEX_ENABLE or DMA select, or texcoords normalised (try 0..1 instead of texels). Scrambled: pitch alignment, or RECT vs swizzled. Off by one texel: half-texel offset, so add 0.5 |
| 6 | `--stage 6`: additive | min(255, 2*m) | Equal to stage 5: BLEND_FUNC_ENABLE ignored. Garbage: DITHER (set to 0) |
| 7 | `--stage 7`: DOT3 | within +-4 | All 128 grey: combiner 0 dot not taken, so check AB_DOT. Saturated: the combiner count bits (`5<<27` vs `3<<27`) |

Specific unknowns, ranked by how likely they are to bite:
1. **Where PRAMIN lands in VRAM.** The code assumes the top 512 KB (nouveau). If it maps over the
   low end instead, the 2D/3D writes could corrupt RAMHT. Check with test 1b. All surfaces sit
   between 8 and 11 MB, away from both ends.
2. **The fixed context.** Writing about 330 context registers plus the pipe by MMIO is what nouveau
   does inside an interrupt handler, but nouveau does it after the hardware has requested a switch.
   If PGRAPH still raises CONTEXT_SWITCH (INTR bit 12) on the first method, fall back to doing what
   nouveau does on that interrupt: `CTX_CONTROL` bit 16 = 0, load the context, set CTX_USER, ack,
   then `PGRAPH_FIFO = 1`. That is `load_context()` again, followed by INTR acks.
3. **DEBUG_2/DEBUG_3 values.** nouveau and xf86-nv differ (`0x25F92AD9`/`0xF5DE0830` against
   `0x24E00810`/`0x55DE0030`). nouveau's value is used because its CTX_METHODS and
   IGNORE_PATCHVALID bits are what make the class-only object words valid. If 2D works with the
   xf86 object words but not with ours, try the xf86 DEBUG values together with the xf86 words.
4. **Texture coordinates for RECT formats**: texels or normalised. xf86-nouveau sends integer texel
   coordinates (`TX0_2I`), so texels are probably right.
5. **The -2048 viewport bias** comes from xf86-nouveau's EXA code (proven on NV1x). If the output
   appears shifted by 2048 or not at all, try translate = 0 and RT_HORIZ = 2048<<16 as the init does.
6. **Combiner-count field.** Mesa uses 0x3<<27 / 0x5<<27, xf86-nouveau 0x18000000 (= 0x3<<27).
   The meaning of bits 29:27 comes from Mesa alone.
7. **Palette format** for INDEX8 / TEX_PALETTE_OFFSET: undocumented and unused by Mesa.
8. **Swizzle order** for POT textures: from the nv30 code (the same NV04-family layout is described
   in nv04 surface swizzle code). Verify with a 4x4 gradient texture before relying on it.
9. **Alignment.** RT offset and pitch must be multiples of 64 (Mesa allocates them that way).
   Texture offset probably needs 256 B (an assumption; all our offsets are 1 MB aligned).
10. **"6 NOPs" before RT changes on NV11.** Mesa does it, so nv11.py does it too.
11. **INTR latching.** With `PMC_INTR_EN_0 = 0`, the engine INTR registers still latch. This is
    assumed from the register model (the enables gate only the PMC line). If check_errors() never
    sees anything even for a deliberate bad method (bind class 0x56 to test), read NSOURCE directly.

### A deliberate-error check (recommended after stage 3)
Bind class 0x56 with `mthd(5, 0, <handle of a 0x56 object>)`. The expected result is
PGRAPH_INTR MISSING_HW (or a CACHE_ERROR if the handle is unknown). This proves the error path
works before relying on "no errors" to mean "it worked".
