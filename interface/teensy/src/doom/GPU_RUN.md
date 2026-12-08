# First hardware run of the GPU Doom renderer (env doomgpu)

A checklist for the first run of `gpu_render.c` on the card. Everything here has been tested only against the
fake NV11 in `test/doom_host`. The bring-up table (`nv11_init.h`) and the drawing features it uses were checked on
the card one by one (`gpu/doom_probe.py`), but the whole renderer has never drawn a frame on the card.

Paths are relative to `interface/`. Commands run from `interface/teensy` (pio) or `interface/host` (python).

## 0. Before you start

- The FPGA must be running the J3 link (build 7 or later, for burst frames), and the card must be on the FPGA's
  PCI host.
- `capture_server.py` may already be running for the live view. `grab.py` uses it when it is, so leave it alone.
- Build both envs first, so that a compile problem doesn't turn up halfway through:

      cd teensy && pio run -e doomgpu && pio run -e doom

  Expected sizes (commit of this file):

  | Env | FLASH code | FLASH data | RAM1 free | RAM2 free |
  |---|---|---|---|---|
  | doomgpu | 282464 | 224660 | 133472 | 17792 |
  | doom | 256936 | 197652 | 142624 | 17792 |

## 1. POST the card and set the mode

You can use either path.

**PC POST** (about 90 s):

    cd teensy && pio run -e bridge -t upload        # the first upload often fails: run it again,
                                                    # or press the Teensy's button
    cd host && python3 post.py --teensy             # POST over the Teensy link
    python3 doom_mode.py                            # VBE 0x101, 640x480x8, LFB, screen cleared

**Teensy POST:**

    cd teensy && pio run -e post -t upload
    cd host && python3 teensy_post.py && python3 doom_mode.py --teensy-post

`doom_mode.py` must report the framebuffer at 0xD0000000 with pitch 640. Grab a frame now (`python3 grab.py
mode.png`): it should be black, not "no signal".

## 2. Flash doomgpu

    cd teensy && pio run -e doomgpu -t upload       # retry, or press the button, if it does not reboot

Flashing does not touch the PCI side, so the mode set in step 1 stays.

## 3. Watch the boot lines

    cd host && python3 doom_keys.py                 # the console; it also takes keys (Ctrl-C quits)

The lines should appear in this order:

1. `@DOOM Teensy 4.1 Doom (doomgeneric), video through the GeForce. Program ~504 KB of flash, WAD region
   0x60300000-0x607C0000`
2. The WAD:
   - `@WAD DOOM1.WAD, ... bytes at 0x...` means the WAD is there.
   - `@WAD none in flash (...)` means it isn't. Send it with `python3 doom_wad.py /path/to/doom1.wad` (it reboots
     into Doom), or put DOOM1.WAD on the SD card and reboot (Ctrl-B). The WAD is not in the repository.
3. `@MEM zone: 416 KB RAM2 + 106 KB RAM1 (...), stack 24 KB`. The env doom build shows 115 KB of RAM1.
   - If RAM1 is much lower, `.bss` has grown. Compare with the `teensy_size` line of the build.
4. Doom's start-up console (`Z_Init`, `W_Init`, `R_Init`, ...). Then, at the first frame:
   - `@GPU NV11 up (1004 ops replayed) in N ms; ring 1024 KB at VRAM 0x800000`
   - `@GPU uploaded 35 palettes, 125 textures, 56 flats, 483 sprites: 3538 KB of VRAM (0x900000-0xC74980) in N ms`
     (the numbers are for doom1.wad; the upload takes a few seconds over the link).
5. Every 5 s:
   - `@STAT f frames/s, d dwords a frame, ...`. `d` is the overlay only: near 0 on static frames, more while
     the status bar or menus change.
   - `@GPUSTAT P push dwords a frame (last ...: S ss, Q quads, Y polys, N sprites, T state), emit E us,
     wait W us, R resets`.

Expected `P`, from the host test with the fake card:

| Scene | push dwords a frame |
|---|---|
| title / attract demos | ~6,000 (4,800 - 6,100) |
| E1M1 | ~2,700 - 3,000 |
| E1M2 - E1M9 walks | 600 - 4,800 |

`resets` must stay at 0. If `@GPU bring-up failed` appears, the firmware falls back to the software renderer by
itself. Copy the whole line it printed before that (`@GPU init: ...` with the register values).

## 4. Screenshots

Use `python3 grab.py NAME.png`, and send keys from the doom_keys.py console.

1. `title_gpu.png`: the title screen. The status strip at the top reads "GeForce2 MX 3D engine, 640x480 | ...".
2. `demo_gpu.png`: during an attract demo, a few seconds later (walls, floors, sprites, sky).
3. Start a game: Esc, Enter, Enter, Enter (New Game, Knee-Deep, skill). Then:
   - `e1m1_gpu.png`: standing still at the start.
   - Ctrl-G (software renderer; the console prints `@GPU off`), then `e1m1_sw.png`.
   - Ctrl-G again (`@GPU on`).

   The two E1M1 grabs are the same view, rendered both ways.
4. `e1m1_walk.png`: walk forward to the first room with the zombies, and fire once. The muzzle flash changes the
   light level.
5. If something looks wrong, isolate it with the debug bits (step 6) and grab each one.

### Reference frames from the host test (no hardware)

    cd teensy/test/doom_host && make GPU=1 && make
    ./doom_host_gpu --wad doom1.wad --frames 300 --shot 100,200,300 --out /tmp/ref_gpu
    ./doom_host     --wad doom1.wad --frames 300 --shot 100,200,300 --out /tmp/ref_sw
    # E1M1 start: add  -- -warp 1 1 -skill 3

### Expected differences from software Doom

These are the same as in the host test:

- 77-86% of Doom's 320x200 pixels are identical. Most of the rest show a neighbouring texel at the edges of
  texels (640x480 sampling).
- The sky follows Doom's mapping in 8 strips.
- Spectres are a black speckle, not Doom's fuzz.
- The status bar and menus are Doom's own pixels (the overlay).

## 5. If the picture is wrong: the present modes

How a finished frame reaches the screen. **Ctrl-P** in doom_keys.py (serial `A5 'F'`) cycles through the modes,
and the console prints `@GPU present: ...`.

| Mode | What it does | When to use it |
|---|---|---|
| `page flip (PCRTC_START)` (default) | Draws into the hidden buffer (FB0 at 0, FB1 at 0x80000), then writes PCRTC_START | Normal |
| `draw into FB1, copy to FB0 on the card` | Draws into FB1, then one textured quad copies it to FB0 (shown) | The picture freezes, flickers between two frames, or stays on one buffer: PCRTC_START doesn't move the scanout |
| `draw straight into FB0` | No second buffer; you can see the frame being built | Last resort, e.g. if the copy shows garbage |

To make a mode the default, build with `-DGPU_PRESENT=GPU_COPY` (or `GPU_DIRECT`) in the doomgpu `build_flags`.

Symptoms, and what to try:

- **Black view but the status bar is there:** the overlay works, but the 3D view does not.
  - Check `@GPUSTAT`: if `wait` is ~300000 or `resets` is rising, the card is not finishing frames. Copy the
    `@GPU frame did not finish: GET .. PUT .. PGRAPH_INTR ..` line.
  - Otherwise try Ctrl-P (copy, then direct).
- **Garbage blocks around sprites, or sprites cut by walls they are in front of:** the sprite clipping copies
  the view to WORLD (0x180000) and textures from it. That copy relies on the texture cache being invalidated
  when TEX_OFFSET is re-bound. To turn clipping off, send `python3 doom_keys.py --send X 128`.
- **Screen rolls or is offset:** check the pitch (640) with `doom_mode.py`. To put the CRTC back on VRAM 0, run
  `scanout.py --reset`; it needs the bridge firmware.
- **Doom runs but there is no picture at all:** re-send the mode (`doom_mode.py` needs the bridge, so reflash it,
  set the mode, and reflash doomgpu). Then press Ctrl-V.

## 6. Debug bits (serial `A5 'X' n`)

    python3 doom_keys.py --send X 1         # one byte: the sum of the bits below; --send X 0 back to normal

Bits that leave parts out (gpu_debug):

| Bit | Effect |
|---|---|
| 1 | no walls |
| 2 | no floors or ceilings |
| 4 | no sprites |
| 8 | full bright (one colormap) |
| 128 | no sprite clipping (sprites drawn over everything, far to near) |

Each one also cuts the push dwords, which is a way to find which part hangs the card.

The other one-shot commands are:

| Command | Effect | Console key |
|---|---|---|
| `--send G` | renderer | Ctrl-G |
| `--send F` | present mode | Ctrl-P |
| `--send S` | `@STAT` on/off | Ctrl-T |
| `--send V` | resend the screen | Ctrl-V |
| `--send B` | reboot | Ctrl-B |

## 7. Switching renderers

- **Ctrl-G** in doom_keys.py, `python3 doom_keys.py --send G`, or serial bytes `A5 47`. The console prints
  `@GPU off: software renderer` or `@GPU on: the GeForce's 3D engine draws the view`.
- The software renderer draws into FB0 through the LFB. `gpu_shutdown` puts PCRTC_START back on FB0 first.
- Compare `@STAT` frames/s between the two: the software renderer sends ~25k pixel dwords a frame, while the GPU
  sends 3-6k push dwords plus the overlay.
- Env `doom` (`pio run -e doom -t upload`) is the same firmware without the GPU code. It is the known-good
  fallback.

## 8. Memory check

The host test replays every zone allocation with the Teensy's block sizes, in the zone the Teensy has
(`test/doom_host/zone_model.c`). Peaks, with every E1 map walked for 600 frames at skill 4:

| Build | E1M1 | Worst (E1M6) | Zone |
|---|---|---|---|
| doomgpu | 232 KB | 458 KB | 522 KB |
| doom | 227 KB | 445 KB | 531 KB |

On the card, the overlay's second line shows `zone used/total K peak K` with the software renderer. In GPU mode
it shows only the zone total, so press Ctrl-G to read the peak. Check:

1. Warp through a few maps with the `idclev` cheat (`idclev12`, `idclev16`).
2. E1M6 is the tightest.
3. A `Z_Malloc: failed on allocation` error means the model is wrong.

An earlier reading on the card showed 297 KB in use on E1M1, against the model's ~230 KB. Compare the two in
the software renderer, and write down what you see.

## 9. Afterwards: put the bridge back

    cd teensy && pio run -e bridge -t upload        # or: pio run -e post -t upload

Then:

- `python3 host/scanout.py --reset`. If the last GPU frame was shown from FB1, the CRTC still points at
  0x80000.
- The LLM tools (`gpu/exec`, card_loop) do their own bring-up, so they need nothing else from here.
- The WAD stays in the flash region for next time, unless an upload erased it. If it did, the next doomgpu boot
  says `@WAD none`.
