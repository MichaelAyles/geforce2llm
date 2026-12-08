# nv11sim: a GeForce2 MX (NV11) simulator for the command streams this project sends

`nv11sim` runs the same command streams as the real card. It takes the same register writes, VRAM uploads and pushbuffers, and produces the same VRAM contents and the same picture on the CRTC. It sits behind the host code's own interfaces:

- `nv11.Nv11(SimAgp(...))` works exactly as it does over the Teensy.
- Unmodified scripts run under `nv11sim/run.py`, which puts a stand-in `teensy` module in front of them.

It models the **deterministic data path bit-exactly where that path has been measured**. The known ways the card fails are reported as **hazards**, never silently. Everything not modelled raises `SimUnsupported`.

The accuracy table below separates three kinds of behaviour:

- **measured:** compared against card data;
- **fitted:** a rule chosen to reproduce card measurements;
- **assumed:** not yet checked on the card.

The differential harness (`diff.py`, `compare_capture.py`) exists to move rows from assumed to measured.

```
python nv11sim/run.py nv11.py --teensy --full                        bring-up self test (SELFTEST PASSED)
python nv11sim/run.py measure.py --out /tmp/m                        combiner tables (identical to gpu/measurements)
python nv11sim/run.py exec/run_mz.py --card --check --tokens 8       Minueza on the simulator vs SimCard
python nv11sim/run.py --hazards emulate jump_trick.py --only barrier the pusher/JUMP rule
python nv11sim/run.py --mode 0x145 --frame sim.png SCRIPT ...        save what the CRTC shows at exit
python nv11sim/selftest.py --seeds 300 [--unverified]                C kernel vs numpy reference
python nv11sim/diff.py --card --seeds 50 --bisect                    card vs simulator (needs hardware)
python nv11sim/compare_capture.py sim.png http://127.0.0.1:8090/frame.png [--fit]
python nv11sim/doomtrace.py e1m1.trace --save-dir out                Doom host test trace vs nv11_fake frames
```

Use the project venv (`interface/.venv/bin/python`): numpy, PIL, and tokenizers for the LLM runners. The C fragment kernel (`frag.c`) is compiled on first use with `cc -O2 -shared -fPIC -ffp-contract=off` into `nv11sim/_build/`, which is not committed. If no compiler is available, everything runs in numpy, which is about 6× slower. `NV11SIM_ENGINE=numpy` forces numpy.

## Files

| file | what |
|---|---|
| `card.py` | `Nv11Sim`. It provides:<ul><li>BAR0/BAR1/IO bus entry points and the register file: PMC, PFIFO, PGRAPH error latches, USER area, PCRTC_START.</li><li>RAMIN: RAMHT lookup, ctxdma decoding with limits, object binding.</li><li>The PFIFO DMA pusher and puller with a 128-entry CACHE1, and the hazard bookkeeping.</li></ul> |
| `celsius.py` | The class 0x96 object: method state with the card's argument checks, vertex assembly, primitives, rasterisation, and the numpy fragment pipeline (the reference). Decides per primitive whether the C kernel can run it. |
| `combiners.py` | The register combiners: two general stages and the final combiner. Integer arithmetic ported from `exec/simcard.py`, measured bit-exact. |
| `texture.py` | Texture formats, swizzle, wrap, nearest fetch and INDEX8 palettes. Returns every address read, for the hazard checks. |
| `frag.c`, `fast.py` | The C transcription of the fragment pipeline (coverage, planes, fetch, combiners, alpha test, ONE/ONE blend, mask, ROP, hazard checks) and its ctypes binding. |
| `twod.py` | The 2D objects nv11.py binds: surfaces 0x62, GDI rect 0x4A (solid fill), blit 0x5F/0x9F. |
| `crtc.py` | VGA CRTC/sequencer/attribute/DAC state, the VBE mode presets, the scanout picture, and the capture-chain geometry. |
| `link.py`, `run.py` | `SimAgp` / `FakeTeensyLink` (the TeensyAgp/TeensyLink API) and the launcher that installs them as `teensy`. |
| `gen.py` | Random legal scenes for differential tests, and a replayer through the nv11.py driver. |
| `selftest.py` | Scenes on two simulators, C engine vs numpy, compared byte for byte. |
| `diff.py` | Scenes on the card and on the simulator, compared byte for byte. It explains the first divergence and bisects to the first differing draw. |
| `compare_capture.py` | Simulated scanout vs a capture frame, with the measured map or `--fit`, a tolerance, and an analog colour calibration table. |
| `doomtrace.py` | Replays a link trace of the Doom host test into the simulator and compares each screenshot with nv11_fake's. |

## Design

**Bus.**
- BAR1 writes and bursts go to a `uint8` VRAM array of 32 MB (`vram32` is a view of it).
- BAR0 goes to a register file with side effects.
- I/O ports go to the VGA block.
- PRAMIN (BAR0 + 0x700000) is the last 1 MB of VRAM.

**PFIFO.**
- Writing `USER_DMA_PUT` runs the channel.
- The **pusher** parses words into CACHE1:
  - increasing and non-increasing headers;
  - the NV04 "old" JUMP;
  - NOP;
  - errors in DMA_STATE: INVALID_CMD, MEM_FAULT against the push ctxdma limit. CALL/RETURN do not exist on NV11 and are treated as INVALID_CMD.
- The push ctxdma (base, limit) is fetched once, when `CACHE1_DMA_INSTANCE` is written. This was measured: extending the ctxdma afterwards has no effect.
- The **puller** executes entries:
  - OBJECT binds through RAMHT; a missing handle is CACHE_ERROR / HASH_FAILED;
  - handles at 0x180–0x1FC are translated to instances;
  - REF_CNT (0x50) waits for the engine to be idle.
- The pusher stays ahead of the puller. CACHE1 holds 127 entries, and the entries of a draw that has not landed stay "held" until it lands.

**Celsius.**
- Methods are stored as raw words and decoded at draw time.
- Each draw allocates a *write generation*.
- The rect fast path handles every LLM pass: an axis-aligned quad whose two triangles have bit-identical attribute planes.
- Other primitives are split into triangles; QUADS are split (0,1,2)(0,2,3).
- Fragment pipeline: attribute planes → texture fetch → combiners → alpha test → ROP (blend, colour mask, format).
- The pipeline runs in two phases: every colour of the primitive is computed (all texture reads) before any write. This is the same in C and in numpy.

**Hazards (`common.HazardPolicy`; `--hazards raise|record|emulate`, env `NV11SIM_HAZARDS`; default `raise`).**

| hazard | rule | card evidence |
|---|---|---|
| `texture-read-before-drain` | A texture read of bytes written by a draw that has not been drained. Drains are: REF_CNT, an idle wait, or a render-target change (RT_FORMAT/RT_PITCH/COLOR_OFFSET). | Barrier `none` fails on the card; a 200-pass chain changing the RT each pass needs no barrier. |
| `stale-texture-cache` | A unit reads a 32-byte line it cached before the line was rewritten, with no TEX_OFFSET/FORMAT/ENABLE (or PALETTE_OFFSET for the palette) write to that unit in between. | Barrier `ref` alone fails and `rebind+ref` works (exec/passes.py measurements). The 32-byte line size is assumed. |
| `pusher-read-before-draw-landed` | The pusher fetched a pushbuffer word that a draw rewrites after the fetch. | `emulate` mode returns the old word, as the card does: jump_trick's trap blocks run. |
| BAD_ARGUMENT (PGRAPH error, not a hazard) | TEX_OFFSET % 128, COLOR_OFFSET % 64, RT pitch % 64 or 0, NPOT pitch % 64, RECT height ≥ 2048. | All measured. |

Texture hazards in `emulate` mode are recorded but still return fresh data: what the card returns there is not known.

**Speed** (this machine, C kernel):

| workload | time |
|---|---|
| Minueza-32M (about 2500 passes and 4300 draws a token) | `run_mz --card --check`: 7.1 s per token (SimCard's own lockstep evaluation included); `run_mz --card` alone: 8–9 s per token. Why the run without the check is slower was not tracked down (profile pending). |
| stories260K, 6 tokens | about 25 s |
| measure.py | 2 s |
| measure_more.py | 17 s |
| Doom E1M1, 130 frames (1.85M link records) | 56 s to replay |
| Fill | about 1.4 Mpixel/s (two textures and a blend; numpy: 0.22) |

## Accuracy table

| area | behaviour | status | evidence |
|---|---|---|---|
| Combiners | Input mappings, products, DOT3, SUM, bias, scale, one rounding (half up), clamp to ±255; final combiner A·B+(1−A)·C+D with one rounding. | **measured** | measure.py + measure_rc.py on the simulator reproduce all 10 card tables in `gpu/measurements` exactly. |
| Combiners | MUX output, spare0+secondary, primary/secondary colour inputs. | MUX raises; the others are assumed | |
| Textures | A8R8G8B8_RECT (pitch any multiple of 64, 2048 wide), INDEX8 swizzled POT through an A8R8G8B8 palette (REPEAT, CLAMP_TO_EDGE), I8_RECT (index in the blue byte), nearest = floor. | **measured** | measure_more (palette, palette2, addressing), doom_probe (b8pal, wrap, i8rect), LLM tokens. |
| Textures | A8R8G8B8/X8R8G8B8/I8/L8 POT, 16-bit formats, MIRROR, CLAMP = edge; the alpha of I8/I8_RECT is replicated. | assumed | |
| Textures | Linear filtering, CLAMP_TO_BORDER, mipmaps, texgen, texture matrix. | raise `SimUnsupported` | |
| Raster | Pixel centres, top-left rule, float64 planes, POS_4F perspective (attributes/W and 1/W). | Axis-aligned quads **measured** (every LLM pass; RT_HORIZ scissor); perspective **measured** (doom_probe persp 256/256 exact); fan/polygon coverage plausible (doom_probe fan 542 px). Edge rule and sub-pixel precision assumed. | |
| Raster | Vertex colours: flat only, float → 8 bits by round. | assumed | Smooth shading raises. |
| ROP | A8R8G8B8, B8 (stores the blue byte), ONE/ONE add/min/max/rsub, alpha test before blending, the alpha test EQUAL boundary. | **measured** | measure_more blend 65536/65536 ×4, b8, alpha; doom_probe alpha. |
| ROP | X8R8G8B8, R5G6B5, blend factors other than ONE/ONE (rounding `(2v+255)/510`), colour masks. | assumed | Masks are applied per byte. |
| State checks | BAD_ARGUMENT cases (table above). | **measured** | |
| State checks | Out-of-ctxdma render target → LIMIT_COLOR / PROTECTION_FAULT. | assumed | |
| PFIFO | Headers, old JUMP, non-increasing NOP, REF_CNT waits for idle, the push ctxdma limit cached at DMA_INSTANCE, MEM_FAULT past it. | **measured** | Every runner; jump_trick; extend_push_dma notes. |
| PFIFO | 127-entry pusher lead with held draw entries: REF_CNT + ≥ (127 − draw entries − 1) NOPs needed before a computed JUMP. | **fitted** | Reproduces jump_trick on the simulator: none, ref and nop×N alone fail. `--sweep` gives the card's step exactly: ref+nop×95 fails and ×96 works, for separate NOPs and for one non-increasing NOP method. The dependence on draw size is a prediction. |
| Texture cache | Rebind+REF barrier; RT change drains. | **measured** | Barrier table above; 200-pass chain. |
| Texture cache | Line size 32 bytes, per-unit cache, invalidated by any TEX_OFFSET/FORMAT/ENABLE write. | assumed | |
| Scanout | PCRTC_START, pitch CR13/CR19[7:5]/CR42[6], 8 bpp through the DAC (6-bit, c<<2 \| c>>4). | **measured** | align pattern at 4145h vs capture: 99.99% of interior pixels within tolerance, mean 1.1 levels. |
| Scanout | Active width/height from CR01/CR12/CR07/CR25/CR2D; VBE mode presets (what the VBIOS leaves). | assumed | The simulator does not run the VBIOS mode set; `--mode` preloads them. |
| Capture | 1600×1200 → 1920×1080: x = 1.2271·x + 0.2, y = 0.8996·y + 0.4, no letterbox, columns past ~1564 cropped. | **measured** | 2026-12-07 align_fit; `--fit` independently gives 1.2265/0.20, 0.8992/1.40. |
| Capture | 640×480: 4:3 letterbox 1440×1080 centred. | assumed | To be fitted tomorrow. |
| Not modelled (raises) | Z/stencil, fog, lighting, points/lines, polygon modes, MUX, linear filter, non-identity projection, smooth colours, notifiers (recorded as unverified), 2D ROPs other than SRCCOPY, other classes. | | |

Every run reports `unverified`: the assumed features it actually used. `--report` prints it.

## Validation done offline (2026-12-07/08)

| check | result |
|---|---|
| `nv11.py --teensy --full` | SELFTEST PASSED. Every pixel of 2D fill, 3D clear, tex0×tex1, additive and DOT3 checked; no errors latched. |
| `measure.py` / `measure_rc.py` | 10/10 tables identical to the card's `gpu/measurements/*.npy`, with both engines. |
| `measure_more.py` | blend add/max/min/rsub 65536/65536; palette 256/256; palette2 256/256; 2048-wide and offset addressing; alpha EQUAL; B8 = blue byte; 200 dependent passes with no flush correct. |
| stories260K | `exec/run.py --card --resident --barrier rebind+ref --check`: token ids identical to SimCard; no hazards. |
| Barrier modes | `none`, `rebind` and `rebind+nop` are flagged `texture-read-before-drain`; `ref` is flagged `stale-texture-cache`. These are exactly the modes that fail on the card. |
| Minueza-32M | `exec/run_mz.py --card --check`, 17 positions ("The capital"): every token id identical to SimCard, so to the card. Numpy engine and C engine; 0 hazards, 0 unverified features, 0 unmodelled methods. |
| `jump_trick.py --hazards emulate` | visible ✓; stale 4/4; barrier table as on the card (`--sweep`: 95 NOPs trap, 96 work; the card's step); chain of 100 and 1000 computed jumps completes; data-dependent loop K=10/200 exits by itself with the right counter. |
| `doom_probe.py` | All probes pass as on the card: scissor 100/100, palswitch 2176/2176, b8pal 256/256, persp POS_4F and TX_4F exact 256/256, fan/polygon 542 px with 0 stray, wrap 256/256, alpha 64/64, i8rect 640/640. |
| Doom host test | E1M1, 130 frames, traced with `NVF_TRACE` and replayed by `doomtrace.py` (1.85M link records, 29,668 primitives, 0 hazards).<br>Frames 30/60/120 differ from nv11_fake's in 16, 13 and 7 of 307,200 pixels. The differences are isolated pixels where one model picked the neighbouring texel, or a triangle-edge pixel: the fake interpolates perspective attributes in float32 with inclusive edges, while the simulator uses float64 with the top-left rule. Neither is the card's truth yet; `diff.py --unverified` scenes with perspective triangles will settle it. |
| `selftest.py` | 300 verified + 300 unverified random scenes: C kernel and numpy identical (bytes and hazard events). |
| Scanout | `lastcall/align.py 1600 1200 1664 0` under `run.py --mode 0x145` vs the real capture `align_1600c.png`: 1,948,444 interior pixels compared, 245 outside tolerance 48 (0.01%), mean difference 1.1 levels. The DAC→capture colour table is printed (e.g. (0,85,255) → (1,77,250)). |

## Tomorrow: the differential harness (card powered, Teensy + FPGA up)

1. **Random scenes, card vs simulator.**
   ```
   python nv11sim/diff.py --card --seeds 100 --bisect                 verified features only
   python nv11sim/diff.py --card --seeds 100 --unverified --bisect    the assumed rows of the table
   python nv11sim/diff.py --card --replay nv11sim_fails/seed_17.json --bisect
   ```
   A scene is:
   - one or two render targets of up to 48×48 (A8R8G8B8 or B8; X8R8G8B8 with `--unverified`), with random backgrounds;
   - 1–6 draws with random textures, palettes, combiner programmes (1–2 stages, all mappings, DOT, bias, scale), ONE/ONE blend equations, alpha tests, and texel-exact quads;
   - with `--unverified`: triangles, fans, strips, perspective, scaled coordinates, flat colours and colour masks;
   - optionally a feedback pass that reads the first target through the rebind+REF barrier (the LLM pattern).

   For each divergence, diff.py prints:
   - the first differing byte (pixel, channel);
   - the draw that wrote it in the simulator, with its state (RT, blend, alpha test, colour mask, the 12 combiner words);
   - the texture coordinates and texel the simulator used at that pixel, flagged when a coordinate sits on a texel edge;
   - with `--bisect`, the first draw after which card and simulator differ, found by re-running prefixes on both.

   Failing scenes are saved as JSON to replay. Readback is one BAR1 dword at a time, so keep `--max-size` small.

   `--sim-only` checks the harness without hardware. A perturbed-rounding "card" made it report and bisect 7/40 scenes correctly.

2. **Scanout against the capture.**
   - Run a script on the card, wait for the converter, then grab `http://127.0.0.1:8090/frame.png`. After a mode set the converter gives black frames, then solid blue for about 5 s, so wait at least 6 s.
   - Run the same script under `nv11sim/run.py --mode 0x145 --frame sim.png`.
   - Then: `compare_capture.py sim.png frame.png [--fit] --out diff.png`.

   For 640×480 (mode 101h), use `--fit` to replace the assumed letterbox map in `crtc.CAPTURE_MAPS`.

   The measured map assumes CRTC pitch 1664 at 4145h. Pitch 1600 scans out fine, but a working set at pitch 1600 breaks the 128-byte TEX_OFFSET rule on odd rows.

3. **Rules worth a probe** (each is a row in the table above):
   - **set_start 0x300000 in 640×480:** it did not show in the 2026-12-07 grab. Write a pattern at 0x300000, set_start, wait more than 6 s, grab, and compare with `run.py --frame`. The simulator scans out from PCRTC_START immediately.
   - **Pusher lead vs draw size:** jump_trick `--sweep` with draws of 1, 2 and 4 quads. The fitted rule predicts the NOP threshold moves by the draw's method entries (127 − entries − 1).
   - **Which writes invalidate the texture cache:** TEX_OFFSET alone vs TEX_FORMAT alone vs TEX_ENABLE alone vs PALETTE_OFFSET, each with REF. The simulator assumes any of them; the card only proved "rebind".
   - **The texture cache line size:** rewrite 1 texel, then read its neighbours without a rebind.
   - **Raster rule on shared edges and sub-pixel vertices:** `diff.py --unverified` scenes; the Doom differences above sit there.
   - **Blend factors other than ONE/ONE**, and **X8R8G8B8 / R5G6B5 targets**: `diff.py --unverified` covers X8; add R5G6B5 if needed.
   - **Pass cost model** (not simulated): 8×8 pass ≈ 2.5 µs; 640×64 A8R8G8B8 ≈ 276 µs (≈148 Mpixel/s); barrier ≈ 1 µs (lastcall/passcost.log).

## Hooks in existing modules

One tiny hook, outside this package:

- `teensy/test/doom_host/j3link_fake.c` (host test only, not firmware): with env `NVF_TRACE=file`, the fake link records every memory write, memory read (with the value returned), I/O write and screenshot (12-byte records, plus a 64-byte path after a screenshot record) for `doomtrace.py`. Without the env variable it does nothing.

Nothing else outside `gpu/nv11sim/` was changed. nv11.py, teensy.py, scanout.py, the exec runners and the probes run unmodified.

## Known gaps

- **No golden VRAM dump from the card exists.** Validation is against the card's measured tables, SimCard (which matches the card token for token), probe pass/fail results and one capture.
- **No timing model.** The simulator executes instantly. The pusher lead is modelled by entry counts, not time. Scripts that report rates (measure_more fill, jump_trick chain/loop) print the simulator's own speed.
- **The Doom firmware path is a trace replay.** No live socket and no C API. The host test records its link traffic and the simulator replays it. Reads are re-issued and compared, but the firmware's control flow followed nv11_fake's answers. Three reads differ (PMC_ENABLE twice, PGRAPH 0x400764 once) without effect on the frames.
- **VGA register state comes from VBE mode presets,** not a VBIOS run. Text modes and planar modes are not modelled.
- **The puller's REF_CNT drains the whole engine at once.** Partial completion within a draw (where the card could expose half-written targets) is not modelled.
- **2D:** GDI solid rects and SRCCOPY blits only. Blit overlap order is assumed.
- **Notifiers, interrupts to the host, and the context switch are not modelled.** PGRAPH errors latch the registers check_errors reads and block until cleared, as on the card.
