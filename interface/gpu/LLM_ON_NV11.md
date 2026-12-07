# An LLM on the NV11 (GeForce2 MX): design

Goal: run a llama2.c-style transformer on the GeForce2's pixel pipeline. The Teensy and FPGA only
build and send command streams, the way a driver would. Every multiply, sum, max, exp, rsqrt and
argmax is done by the card, and the intermediate tensors are surfaces in VRAM that can be put on
screen.

Companion code is in `sim/`. It is a bit-accurate simulator of the arithmetic described here, with
the float reference beside it.

| file | what it is |
|---|---|
| `sim/model.py` | llama2.c checkpoint and tokenizer loader; float32 reference (matches `run.c` greedy output token for token); records every intermediate |
| `sim/gpusim.py` | the combiner, blend and palette model. `python3 gpusim.py` re-checks it against `measurements/*.npy` (65536/65536 on both tables) |
| `sim/gpu_model.py` | the forward pass made only of gpusim operations, with a log of every pass and its pixel count. It records the same named intermediates as the float model, so the two can be compared layer by layer, and later against the card |
| `sim/compare.py` | calibrate, then teacher-forced agreement, per-site errors, greedy text from both, pass list. `--prescale`, `--model plain256` etc. switch the unmeasured hardware assumptions |
| `sim/optest.py` | each op in isolation (rmsnorm, every matvec, attention) against its float counterpart |
| `sim/fakequant.py` | the storage floor: 8-bit storage with exact arithmetic |

Model files stay out of git (`sim/.gitignore`). Set `LLM_MODEL_DIR` to a directory containing
`stories260K.bin` and `tok512.bin`, both from the llama2.c releases on Hugging Face (karpathy/tinyllamas).

---------------------------------------------------------------------------------------------------

## 0. What the hardware gives us (verified)

| capability | status | source |
|---|---|---|
| Register combiners: 2 general stages + final, RGB and alpha portions, 8 input mappings, AB / CD / AB+CD / AB·CD (DOT3), mux, output scale ×½ ×1 ×2 ×4, bias −½, 2 constant colours | spec | NV_register_combiners spec; nouveau `nv10_3d.xml.h` (RC_IN/RC_OUT/RC_COLOR) |
| Combiner precision: "NV10 does the computations as 9-bit signed fixed point" | spec | NV_register_combiners, issue "precision" |
| **Exact combiner arithmetic** (section 3a) | **measured**, 65536/65536 entries on two tables | `measurements/modulate_r.npy`, `dot3_r.npy` |
| Textures A8R8G8B8, L8, I8, A8; **INDEX8 (paletted, swizzled only)**; I8_RECT and A8R8G8B8_RECT linear ("rect") textures; TEX_PALETTE_OFFSET per unit; 2 texture units | spec | nouveau `nv10_3d.xml.h`, `nv10_state_tex.c`; EXT_paletted_texture |
| Render targets: R5G6B5, X8R8G8B8, A8R8G8B8, **B8**; LINEAR or SWIZZLED surface | spec | nouveau `nv10_3d.xml.h` RT_FORMAT |
| Render to texture: the render target is just a VRAM offset, and a texture is a VRAM offset, so a surface rendered in one pass is a texture in the next | by construction | `nv11.py` already renders to an offscreen VRAM surface |
| Blending: BLEND_EQUATION **ADD, MIN, MAX, SUBTRACT, REVERSE_SUBTRACT**; BLEND_COLOR; per-channel COLOR_MASK; ALPHA_FUNC (alpha test) | spec | nouveau `nv10_3d.xml.h`; EXT_blend_minmax, EXT_blend_subtract |
| Dot product: DOT3 of two expanded RGB inputs in one stage; when the dot is on, the stage's sum output must be DISCARD | spec | NV_register_combiners |
| The final combiner takes unsigned inputs only (clamped to [0,1]) | spec | NV_register_combiners |
| Hardware T&L: float 4×4 transforms, lighting | spec | section 2e: evaluated, not used for arithmetic |
| VRAM: 32 MB on this card; nv11.py keeps the low 8 MB for VGA/VBE and the top 1 MB for RAMIN | measured, PFB_CSTATUS | `NV11_3D_BRINGUP.md` |
| Fill rate: GeForce2 MX 175 MHz × 2 pipelines × 2 texture units = 350 Mpix/s single-textured, about 350 Mpix/s dual-textured, memory-bound below that at 32 bpp | spec sheet, not measured | |
| Link: burst writes 2M dwords/s, single reads about 4 µs | measured | `NV11_3D_BRINGUP.md` |

---------------------------------------------------------------------------------------------------

## 1. (a) Model choice

| model | params | matvec MACs per token | int8 weights | KV cache, int8, full context | attention MACs at position p |
|---|---|---|---|---|---|
| **stories260K** (dim 64, 5 layers, 8 heads, 4 kv heads, hidden 172, vocab 512, ctx 512) | 0.26 M | 0.26 M | 0.26 MB | 0.16 MB | 640·p |
| stories15M (dim 288, 6 layers, 6 heads, hidden 768, vocab 32000, ctx 256) | 15.2 M | 15.2 M (5.97 M layers + 9.22 M classifier) | 15.2 MB | 0.88 MB | 3456·p |
| stories42M (dim 512, 8 layers, hidden 1376, vocab 32000, ctx 1024) | 41.7 M | 41.7 M | 41.7 MB | 8.4 MB | 8192·p |
| stories110M | 109.5 M | | 110 MB | 18.9 MB | |

About 23 MB of VRAM is free: 32 MB minus the 8 MB VGA/scanout area minus 1 MB RAMIN. Scratch
surfaces need under 1 MB.

- **stories260K is the bring-up model.**
  - All weights, tables and the cache fit in 1 MB.
  - One token is about 1800 passes and 131 K pixels (section 5).
  - The simulator runs the whole thing bit-accurately in seconds per token.
- **stories15M is the "real" target.**
  - 15.2 MB of int8 weights plus 0.9 MB of cache fits in the 23 MB.
  - The 32000-row classifier exceeds the 2048-texel texture limit, so it is split into tiles of
    2048 rows (16 draws).
  - About 7.6 M pixels per token gives roughly 13–25 tok/s if fill-bound.
  - It has not been simulated yet. `model.py` reads any llama2.c checkpoint; the calibration in
    `compare.py` would need its 32000-token tokenizer and more time.
- stories42M does not fit as int8. Weights at 4 bits, read through an INDEX8 palette as a
  per-matrix codebook (16 or 256 centroids), would fit in about 21 MB. That is one palette
  lookup per weight and no extra passes. It is possible, but only after 15M works.

---------------------------------------------------------------------------------------------------

## 2. (b) How each op maps onto the GPU

### Number formats

Everything stored is an 8-bit channel u. The combiner sees a register value (an integer, 1.0 =
255). Each tensor has a static **unit**: the real value of one register step. Units come from
calibration, offline (section 3).

| format | register | used for | why |
|---|---|---|---|
| **S8** | HALF_BIAS_NORMAL(u) = u − 128 | activations, cache | exact zero. A stage output r is stored as r + 128, added exactly with the HALF constant (measured: HALF = 128 exactly) |
| **E8** | EXPAND_NORMAL(u) = 2u − 255 | weights, cos/sin, SiLU palette | odd codes −255…255: twice S8's resolution and ±1 exact, but no zero. Fine for data the host writes once |
| U8 | u | non-negative values (x², exp, probabilities) | |

A stage forms its products exactly, sums them exactly, and rounds once to nearest:
`r = round(Σ ra·rb · gain / 255)`. A product therefore has the unit `255·unit_a·unit_b/gain`.
The gain is one of ¼…16, made from the stage 0 scale (before the rounding) and stage 1 ×2/×4,
which is exact. An exact add keeps the unit; an average (×½) doubles it.

### Dot products: matvec, q·K, p·V (about 90% of pixels)

y = W x, W is [rows, n].

1. **Product pass ("dot4").**
   - Inputs:
     - tex0 = the weight texture: one row of W per texel row, 4 consecutive weights per RGBA
       texel, E8.
     - tex1 = x as a 1-texel-high texture, stretched over every row (constant v).
   - Stage 0:
     - RGB = DOT3(EXPAND(tex0.rgb), HALF_BIAS(tex1.rgb)).
     - Alpha = EXPAND(tex0.a)·HALF_BIAS(tex1.a) + HALF·ONE. The HALF·ONE term is the re-bias
       that makes the output S8.
   - Stage 1 RGB = spare0.rgb + spare0.a, giving 4 MACs and one rounding per pixel.
   - Each output pixel holds the partial dot product of one row, in one channel.
     - Four passes, colour-masked to R, G, B and A, fill rows 4i…4i+3 into pixel row i.
     - The texcoord v is scaled ×4 and offset by the channel number.
   - Output image: rows/4 pixel rows × n/4 columns.
2. **Reduction tree.** log2(n/4) passes.
   - Each pass reads the left half and the right half of the previous image: the same surface
     bound as tex0 and tex1 with a texcoord offset of w/2. It renders a w/2-wide image into the
     other ping-pong surface.
   - Each level is either:
     - **sum**: HALF_BIAS(a)·ONE + HALF_BIAS(b)·ONE. Exact, but it can saturate.
     - **avg**: the same with ×½. One rounding, never saturates.
   - The per-matrix gain and the sum/avg schedule come from calibration (`DotPlan`). They are
     chosen by a predicted-error cost: saturation probability against rounding noise.
3. **Rescale pass.**
   - tex0 = the sums column; tex1 = a per-row constant byte. The per-row weight scale, the output
     unit and the gain are folded into that one byte.
   - The expected rounding bias of the tree is removed through the same pass's offset.
   - Output: y in its unit, S8.

Matrices whose best gain is ½ are stored with half-range weights (codes within ±127), so they run
at gain 1. A gain-½ dot4 is impossible: the alpha portion would need the dot and a sum in one
stage, which the spec forbids.

Scores (q·K) use k4 = 1 (one product per channel) and read both operands with EXPAND_NORMAL,
which gives products 4× finer.
- The resulting Σ(2a+1)(2b+1) has extra terms:
  - The Σa term is per key. It is corrected with a byte stored next to each key when the key is
    written.
  - The Σb term is common to every key, so it drops out of the softmax.
- p·V uses k4 = 1, U8 probabilities (unit 1/255) and S8 V.

### The other ops

| op | passes (pixels for stories260K) | how |
|---|---|---|
| embedding | 0 | the Teensy sets the texcoord v of the next pass to the token's row of the S8 embedding texture |
| RMSNorm | x·s (smoothing copy), x², log2(64) reductions, normalise | sum of squares via the same tree. The sum byte is then read as an **INDEX8 texture through an rsqrt palette** (built once by the host for this site's unit), which yields the per-vector scale byte. The normalise pass is xs · that byte. Norm gains are folded into the next matrix's columns |
| q, k with RoPE | 2 mul + 1 add | `[q; q_sw] = [Wq; Wq_sw] x`, where q_sw's rows are Wq's rows swapped and negated (exact, inside the stacked matvec). Then q·cos + q_sw·sin with cos/sin as E8 tables (texcoord row = position) |
| 1/√head | 0 | folded into Wq |
| KV cache write | 2 | render q's/k's 32 values into row `pos` of the cache surfaces (plus the key-correction byte) |
| softmax max | log2(T) MAX-blend passes | per head |
| d = m − s | 1 | HALF_BIAS(m)·ONE − HALF_BIAS(s)·ONE: exact, U8 ≥ 0 |
| exp | 0 extra | d read as INDEX8 through an exp palette: `e = round(255·exp(−d·unit))` |
| log Σexp | 2 trees + 2 palettes + MAX blend | an exact (saturating) sum tree and an all-average tree, each mapped through a log palette (the average one corrected to a lower bound); a MAX blend keeps the right one |
| p | 1 add + palette | p = exp(−(d + lse)) through the exp palette, U8 |
| residual add | 1 | `(ya·ca + yb·cb)·gain/255`, ca and cb constant colours: rescales both inputs into the residual unit |
| SwiGLU | 1 | h1 read as INDEX8 through a SiLU palette (E8 output), times h3 |
| classifier | matvec | wcls is shared with the embedding |
| argmax | log2(512) MAX blends + 1 | then one pass writes the token index (two bytes) where `logit == max` (ALPHA_FUNC EQUAL); the Teensy reads that one dword |

### What stays on the Teensy, and why

- **Per token:**
  - Sequencing: send or replay the command stream.
  - Read back one dword (the token id), about 4 µs.
  - Set the embedding row, the cos/sin row and the cache row to `pos`.
  - The token id must cross the link anyway, because it is the text being printed.
  - There is no way for the GPU to turn a token id into a texture coordinate: NV11 has no
    dependent texture reads (those are NV20 texture shaders), and a 256-entry palette cannot hold
    512 tokens × 64 dims.
- **Once, at load time:**
  - quantise and upload weights, tables (cos/sin) and palettes (rsqrt, exp, log, SiLU)
  - compute the per-row constant bytes
- Nothing else: no arithmetic on activations.

### (e) Hardware T&L, evaluated

- **What it does:** the T&L unit does 4×4 float matrix × vertex transforms (16 MACs per vertex at
  float precision), plus lighting. At about 20–25 M vertices/s that is 300+ MFLOP of real float
  maths, far more precise than the combiners.
- **Data in:**
  - Weights would have to be matrix loads in the command stream: 16 dwords per 16 weights. That
    is 1 dword per MAC of command bandwidth.
  - Activations would be vertex data. Vertex arrays can be fetched from VRAM, but only as float
    or short positions and colours. The pixel pipeline writes 8-bit channels, so a rendered
    surface cannot become a float vertex array.
  - Render-to-vertex-array of 16-bit values (an R5G6B5 target read as shorts) is conceivable, but
    unverified and awkward.
- **Data out:**
  - A transformed vertex leaves only as a rasterised position (about 12 + 4 bits of sub-pixel
    position, but you only see *where* a pixel landed) or as an interpolated colour clamped to
    8 bits.
  - Neither feeds the next layer without the Teensy reading it back.
- **Verdict:** no path keeps the precision on the card from one op to the next. T&L is used only
  to place the quads. It might help in a later experiment for one high-precision scalar per pass
  (e.g. the RMSNorm scale), but the palette route already does that well (the attn_norm error is
  2.4%).

---------------------------------------------------------------------------------------------------

## 3. (c) Precision strategy

### 3a. The measured combiner (the base everything rests on)

Fitted **bit-exactly** on all 65536 entries of both tables measured on the card (`sim/gpusim.py`,
`check_measurements`):

- registers are integers, 1.0 = **255** (not 256), clamped to ±255
- a texel u gives register u; EXPAND_NORMAL(u) = 2u − 255; the HALF constant = 128; ONE = 255
- all products of a stage (AB, AB+CD, DOT3) are summed **exactly** and rounded **once, to
  nearest**: `r = floor((2Σ + 255) / 510)`
- modulate = round(x·y/255); the output byte = r clamped to [0, 255]

Consequences:
- EXPAND has no exact zero. This is why activations use HALF_BIAS and only constant data uses
  EXPAND.
- 255 = 15·17, so products of multiples of 15 and 17 are exact. That opens an exact nibble-split
  multiply (section 3d).

### 3b. The tricks, in the order they were needed

Agreement is teacher-forced top-1 against float32 on 316 tokens: 4 prompts, sampled text, after
calibration on different prompts. Standard error ±2.4 points.

| step | top-1 | what it fixed |
|---|---|---|
| naive: per-tensor units, one MAC per pixel, all-average reductions | ~4% | |
| single rounding per stage, down-scaling in stage 0 not stage 1, cost-planned sum/avg schedule, tree rounding bias removed in the rescale | 46% | double rounding and half-up bias were adding a systematic offset to every dot product |
| full output unit for both RoPE products | | saturation |
| per-head score windows from calibration (offset + unit per head) | | one global score range was ~0.6 nats per step |
| q/k balancing per kv-channel pair (pair-tied) and per-head q/k units | | |
| per-row weight scales, E8 weights | | |
| SmoothQuant-style smoothing (α = 0.75) folded into weight columns | | (within noise for top-1; it delays greedy divergence, see 4) |
| **dot4**: DOT3 + alpha = 4 MACs per rounding | | 4× fewer roundings and product passes |
| half-range weights instead of gain ½ | | |
| EXPAND reading for q·K with the per-key correction byte | | |
| **result: measured combiner model** | **74.7%** (GPU pick in float top-5: 96.5%) | |

### 3c. Errors, quantified

Storage floor (`fakequant.py`): float arithmetic, but every stored tensor rounded like the GPU
stores it (60 tokens × 4 prompts):

| what is stored at 8 bits | top-1 |
|---|---|
| everything (activations, weights, scores, probabilities) | 91.5% |
| everything except "act" (kept float) | 97.5% |
| everything except attention (scores and p) | 89.0% (noise: att is not the issue) |
| 16-bit activations, 8-bit weights | 99.2% |
| 16-bit activations and weights | 100% |

The GPU scheme, `compare.py` (`--cal-len 200 --eval 80`, 316 tokens):

| configuration | top-1 | GPU pick in float top-5 | greedy matches float for |
|---|---|---|---|
| **default** (measured model, α = 0.75) | **74.7%** | 96.5% | 21 tokens |
| no smoothing (α = 0) | 75.6% | 97.2% | 10 tokens |
| exact q·K (experiment: no rounding in scores) | 77.2% | 97.2% | 28 tokens |
| `--model plain256` (the old 1/256 guess) | 67.7% | 92.1% | 26 tokens |
| **`--prescale`** (×2/×4 applied after the rounding) | **38.9%** | 64.9% | 14 tokens |
| `--prescale --half-round floor` | 38.9% | 71.8% | 10 tokens |

Per-op error, layer 0, each op fed exactly quantised float inputs (`optest.py`):

| op | rel. RMS error | 8-bit storage floor |
|---|---|---|
| rmsnorm | 2.4% | |
| q / k / v | 4–7% / 2–3% / 5–6% | 2.2–2.6% (W8A8 with exact sums) |
| h1 / h3 | 4% / 5.5% | |
| w2 (172 wide) | 10–14% | 2.2–2.6% |

Per-site error in the full chained run. This is the relative RMS error against float, averaged
over 236 teacher-forced tokens (`compare.py --cal-len 160 --eval 60`; top-1 was 72.9% in this
shorter run):

| site | L0 | L1 | L2 | L3 | L4 |
|---|---|---|---|---|---|
| attn_norm | 2.1% | 18.5% | 22.4% | 24.4% | 27.9% |
| q / k (after RoPE) | 5.4 / 4.0% | 11.4 / 9.1% | 12.3 / 9.9% | 10.6 / 10.3% | 15.4 / 13.3% |
| v | 4.5% | 20.7% | 27.5% | 30.6% | 37.0% |
| att_p | 40.7% | 55.9% | 65.1% | 60.5% | 59.2% |
| att_out | 34.5% | 56.2% | 59.6% | 56.8% | 60.5% |
| x_mid (residual) | 18.2% | 23.2% | 25.8% | 27.0% | 32.2% |
| h1 / h3 | 13.7 / 17.3% | 24.2 / 23.9% | 27.2 / 26.6% | 28.1 / 28.2% | 32.6 / 32.7% |
| w2 | 44.1% | 45.1% | 50.0% | 56.2% | 58.0% |
| x_out (residual) | 20.2% | 23.8% | 25.6% | 28.7% | 35.9% |

The embedding is at 1.3%, final_norm at 32.6% and the **logits at 15.7%**.

- The biggest single jump is layer 0 attention (residual 2% → 18%).
  - att_p's relative error is inflated by the many tiny probabilities: p is stored with unit
    1/255, so small ones round to 0.
  - The storage floor applies the same p rounding and still gets 91.5%.
  - What propagates is the q·K and p·V rounding together.
- After that the residual error grows slowly (about 3 points per layer).
- The logits, whose large entries are what matter for the argmax, end up at 16%.

Reading:
- The remaining gap to the storage floor (75% against 91.5%) is the rounding of combiner
  products: one rounding per 4 MACs, plus each tree level.
- Scores are no longer the main limit: making q·K exact gains 2.5 points.
- The free-running text stays fluent and on-topic (section 4); it just diverges earlier from float.

### 3d. Next precision steps (not implemented; in order of expected gain)

1. **EXPAND reads of activations in every matvec.** This makes products 4× finer. It needs the
   per-row correction already used for scores; for weights that correction is a constant per row,
   folded into the rescale. Cost: none in passes.
2. **16-bit activations (hi/lo bytes).** The storage floor goes from 91.5% to 99.2%.
   - x = 256·hi + lo; W·x = 256·W·hi + W·lo. That is two product passes; the trees combine via a
     palette carry.
   - Cost: about 2× the matvec passes.
3. **Exact nibble-split products** using 255 = 15·17: weights split into multiples of 15 and 17
   so every partial product is an exact register. The extra passes are the price of
   rounding-free MACs.
4. Per-channel activation units (more constant bytes, no extra passes).

---------------------------------------------------------------------------------------------------

## 4. Simulator results (stories260K)

Default configuration, prompt "Once upon a time", greedy, 150 tokens:

```
float32:  Once upon a time, there was a little girl named Lily. She loved to play outside in the
          park. One day, she saw a big, red ball. She wanted to play with it, but it was too high.
          Lily's mom said, "Lily, let's go to the park." Lily was sad and didn't know what to do.
          She said, "I want to play with your ball, but I can't find it."
          Lily was sad and didn't know what to

NV11 sim: Once upon a time, there was a little girl named Lily. She loved to play with her toys
          with her toys and collect them. One day, Lily's mommy gave her a big ball to the garden.
          Lily was so excited to show her toys the box and put it in a bask.
          When they got there, Lily saw a silly box with a picture of a spoon. "Yow, it's so
          pretty!"
          Lily was so
```

Identical for 21 tokens, then a different but coherent story. The exact-scores variant follows
float for 28 tokens: "...She loved to play outside in the sunshine. One day, Lily's mommy took her
to the park to play...".

Reproduce:

```
python3 compare.py --cal-len 200 --eval 80 --gen 150          # about 4 min
python3 compare.py --prescale ...                               # the unmeasured alternatives
python3 compare.py --passes                                     # pass list for one token
python3 optest.py --layer 0 --pos 20                            # per-op errors
python3 fakequant.py [--keep act] [--bits 16]                   # storage floor
```

---------------------------------------------------------------------------------------------------

## 5. (d) VRAM layout and visualisation

stories260K, everything 32 bpp A8R8G8B8 RECT (linear) unless stated:

| region | size | contents |
|---|---|---|
| weights, per layer: [Wq; Wq_sw] 128×64, [Wk; Wk_sw] 64×64, Wv 32×64, Wo 64×64, W1 / W3 172×64, W2 64×256 (padded) | ≈ 56 KB × 5 | E8, 4 weights per texel, a row per texel row |
| per-row constant bytes (rescale), per-key correction bytes | < 8 KB | U8 |
| embedding / classifier (shared) 512×64 | 32 KB | S8 |
| cos / sin, 512 positions × 64 | 64 KB | E8 |
| palettes: rsqrt (per norm site), exp and log (per head window), SiLU (per layer) | ~40 × 1 KB | A8R8G8B8 palette entries |
| KV cache: 5 layers × 512 positions × 32 (k, v) | 160 KB | S8 |
| ping-pong scratch surfaces | 2 × 64 KB | |
| index textures (INDEX8 views of rendered bytes) | small | 1 texel high, so swizzled = linear |
| pushbuffer segments (resident command stream) | ~100–200 KB | |

Total: about 1 MB. For stories15M the weights grow to 15 MB, and everything else stays under 2 MB.

**Visualisation.** The working surfaces can live *inside the scanned-out framebuffer* (the low
8 MB the VGA/VBE mode displays). The screen then shows the computation as it happens, with no
copy. Suggested 800×600 layout, one strip per layer:

- the residual stream: a 16-texel RGBA strip per layer, recoloured with a diverging palette
  through a cheap extra palette pass
- the product images of each matvec flickering through their reduction trees (each tree visibly
  halves in width)
- per head, the attention probabilities as a growing triangle: row `pos` = p over the keys
- the KV cache filling up row by row
- the 512 logits as a bar strip, with the argmax lit

Because data is stored as bytes, it is already an image; no conversion pass is needed except for
colour mapping.

---------------------------------------------------------------------------------------------------

## 6. (e) Command stream for one token, and speed

From `compare.py --passes`, token at position 63, stories260K:

| | passes | pixels |
|---|---|---|
| total | 1813 | 131,035 |
| of which per-head attention | 1320 | |
| with the 8 heads side by side in each draw (one quad, per-head constants from a texture instead of constant colours) | ~660 | 131,035 |

Largest items:

| op | passes | pixels |
|---|---|---|
| w2 product (dot4) | 20 | 20,480 |
| h1 / h3 product | 20 + 20 | 13,760 + 13,760 |
| q product | 20 | 10,240 |
| classifier product | 4 | 8,192 |
| softmax max tree | 240 | 2,520 |
| softmax sum trees | 480 | 5,040 |
| p·V reduce | 240 | 5,040 |

One token, in order (per layer ×5, then the head):

```
attn_norm: x*s, x^2, 6x reduce, normalise(rsqrt palette)              9 passes
q|q_sw, k|k_sw, v:  4 product + 4 reduce + 1 rescale each            ~27
rope q, rope k:  mul, mul, add each                                    6
kv cache write                                                         1
per head (x8, or batched): scores product, 3 reduce, rescale;
   max tree (log2 T), sub, exp palette, sum tree, avg tree, lse, add,
   p palette; pv product, log2 T reduce, rescale                       ~33 per head
wo: 4 product, 4 reduce, rescale                                       9
resid add                                                              1
ffn_norm                                                               9
h1, h3: 4 product + 4 reduce + rescale each                            18
swiglu (SiLU palette x h3)                                             1
w2: 4 product + 6 reduce + rescale                                     11
resid add                                                              1
final norm, classifier (4 product, 4 reduce, rescale), argmax (9 max + 1 equal)
Teensy: wait for the notifier, read 1 dword = next token
```

**Time per token.**

- **Commands streamed from the Teensy.**
  - A draw costs about 40–60 dwords: texture offsets, combiner state, surface offset and a quad
    of 4 vertices × (position + 2 texcoords). That is about 25 µs at 2 M dwords/s.
  - 1813 passes → about 45 ms, ≈ **22 tok/s**.
  - Heads batched (~660 passes) → about 16 ms, ≈ **60 tok/s**.
- **Command stream resident in VRAM.** The DMA pushbuffer is already in VRAM in nv11.py.
  - Each token's stream is identical except for a few position-dependent values: the embedding,
    cos/sin and cache rows, and T (padded to a power of two, so about 10 variants).
  - Pre-build it once and patch about 30 dwords per token, then the Teensy just moves PUT.
  - The card is then bound by its own per-draw setup (unknown; perhaps 1–3 µs) plus fill: 131 K
    pixels at 150–350 Mpix/s is about 0.5 ms.
  - That would be **several hundred tok/s**, to be measured.
- **stories15M:** about 7.6 M pixels per token, so fill dominates: about 25–50 ms, or
  **13–25 tok/s**, with a resident command stream.

---------------------------------------------------------------------------------------------------

## 7. Risks, and what to verify first

1. **Is the ×2/×4 output scale applied before or after the rounding?** The simulator assumes
   before (as the spec formula reads). If it is after, top-1 falls from 75% to 39%.
   - Fallback if it is "after": get gain from the input side instead. EXPAND reads of activations
     give 4× finer products (section 3d.1), and activation units can be made finer.
   - Settle this first (measurement M1).
2. **Render-to-texture hazards.** Almost every pass reads the previous pass's output. The 3D
   pipeline and texture cache must be flushed or invalidated between dependent draws.
   - What does that cost per pass, and which method does it (a NOP + wait-for-idle, a texture
     cache invalidate, a semaphore)?
   - It could dominate the per-pass time.
3. **Texel addressing exactness.** Reductions read texels at offsets of w/2 with NEAREST sampling
   over up to 2048 texels. A texcoord that lands on a texel boundary reads the neighbour.
   - Use texel centres. Check that every pixel reads exactly the intended texel.
4. **Dithering must be off.** Any dither on 32-bpp writes corrupts the low bits.
5. **Paletted lookups from rendered data.**
   - INDEX8 textures are swizzled-only. A 1-texel-high texture is identical in linear and swizzled
     layout, so 1-row index textures work by construction.
   - A rendered 32-bpp surface read as INDEX8 yields its bytes in memory order B, G, R, A (4
     indices per pixel). Palettes and coordinates must follow that order.
   - Larger 2-D index textures need a SWIZZLED render target.
6. **Alpha portion and constant colours.**
   - dot4 relies on the alpha combiner rounding the same way and on stage 1 adding spare0.rgb +
     spare0.a exactly.
   - All constants rely on constant-colour bytes reaching the combiner unchanged.
7. **The general-stage sum beyond ±1.** The simulator clamps the rounded sum to ±255. If the
   hardware wraps instead, the reduction "sum" levels need a different guard.
8. **Calibration coverage.** Units are static. Text unlike the calibration set saturates somewhere.
   Margins exist but were tuned only on TinyStories text.

---------------------------------------------------------------------------------------------------

## 8. Measurements wanted (in priority order)

Each is a 256×256 render like measure.py's: x = column = tex0 value, y = row = tex1 value.

Signed outputs are read with **two renders**, both exact:
- **pos**: the final combiner outputs spare0, which is clamped to [0, 255].
- **neg**: stage 1 RGB = SIGNED_NEGATE(spare0)·ONE (ONE = UNSIGNED_INVERT(ZERO)).

Unless stated, tex0 = (R = x, G = 128, B = 128, A = 255), tex1 = (R = y, G = 128, B = 128,
A = 255), and only R is compared.

| # | name | combiner settings | answers |
|---|---|---|---|
| **M1** | `mod_x2`, `mod_x4`, `mod_half` | stage 0 RGB: A = tex0 UNSIGNED_IDENTITY, B = tex1 UNSIGNED_IDENTITY, AB → spare0, output scale ×2 / ×4 / ×½, no bias; stage 1 passes spare0 (spare0·ONE); final = spare0 | scale before or after the rounding; ×½ rounding mode. **Most important** |
| M1b | `sgn_x2`, `sgn_half` (pos + neg each) | stage 0: A = EXPAND(tex0), B = EXPAND(tex1), AB, scale ×2 or ×½ | the same on negative values (does ×½ round toward −∞, 0 or nearest?) |
| **M2** | `hb_mul` (pos + neg) | stage 0: A = HALF_BIAS_NORMAL(tex0), B = HALF_BIAS_NORMAL(tex1), AB, scale 1 | HALF_BIAS_NORMAL(u) = u − 128 exactly; the activation × activation product |
| M2b | `hb_ex_mul` (pos + neg) | A = HALF_BIAS_NORMAL(tex0), B = EXPAND(tex1) | the activation × weight product actually used |
| **M3** | `sum_abcd` | stage 0: A = tex0, B = tex1, C = tex0, D = CONSTANT_COLOR0 with const0 = (85, 85, 85, 85), AB+CD, scale 1 | one rounding for AB+CD (expect round((xy + 85x)/255), not the sum of two rounds) |
| M3b | `sum_sat` (pos + neg) | stage 0: A = HALF_BIAS(tex0), B = ONE, C = HALF_BIAS(tex1), D = ONE, AB+CD; stage 1: spare0·ONE + HALF·ONE | the clamp of sums beyond ±255 (clamp or wrap); the re-bias pass as used |
| **M4** | `dot4` | tex0 = (x, 128, 128, x), tex1 = (y, 128, 128, y); stage 0 RGB = DOT3(EXPAND(tex0), HALF_BIAS(tex1)) → spare0.rgb; stage 0 alpha = EXPAND(tex0.a)·HALF_BIAS(tex1.a) + HALF·ONE → spare0.a; stage 1 RGB = spare0.rgb·ONE + spare0.a (alpha replicated)·ONE | the whole dot4 pass, including the alpha portion's rounding and the cross-portion add |
| M5 | `const` | stage 0: A = CONSTANT_COLOR0, B = ONE, sweep const0.r = 0…255 (256 pixels, one draw per value or const0 from a texture) | constant colours reach the combiner unchanged |
| **M6** | `blend_add`, `blend_max`, `blend_min`, `blend_revsub` | pass 1 fills the target with y (rows); pass 2 draws x (columns) with BLEND_EQUATION = ADD / MAX / MIN / REVERSE_SUBTRACT, factors ONE, ONE; dither off | saturation and exactness of 8-bit blending (expect min(x+y, 255), max, min, max(y − x, 0)) |
| **M7** | `palette` | INDEX8 texture 256×1 = 0…255; palette entry i = (R = 255 − i, G = i ^ 0x5A, B = (7i) & 255, A = i); render 256×1 | the INDEX8 path and the palette byte order |
| **M7b** | `palette_from_render` | render a 64×1 A8R8G8B8 linear surface with known bytes (e.g. pixel k = (4k, 4k + 1, 4k + 2, 4k + 3)); bind the same VRAM offset as a 256×1 INDEX8 texture with the M7 palette; render 256×1 | rendered data can be read as palette indices, and in which byte order |
| M7c | `palette_2units` | two INDEX8 textures on units 0 and 1 with different palettes (TEX_PALETTE_OFFSET per unit), stage 0 = tex0 + tex1 | one palette per unit, both at once |
| M8 | `b8_target` | modulate into a B8 render target, 256×256 | 8-bit targets (4× fewer bytes per reduction, direct index textures) |
| M9 | `addressing` | tex0 = 2048×1 RECT texture, texel k = (k & 255, k >> 8, 0, 0); draw 2048×1 and 1024×1 (texcoord offset 1024) with NEAREST; output tex0 | every pixel reads exactly its texel at large widths and offsets |
| M10 | timing | (i) 1000 draws of a 4×1 quad, dependent (each reads the previous) and independent; (ii) one 1024×1024 two-texture combiner draw at 32 bpp; (iii) a resident pushbuffer segment replayed 1000 times (JUMP back) | per-draw cost with the flush/wait needed for render-to-texture, fill rate, replay rate: the inputs to the tok/s estimate |
| M11 | `alpha_eq` | ALPHA_FUNC EQUAL with ref 128, alpha = x; colour = constant | the argmax index write |
| M12 | `rgb565` | modulate into an R5G6B5 target | only if 16-bit tricks are tried later |
