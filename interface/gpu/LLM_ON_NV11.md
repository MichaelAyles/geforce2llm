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
| `sim/fakequant.py` | the storage floor: 8-bit storage with exact arithmetic (`--wide` 16-bit groups, `--w4` 4-bit codebook groups) |
| `sim/codebook.py` | 4-bit weights: per-matrix 16-level k-means codebook, INDEX8 nibble-pair palette |
| `minueza/chat_eval.py` | Minueza-32M-Chat in its chat template: calibration, teacher-forced agreement, greedy answers float vs GPU, pass list |
| `minueza/export_pack.py` | the weight pack: the exact bytes of every static texture, the VRAM map, the pass constants (`manifest.json`), the scanout palette |

Model files stay out of git (`sim/.gitignore`). Set `LLM_MODEL_DIR` to a directory containing
the models `model.NETS` names (`--net 260K / 15M / 42M / minueza`):
- `stories260K.bin` + `tok512.bin`, `stories15M.bin`, `stories42M.bin` + `tokenizer.bin`
  (llama2.c, Hugging Face karpathy/tinyllamas)
- `minueza/` = the Hugging Face repo Felladrin/Minueza-32M-Chat (`config.json`,
  `model.safetensors`, `tokenizer.json`, `tokenizer_config.json`). `model.load_hf` reads any
  Llama/Mistral safetensors checkpoint without torch (q/k rows permuted from HF's rotate-half
  RoPE to llama2.c's interleaved pairs; eps and theta from config.json). Its tokenizer needs the
  `tokenizers` package. The float reference matches transformers 5.27 to 1.4e-6 relative on the
  logits, with the same argmax at every position of two chat answers.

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
| Blending ADD / MAX / MIN / REVSUB exact and saturating as modelled; INDEX8 lookups exact; a rendered A8R8G8B8 surface read as INDEX8 gives bytes B, G, R, A per pixel; two units with different palettes at once; 2048-wide RECT addressing exact; ALPHA_FUNC EQUAL exact; a B8 target stores the blue byte | **measured** | `measure_more.py` |
| Render to texture needs **no flush**: 200 dependent passes, each reading the previous one, exact | **measured** | `measure_more.py` chain |
| Per pass: about **93 µs** including Python host submission (less with the command stream resident in VRAM) | **measured** | `measure_more.py` chain |
| Fill rate: **about 63 Mpixel/s** for a 1024×1024 two-texture combiner draw with ADD blend at 32 bpp (spec sheet: 350 Mpix/s; this is memory-bound) | **measured** | `measure_more.py` fill |
| Link: burst writes 2M dwords/s, single reads about 4 µs | measured | `NV11_3D_BRINGUP.md` |

---------------------------------------------------------------------------------------------------

## 1. (a) Model choice

**Recommendation: Felladrin/Minueza-32M-Chat, plan A** (layers and lm_head 8-bit, embedding 4-bit
in VRAM). It fits the 32 MB card with the scanout window and the KV cache. It is the only
candidate whose activations are 8-bit friendly. The simulator puts it at 62% top-1 / 92% top-5
against float32, at about 4 tok/s streamed and 8 tok/s with a resident command stream. If the
host can upload the 312-byte embedding row per token, plan D (all 8-bit) is slightly better
(66% / 92%) and frees 5 MB.

Sizes (bytes = parameters at 8 bits; KV cache at ctx 256 unless stated). 30 MB is free once the
VGA area is reduced to the scanout window: 32 MB minus 1 MB RAMIN, pushbuffer, tables and palettes.

| model | params | 8-bit weights | 4-bit codebook | KV cache | fits as |
|---|---|---|---|---|---|
| stories260K (dim 64, 5 layers, vocab 512) | 0.26 M | 0.26 MB | | 0.16 MB (ctx 512) | 8-bit, ~1 MB in all |
| stories15M (dim 288, 6 layers, 6 heads, hidden 768, vocab 32000, tied) | 15.2 M | 15.2 MB | 7.6 MB | 0.88 MB | 8-bit |
| stories42M (dim 512, 8 layers, hidden 1376, vocab 32000, tied) | 41.7 M | 41.7 MB | 20.9 MB | 2.1 MB (8.4 at ctx 1024) | 4-bit only. Layers 4-bit + embedding 8-bit = 29.1 MB + cache: no room |
| **Minueza-32M-Chat** (dim 312, 10 layers, 12 heads / 4 kv heads (head 26), hidden 1092, vocab 32002, untied) | 32.8 M | 32.8 MB | 16.4 MB | 0.53 MB | plan A 27.8 MB; B 22.8 MB; C 16.4 MB; D 22.8 MB + 10 MB on the host |

The 4-bit format is a per-matrix codebook of 16 k-means levels with per-row scales, stored as
INDEX8 nibble pairs (`sim/codebook.py`, section 2). A 256-entry codebook with 8-bit indices
would be as large as int8, so it saves nothing.

**Measured in the simulator** (bit-exact combiner model; teacher-forced agreement against
float32; greedy = for how many tokens the free-running greedy text equals float's):

| model / storage | storage floor (8-bit act) | top-1 | GPU pick in float top-5 | greedy identical | passes per token (heads batched) | pixels per token | tok/s streamed / resident (section 6) |
|---|---|---|---|---|---|---|---|
| stories260K, 8-bit | 91.5% | **74.7%** | 94.6% | 26 tokens | 1853 (698) | 0.11 M | 15 / ~190 |
| stories15M, 8-bit | 68.2% | 24.2% | 48.7% | 7 tokens | 2099 (1019) | 4.93 M | 5.8 / 12 |
| stories42M, everything 4-bit (20.9 MB) | 29.1% | 12.9% | 25.9% | 9 tokens | ≈2300 (≈1100), estimated | ≈26 M, estimated | 1.9 / 2.4 |
| **Minueza A**: layers + lm_head 8-bit, emb 4-bit | 89.2% | **61.9%** | 92.5% | 7, 5, 0, 0, 0, 4 | 5521 (1671) | 7.46 M | 3.7 / 7.9 |
| Minueza B: layers 8-bit, emb + lm_head 4-bit | 84.2% | 62.5% | 93.1% | 7, 5, 0, 0, 1, 4 | 5522 (1672) | 10.58 M | 3.1 / 5.7 |
| Minueza C: everything 4-bit (16.4 MB) | 75.4% | 53.8% | 87.5% | 9, 3, 0, 0, 0, 0 | 5592 (1742) | 14.58 M | 2.5 / 4.2 |
| Minueza D: all 8-bit, embedding row uploaded by the host | 92.5% | **66.2%** | 91.9% | 4, 1, 0, 0, 7, 4 | 5520 (1670) | 7.46 M | 3.7 / 7.9 |
| Minueza E: layers + embedding 8-bit, lm_head 4-bit (27.8 MB) | 84.6% | 65.0% | 89.4% | 4, 1, 0, 0, 7, 4 | ≈5522 (1672) | ≈10.6 M | 3.1 / 5.7 |

Minueza numbers: 160 answer tokens to 4 questions (standard error about 4 points). Greedy counts
are for the six questions of section 4c. TinyStories numbers: 236–316 story tokens.

- **Why not stories15M / 42M.**
  - Their 8-bit storage floor is already low: 68% and 31%. The activations have outlier
    channels, so a static 8-bit unit wastes most of its range.
  - In the combiners this compounds into saturated partial sums.
  - Both need 16-bit activations (floor 97% / 98.5%, section 3e). That is roughly 2–3× the passes
    and is not built yet.
  - 42M additionally only fits at 4 bits, and its floor at 4 bits with 16-bit activations is 84%.
- **Why Minueza.**
  - Its activations are well behaved (8-bit floor 92.5%).
  - It answers questions, which is the demo the user wants.
  - It fits, and its pixel count gives single-digit tok/s at the measured fill rate.
  - Its float32 answers are those of a 32M-parameter model (section 4c): fluent and
    sometimes right ("Paris"), often confused.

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
| q, k with RoPE | 4 route + 2 mul + 1 add | q_sw (q_sw[2i] = −q[2i+1], q_sw[2i+1] = q[2i]) by channel routing: the pair sits in R,G (or B,A) of one pixel, and each output channel is DOT3(HALF_BIAS_NEGATE or NORMAL(q), an UNSIGNED constant selecting the source channel) written colour-masked (`rope_swizzle`; earlier: a stacked `[Wq; Wq_sw]` matvec, which stored q's weights twice). Then q·cos + q_sw·sin with cos/sin as E8 tables (texcoord row = position) |
| 1/√head | 0 | folded into Wq |
| KV cache write | 2 | render q's/k's 32 values into row `pos` of the cache surfaces (plus the key-correction byte) |
| softmax max | log2(T) MAX-blend passes | per head |
| d = m − s | 1 | HALF_BIAS(m)·ONE − HALF_BIAS(s)·ONE: exact, U8 ≥ 0 |
| exp | 0 extra | d read as INDEX8 through an exp palette: `e = round(255·exp(−d·unit))` |
| log Σexp | 2 trees + 2 palettes + MAX blend | an exact (saturating) sum tree and an all-average tree, each mapped through a log palette (the average one corrected to a lower bound); a MAX blend keeps the right one |
| p | 1 add + palette | p = exp(−(d + lse)) through the exp palette, U8 |
| residual add | 1 | `(ya·ca + yb·cb)·gain/255`, ca and cb constant colours: rescales both inputs into the residual unit |
| SwiGLU | 1 | h1 read as INDEX8 through a SiLU palette (E8 output), times h3 |
| classifier | matvec | wcls is shared with the embedding (260K / 15M / 42M); Minueza has a separate lm_head. 32000 rows exceed the 2048-line texture limit: tiles |
| argmax | log2 MAX blends + 1 | 512 logits: one row. 32000 logits: a 2-D surface (8000 RGBA texels = 80 × 100), MAX blends halve the width, then the height, then 2 channel-fold passes: 16 small passes. Then one pass writes the token index (two bytes) where `logit == max` (ALPHA_FUNC EQUAL, measured exact); the Teensy reads that one dword |
| embedding, 4-bit (Minueza plan A) | 1 | INDEX8 nibble pairs, the same texture on both units at texcoords ×2 + 0 / + 1, unit 0's palette → (R, G), unit 1's → (B, A); AB + CD with two constant colours (r, r, 0, 0) and (0, 0, r, r), r = the token's row-scale byte (set by the Teensy) |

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

### 3d. Next precision steps, as first proposed (see 3e for what came of them)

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

### 3e. What the bigger models showed (all in the simulator, December 2026)

**Storage floor first** (`fakequant.py`: float arithmetic, every stored tensor rounded; teacher-
forced top-1 against float32). This is the ceiling for any combiner scheme with that storage:

| model | 8-bit act, 8-bit weights | 4-bit codebook weights | 16-bit residual only | 16-bit act, 8-bit weights | 16-bit act, 4-bit weights |
|---|---|---|---|---|---|
| stories260K | 91.5% | | | 99.2% | |
| stories15M | 68.2% | 52.1% (all) | 75.8% | 97.0% | 72.5% |
| stories42M | **31.1%** | 29.1% (all) | 67.9% | 98.5% | 83.7% |
| **Minueza-32M-Chat** | **92.5%** | 89.2% (emb), 84.2% (emb + lm_head), 75.4% (all) | | | |

The TinyStories models get *worse* with size at 8-bit activations: their activations have
outlier channels (`|w x|` top/median 20–200 in 15M) that a static per-tensor unit can't cover.
Minueza has none (top/median 1.7–7), which is why it is the model to run.

**Fixes found by tracing one matvec stage by stage** (Minueza L0.q on exactly quantised
input: exact W8A8 1.3%, simulated 31%):

| fix | what was wrong | effect |
|---|---|---|
| **measured tree offset** (`bias_cal`, `GPUModel.calibrate`) | the rescale removed the *predicted* rounding offset of the reduction tree (+0.25 per average level, doubled by each later sum level: 3.5 steps); the real one was 2.33 (it depends on how often sums are odd). Every output was shifted by ~2 output steps | L0.q 31% → 14%, L1.q 7% → 3%, L0.v 18% → 10% |
| **snapped row units** (`snap_rows`) | the per-row rescale byte was rounded: typical bytes 18–30, a 2–3% scale error per row | free; the row unit is chosen so the byte is an exact integer |
| odd-width trees (`odd_tree`) | widths 72 / 78 / 192 / 273 were padded to powers of two (up to 1.8× more product pixels) | fewer pixels, same result (260K 74.7%) |
| RoPE partner by channel routing (`rope_swizzle`) | [Wq; Wq_sw] stored q's weights twice | 4 tiny DOT3 passes instead: −1.3 MB for Minueza, −10% matvec pixels |
| tried, not adopted: two-range RMSNorm (`rms_dual`) | a second high-gain sum-of-squares tree and palette, MAX-blended | no gain on 260K; worse on 15M, whose problem is the 8-bit residual unit, not the sum's resolution |
| tried: tree `headroom`, `clip` 1e-3, smoothing α 0.5 | | headroom: worse (forces all-average trees); clip 1e-3 + α 0.5: slightly better on Minueza, used there |

**The design's proposed next steps, re-examined:**

1. *EXPAND reads of activations*: **no gain for matvecs.** The dot4 pixel's gain is limited by
   saturation, not by product resolution: at gain 1 the calibration's largest pixel sums are
   130–230 (> 127), which is why most matrices already run half-range. Doubling the activation
   register (2y + 1) doubles every pixel sum, so the gain must halve again and the output step
   is unchanged. (It helps q·K only because both operands are small there.) Not implemented.
2. *16-bit activations*: the floors above say this is the one that matters for 15M/42M (68 →
   97%, 31 → 98.5%). It needs every stored tensor as hi/lo bytes *and* the tree partial sums
   wide, with carries through palettes: about 2× product passes and 3–4× tree and elementwise
   passes. Not implemented in the simulator yet; it is the work item if a TinyStories model is
   wanted. Minueza doesn't need it.
3. *Nibble-split exact products*: the trace shows product rounding is not the limit (pixel
   error 0.4 steps rms; the exact tree on rounded pixels adds 0.23); the tree offset and the
   rescale were. Not implemented.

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
python3 compare.py --net 15M --cal-len 120 --eval 60 --alpha 0.5 --clip 1e-3 --passes   # ~40 min
python3 fakequant.py --net 42M --wide=resid,act --w4=layers,cls,emb                   # floors
# Minueza (needs the `tokenizers` package; about 1 s per simulated token):
python3 ../minueza/chat_eval.py --w4=emb --cal-len 60 --eval 40 --answer 48 --alpha 0.5 --opt clip=1e-3
python3 ../minueza/chat_eval.py --floor --w4=emb                                      # its storage floor
python3 ../minueza/export_pack.py --out DIR --w4 emb --check                          # the weight pack
```

### 4b. stories15M

Simulated with the 15M checkpoint and its 32000-token tokenizer (`compare.py --net 15M
--cal-len 120 --eval 60 --alpha 0.5 --clip 1e-3`; 236 teacher-forced tokens): **24.2% top-1,
48.7% in float top-5**, greedy identical for 7 tokens:

```
float32:  Once upon a time, there was a little girl named Lily. She loved to play outside in the
          sunshine. One day, she saw a big, red ball in the sky. It was the sun! She thought it
          was so pretty. Lily wanted to play with the ball, but it was too high up in the sky. ...
NV11 sim: Once upon a time, there were two little ones, an ordinary little girl,.
          ' really daddy must have a mine mine mine. I' have a lonel and a looks like you,"
          bees. ordinary, an shy one.But I'll look here and find!" ...
```

The per-site errors pass 100% by layer 2: the residual stream's outlier channels set its
8-bit unit, and the partial sums saturate on text unlike the calibration set. The storage floor
itself is only 68% (section 3e), so 15M needs 16-bit activations before it is worth
simulating further.

### 4b'. stories42M, everything 4-bit

`compare.py --net 42M --cal-len 60 --eval 30 --gen 60 --alpha 0.5 --clip 1e-3 --opt
"w4=('layers','cls','emb')"`. This is a shorter run than the others (116 teacher-forced
tokens, calibration on 6 × 60) because one simulated 42M token takes several seconds.

Result: **12.9% top-1, 25.9% in float top-5**, greedy identical for 9 tokens ("Once upon a time,
there was a" … then "a wise owl.cely. When and down itself with the leaves …"). The embedding
alone is at 16% error (4-bit), and the residual stream passes 100% by the last layer. As with
15M, the storage floor (29% at 4 bits) rules it out until activations are 16-bit.

### 4c. Minueza-32M-Chat (the model for the card)

`minueza/chat_eval.py` (calibration on 12 chat answers, 160 teacher-forced answer tokens to 4
other questions, then greedy answers to six questions, stopping at `<|im_end|>`). Plan A,
α 0.5, clip 1e-3: **61.9% top-1, 92.5% top-5**. Its float32 answers are those of a 32M model:

| question | float32 | NV11 sim (plan A) |
|---|---|---|
| What is the capital of France? | The capital of France is Paris, which is the capital of France. The capital of France is Paris, which is also the capital of France. | The capital of France is Paris, France, with its capital, and the French Republic. |
| What colour is the sky? | The sky is the sky's color, and the sky is the sky's color. … | The sky is the sky of the sky, which is the sky's sky and the sky is the sky's highest. It is the only way to see the sky from the day to day. |
| How many legs does a dog have? | A dog has a 10-ounce length of 12 feet and a 10-ounce length of 12 feet. … | The dog has a 10-foot-wide tail (2.5 m) on the back of the dog's back, … |
| What is 2 + 2? | The main difference between the two is that 2 + 2 is the difference between the two. … | To find the number of people who have had a significant impact on the world of life, we need to consider the following steps: … |
| Who wrote Romeo and Juliet? | The play "The Last of the Rings" was written by Juliet and Juliet, who wrote Romeo and Juliet. … | Austin and Julietz, Juliet and Juliet, were a group of Italian and Italian princesses … |
| What is a GPU? | A GPU is a type of machine learning algorithm that uses a combination of two main types of machine learning algorithms … | A GPU is a subset of GPU architecture that is used to performers and performers in a single or larger GPU environment. … |

The answers are identical for 7, 5, 0, 0, 0 and 4 tokens. On the two questions the float
model answers correctly, the simulated GPU gets "Paris" and "A GPU is a" right too.

The other storage plans (section 1 table):
- **Plan D** (all 8-bit, embedding row from the host): 66.2% / 91.9%. The embedding error drops
  from 9.9% (4-bit) to 1.1%.
- **Plan E** (8-bit embedding in VRAM, 4-bit lm_head): 65.0% / 89.4%.
- **Plan B** (4-bit embedding and lm_head): 62.5% / 93.1%.
- **Plan C** (all 4-bit): 53.8% / 87.5%.

A, B, D and E are within about one standard error of each other. C is clearly worse.

Plan D's answers, for comparison:
- Paris: "The capital of France, the French Republic, is the capital of the United States. …
  The mainland of France is Paris, France".
- Romeo and Juliet: identical to float for 7 tokens.
- GPU: "A GPU is a subset of a distributed system that can be used to perform a specific task …".

Where the remaining gap to the storage floor (62–66% against 89–92%) comes from:
- Layer 0 attention: q_rope 22%, att_out 30%.
- Then a steady 2–4 points of residual error per layer, reaching 45% at x_out of layer 9 and
  22–25% on the logits.
- The levers are the attention path (scores and p·V rounding), 16-bit residuals (cheaper than
  all 16-bit activations: the residual add and the norm input only), and the planner's clip.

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

Total: about 1 MB.

### 5b. Minueza-32M-Chat: the 32 MB map, with the raw scanout window

Written by `minueza/export_pack.py` (plan A: layers and lm_head 8-bit E8, embedding 4-bit
INDEX8; ctx 256), which also writes the exact bytes (`vram_static.bin`, everything from 0x4B000
to the pushbuffer) and `manifest.json` (every region, every texture's blocks, and every pass
constant: gain, reduction schedule, rescale gain, re-bias, units). `--check` reads every 8-bit
matrix back out of the image bit-exactly.

**No visualisation passes.** The CRTC scans out VRAM directly: 640×480, 8 bpp palettised, start
address 0, pitch 640 bytes. Everything the GPU works on is laid out at **one pitch, 640 bytes
(160 A8R8G8B8 texels)**, so each tensor shows up as a rectangle of its real shape, and a 32-bit
texel appears as 4 one-byte pixels. The live working set is the first 480 lines, which is the
screen at start address 0. The KV cache comes next and the weights after it, so panning the
start address down shows them in that order.

| VRAM offset | size | lines at pitch 640 | contents |
|---|---|---|---|
| **0x0000000** | 30 KB | 0–47 | **window: activation vectors**, one per line (x, xs, h, q, q_sw, k, k_sw, v, att_out, wo, h1, h3, swiglu, w2 …; 312 B each, the 1092-B FFN vectors take 2 lines) |
| 0x0007800 | 171 KB | 48–320 | **window: scratch A \| B**, side by side (A at x 0, B at x 320), each 312 B × 273 lines: the largest layer product image (h1/h3: 1092 rows = 273 RGBA pixel rows × 78 texels). w2's 78 × 273-texel image is two 137-texel halves stacked. lm_head runs in tiles of 1092 rows through the same surfaces. Every reduction visibly halves the width |
| 0x0032280 | 12.5 KB | 321–340 | **window: attention**: scores, d, e, p, 12 heads × 256 bytes each, 2 heads per line |
| 0x0035480 | 32 KB | 341–391 | **window: logits**, 32002 bytes = 160 × 51 texels |
| 0x003D400 | 55 KB | 392–479 | window: spare (argmax tree, norm sums, softmax trees) |
| 0x004B000 | 650 KB | 480–1503 | **KV cache**: each layer's K and V is a 104-byte × 256-position strip (row = position), 6 strips side by side, 4 bands of 256 lines (K0 V0 K1 V1 …), then the per-key correction bytes. Pan to line 480 to watch it fill row by row |
| 0x00ED800 | 13.0 MB | | **layers 0–9**: q 312×312 (156 lines: 2 row blocks of 312 B per line), k, v 104×312 (52 lines), wo 312×312, w1, w3 1092×312 (546 lines), w2 312×1092 as two 546-B column segments (312 lines each). E8, 4 weights per texel |
| 0x0DF0C00 | 9.8 MB | | **lm_head** 32002×312 E8: 8 tiles of ≤ 2048 lines (RECT limit), 2 rows per line |
| 0x17B4F00 | 5.0 MB | | **embedding** 32002×312 at 4 bits: INDEX8 nibble pairs, swizzled 2048×2048 + 2048×512, 13 rows of 156 B per texture line |
| 0x1CB4F00 | 33 KB | | embedding palettes (unit 0 → R, G; unit 1 → B, A) and the 32002 per-token row-scale bytes |
| 0x1CBD500 | 77 KB | | per-row rescale bytes of the 71 matrices (4 rows per texel, read transposed by texcoords) |
| 0x1CD0700 | 156 KB | | cos / sin tables, E8, 256 positions × 312 |
| 0x1CF7700 | 1.1 MB | | **palettes**, 1 KB each (1113): rsqrt per norm (21), SiLU per layer (10), exp and log-sum-exp per head window and tree depth (the lse ones dominate and could be shared) |
| 0x1E0E000 | 256 KB | | DMA pushbuffer |
| 0x1E4E000 | 4 KB | | notifier |
| 0x1E4F000 | 0.69 MB | | free |
| 0x1F00000 | 1 MB | | RAMIN (PRAMIN window; nv11.py keeps 1 MB clear, nouveau needs 512 KB) |

- **Changes from nv11.py's layout:**
  - The 8 MB VGA area at the bottom becomes the scanout window itself.
  - PUSH_VRAM, RT_VRAM, TEX_VRAM, PALETTE_VRAM and SCRATCH_VRAM move up to just under RAMIN.
  - Nothing else needs a fixed address.
- **Total:** 30.3 MB used of 31 MB (32 MB minus RAMIN), 0.69 MB free.
- **The 8-bit embedding (10 MB) does not fit** next to an 8-bit lm_head. To keep it 8-bit (plan D in section 1), the host uploads the token's row: 312 bytes, 78 dwords per token. That frees 5 MB.
- **Larger screens:** at 1024×768 (pitch 1024) the window holds the whole KV cache as well. The cache becomes 9 strips per line, 3 bands of 256 lines: 768 lines. That suits the converter if it accepts the mode.

**Scanout palette** (`scanout_palette_dac.bin`, 256 × 6-bit RGB for the VGA DAC):
- Byte 128 (S8 zero) is black.
- u > 128 runs dark red → orange → yellow → white; u < 128 runs dark blue → cyan → white.
- Brightness ∝ √(|u − 128| / 128), so small values still show.
- E8 weights read the same way: 127 / 128 are ∓1 / 255, near-black.
- U8 tensors (p, exp, x²) light up only the warm half.
- Activations look like dim noise with bright outlier columns. Weight matrices show their row-scale structure. The KV cache grows a band per token.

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

**Time per token** (measured inputs: about 93 µs per pass with Python host submission, and
63 Mpixel/s fill for a two-texture combiner draw with ADD blend at 32 bpp; `measure_more.py`):

`t ≈ passes × t_pass + pixels / 63 M`.

Counts are from the simulator's pass log, one token at position 63, current scheme. Heads
batched means the per-head attention passes draw all heads in one quad (per-head constants
from a texture). The resident column assumes 5 µs per pass, which is a guess until M14.

| model (storage) | passes / with heads batched | pixels | fill time | streamed, 93 µs/pass, batched | resident, 5 µs/pass, batched |
|---|---|---|---|---|---|
| stories260K | 1853 / 698 | 0.11 M | 1.8 ms | 67 ms → **15 tok/s** | 5 ms → ~190 tok/s |
| stories15M (8-bit) | 2099 / 1019 | 4.93 M | 78 ms | 173 ms → **5.8 tok/s** | 83 ms → 12 tok/s |
| **Minueza-32M (plan A: 8-bit, emb 4-bit)** | 5521 / 1671 | 7.46 M | 118 ms | 273 ms → **3.7 tok/s** | 127 ms → **7.9 tok/s** |
| Minueza C (all 4-bit) | 5592 / 1742 | 14.58 M | 231 ms | 393 ms → 2.5 tok/s | 240 ms → 4.2 tok/s |
| stories42M (all 4-bit), estimated: products MACs/2 + trees MACs/8 | ≈2300 / ≈1100 | ≈26 M | 413 ms | 515 ms → 1.9 tok/s | 418 ms → 2.4 tok/s |

- Fill dominates once the stream is resident. Matvec product passes are about 70% of the
  pixels, and Minueza's lm_head alone is 2.5 M of the 7.5 M (one pixel per 4 MACs).
- Unbatched Minueza is 5521 passes: 0.51 s at 93 µs, so batching the 12 heads matters as much
  as making the stream resident.
- **Smaller targets.** None of the product, reduction, rescale or elementwise passes blends.
  The measured 63 Mpix/s included a read-modify-write blend, so plain writes may be faster (M13).
  B8 targets (measured: they store the blue byte) would make single-value surfaces 1 byte per
  pixel instead of 4. That suits:
  - the score / softmax / argmax rows
  - the norm sums
  - the 4 colour-masked product passes, if each writes its own B8 surface: same pixels, ¼ of the
    bytes, but the trees then run on 1-value pixels
  If memory-bound, that is up to 2–4× on the product passes. M13 decides.
- **The Teensy's part per token:** read one dword (the token id). For plan A, also set one
  constant colour (the embedding row scale) and the embedding texcoords. For plan D (8-bit
  embedding from the host), also upload 78 dwords (the S8 row): about 40 µs.

---------------------------------------------------------------------------------------------------

## 7. Risks, and what to verify first

1. ~~Is the ×2/×4 output scale applied before or after the rounding?~~ **Settled (M1): before**,
   as the simulator assumed.
2. ~~Render-to-texture hazards.~~ **Settled (M10 chain): no flush needed** (200 dependent passes
   exact).
3. **Texel addressing exactness.** (2048-wide RECT measured exact, M9; transposed and ×2
   texcoords still to check, M17/M19.) Reductions read texels at offsets of w/2 with NEAREST sampling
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

**Still needed for Minueza / the bigger models** (M6, M7, M7b, M7c, M8, M9, M10 chain and fill, and M11
are now measured by `measure_more.py`):

| # | what | why |
|---|---|---|
| **M13** | fill rate **without blending** and into a **B8** target (1024×1024, two textures) | the 63 Mpix/s figure is 32 bpp with an ADD blend (read-modify-write). Product and reduction passes don't blend. If they run 2–4× faster, tok/s scales almost linearly (section 6) |
| **M14** | per-pass cost with the command stream **resident** (a pushbuffer segment replayed with JUMP, 1000 tiny dependent draws) | Minueza has 4000–5000 passes per token: at 93 µs that's 0.4 s; at 5 µs it's 25 ms |
| M15 | `dot4` (M4) and colour-masked writes: four masked passes into one A8R8G8B8 pixel | the matvec product pass, unmeasured as a whole |
| M16 | channel routing: DOT3(HALF_BIAS_NEGATE(tex), const (0, 255, 0)) written to R only; alpha portion from the BLUE input | the RoPE partner without stored q_sw rows (`rope_swizzle`) |
| M17 | INDEX8 **swizzled 2048×2048**: the swizzle bit order, and texcoords ×2 with offsets 0 / 1 on two units with different palettes | the 4-bit embedding (and any 4-bit matrix) |
| M18 | AB+CD with two constant colours that differ per channel ((r, r, 0, 0) and (0, 0, r, r)) | the embedding row-scale pass |
| M19 | a texture read with **transposed texcoords** (u follows screen y), NEAREST, 2048 texels | rescale bytes stored as rows but read per pixel row |
| M3b | `sum_sat`: general-stage sums beyond ±255 | every "sum" level of the trees assumes a clamp |

---------------------------------------------------------------------------------------------------

## 9. Minueza-32M-Chat on the card (December 2026)

Plan D runs on the GeForce2 MX: `exec/compiler_mz.py` (passes), `exec/mz_calib.py` (calibration, current
`sim/gpu_model.py`), `exec/verify_mz.py` (SimCard vs gpu_model, bit for bit), `exec/test_emit_mz.py` (the pieced
resident stream through a fake NV11), `exec/run_mz.py` (card: `--check`, `--bisect POS`, tok/s), `host/mz_loop.py`
(the always-on chat loop). Card token ids equal SimCard's, which equal gpu_model's; about 100 ms a token resident
(~10 tok/s). The working set is at VRAM 0 with pitch 640 (scan out at start 0); everything not written is 128.
The RMSNorm sum of squares in the simulator is now pixel-structured (`norm_px`), the only order the card can do at
width 78. Measured: a RECT texture must be under 2048 rows high (lm_head tiles of 2044 rows).

## 10. Our 12M Q&A model, the 1600x1200 view, sampling, the memory-map overlay (December 2026)

**Model.** `--model q12` in `exec/verify_mz.py`, `exec/run_mz.py` and `host/mz_loop.py` runs the Q&A model
trained in `train/` (dim 384, 6 layers, 6 heads of 64, hidden 1024, vocab 4096) through the same compiler as
Minueza (`exec/compiler_mz.py`, plan D, current simulator), calibrated by `exec/mz_calib.py` (`net="q12"`,
ctx 256 instead of the trained 512: answers are short, and the KV cache then fits the screen). Tokenizer:
`sim/model.py` `ChatTokenizer`: BOS `<|user|>` question `<|assistant|>`, stop at EOS 2; byte fallback at ids
5..260; the encoder works per codepoint like run.c (equal to sentencepiece on every question used).
SimCard = gpu_model bit for bit (18 positions, 1818 sites).
Calibration: BOS is an attention sink (from layer 2 on its residual stream is ~7x any other token's), so q12 is
calibrated with position 0 left out of the activation ranges (`skip_bos`; BOS saturates) and no smoothing
(alpha 0: the model was trained with fake quantisation of the unsmoothed tensors): teacher-forced top-1 against
float 65/80 (48/80 with BOS in the ranges), greedy answers identical to float 6/10 (8-bit storage alone: 8/10).

**Layout for a 1600x1200x8 screen (VBE 145h).** The working set is at VRAM 0 with a row stride (pitch) of
**1664** and 1600 bytes of each row used: pitch 1600 = 12.5 x 128 would start every odd row 64 bytes off the
128-byte TEX_OFFSET alignment, and per-row texture offsets (softmax rows, vectors read as INDEX8) would be refused.
The CRTC scans out with pitch 1664 (CR13/CR19/CR42 = 208), so screen line y is working-set row y. q12 uses
1182 rows, padded to 1200 so that every unwritten byte on screen is 128 (black): vectors (rows 0-8), softmax rows
and trees (9-26), logits (27-29) and logits + noise (30-32), the product zone (33-416, lm_head in 1536-row tiles),
the K caches (6 x 64 rows of 1536 bytes), the V caches (6 side by side, 256 x 384). `MzCompiler(pitch, width,
tile, za_rows, screen_rows)`; `build(net, wide=True)` puts Minueza in the same layout (1041 rows; its weights
leave no room to pad, so the bottom of the screen shows the start of its constants); `Compiler(gm, cfg,
pitch)` does it for stories260K (bit-exact at 640 and 1664).

**Sampling on the card (Gumbel-max).** With a temperature T > 0 one pass computes logits_s = (logit x ca +
noise x cb) / 255 over the 2-D logits image, ca = 128 (the logits at half scale, so the sum does not saturate at
the top), cb / ca = T / (12 u) where u is the logits' unit and the noise table holds Gumbel samples at 12 a unit
(S8). The existing argmax then picks argmax(logit / T + g), a sample from softmax(logit / T). The noise table is
resident (logits-image size + 2048 x 128 bytes); each token reads a window starting 128 k bytes in, k chosen by the
host (a Slot, patched like the cache position). Still one dword read back a token. Precision: the logits are
8-bit (q12: u = 0.19 nats a step), and halving them leaves 0.39 nats a step, so at T = 0.7 the sampled
distribution is a quantised version of softmax(logit / T). Reading the 4 KB of logits back instead would cost
1024 single-dword reads a token (each a USB round trip), more than the token itself. T = 0 (no noise pass) is
the bit-exact greedy path.

**Overlay.** `MzCompiler.layout_map()` lists every region of the scanout window (name, VRAM address, screen
x/y/w/h, description, group); mz_loop posts it to the capture server (`POST /layout`), whose page draws it as
an SVG over the video (toggle "memory map", hover for address and description). Screen to capture: measured
from a test pattern (lastcall/align_1600c.png): the HDMI converter does not letterbox 1600x1200 into 1920x1080
but scales rows by 0.8996 (all 1200 visible) and columns by 1.2271 (screen columns above ~1564 are cropped):
capture_x = 1.2271 x + 0.2, capture_y = 0.8996 y + 0.4. The SVG's viewBox is the capture frame with the video's
contain fit, so the boxes stay registered when the window resizes.
