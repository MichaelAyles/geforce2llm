# The jump trick: data-dependent control flow on the NV11 with no host

Question: can the GeForce2 MX branch on a value it computed itself? The idea is to render a pixel into the
pushbuffer's own memory, so that its 32 bits are a pushbuffer command (an NV04-style `JUMP`,
`0x20000000 | offset`), and then have the ring JUMP to that pixel. The DMA pusher fetches and runs the command the
GPU just computed. If that works, the computed value selects the next block of commands.

Probe: `gpu/jump_trick.py` (bridge firmware, POSTed card). It uses a 4 MB push ctxdma (`extend_push_dma`
before `bring_up`). The rendered words go to 0x900000 and up, and the resident blocks follow them. Every test
initialises the target word to a *trap*: a JUMP to a block that sets REF to 0xBAD. The computed word jumps to a
block that sets REF to 0x600D, so a stale fetch can always be told apart from the computed one. Raw output:
the 2026-12-07 "jump trick" entry of the engineering log.

## Results (measured 2026-12-07)

| question | answer |
|---|---|
| Does PFIFO see a word the 3D engine rendered into the push area? | **Yes.** A 1×1 A8R8G8B8 render target at the word's address with the combiners outputting const0 writes the exact 32 bits: `0x20110000` read back from VRAM, and the JUMP through it was taken. |
| Prefetch / caching: the pusher fetched the word once, then the GPU rewrote it. Is the second JUMP stale? | **Not stale** (4/4). A JUMP restarts the fetch at its target. No cached copy survives, at least when idle passes between the two fetches. |
| Barrier between the render and the JUMP, in one kick with no host | **none: 0/8 work. REF_CNT alone: 0/8. NOPs alone (32, 128, 512): 0/8. REF_CNT followed by ≥ 96 NOP entries: 16/16; 95 or fewer: 0/16.** |
| Does a computed JUMP target work? | **Yes**, including a real data-dependent loop (below). |
| Branches per second | **~55,000–70,000 branches/s** (14–18 us each): a chain of 1000 resident blocks, each rendering the JUMP to the next and jumping through it. |

### Why the barrier looks like that
The DMA pusher parses commands into CACHE1 ahead of the puller. A JUMP is executed when the *pusher* parses it,
not when the puller reaches it. The pusher therefore jumps, and fetches the target word, microseconds after the
draw is queued, long before the pixel is written. REF_CNT (method 0x50) makes the *puller* wait for the engine to
go idle, but the pusher runs on. NOPs alone give the puller nothing to wait on, and it drains them as fast as
they come. What works is REF_CNT **plus enough NOP entries behind it to fill CACHE1**. The pusher then stalls on a
full cache until the puller has finished the REF_CNT wait (draw done, pixel in VRAM), so it can't parse the JUMP
before then. The sharp step between 95 and 96 NOPs fits a 128-entry CACHE1 with the draw's ~32 method entries
still queued in front of the REF_CNT. The safe padding is therefore context dependent: **REF_CNT followed by
127 NOP entries always fills the cache**. It costs 1 + 1 + 1 + 127 = 130 dwords with one non-increasing NOP method
(`0x40000000 | 127<<18 | 0x100` followed by 127 zeros), and the non-increasing form behaves exactly like 127
separate NOPs.

### A loop the card runs by itself
`t_loop`: a counter in a 16×1 A8R8G8B8 surface. The loop body has three render passes:
1. `D = C + 1/255`.
2. `C = D`. These two passes need only rebind+REF between them: the texture-cache rule from gpu/exec.
3. A 1×1 render into the push area of an **INDEX8 lookup of the counter's blue byte through a palette that is a
   jump table**: entry i = `JUMP body` for i < K, `JUMP exit` for i = K.

Then come REF_CNT + 127 NOPs and a JUMP to that word. The host kicks once and waits.

| K | result | counter | time (incl. host poll) | rate |
|---|---|---|---|---|
| 10 | exited by itself | 0x0A in every byte | 1.0 ms | (dominated by the poll) |
| 200 | exited by itself | 0xC8 in every byte | 5.6 ms | **~35,500 iterations/s** (3 passes + 1 branch each, 420 dwords a body) |

With all three barriers NOP-padded, the body is 676 dwords and runs at ~16,000 iterations/s. Only the barrier
in front of the JUMP needs the padding.

## Verdict
Positive, with a catch: the NV11 can do data-dependent control flow with no host. The palette is the branch
instruction, mapping a computed 8-bit value to a 32-bit command. The pusher fetches what the 3D engine wrote,
with no stale prefetch after a JUMP. The price is a full drain per branch: REF_CNT plus a CACHE1-filling run of
NOPs, ~17 us, so **~60k branches/s**. That is too slow for per-pixel or per-instruction control flow, and as
expected far too slow for a Doom port built from it (a single 35 Hz frame would allow ~1,700 branches). It is
plenty for coarse control: loops with a computed trip count, early exit of an iterative computation, or
choosing between resident command streams (for example, the LLM executor's per-token Tp variant or end-of-sequence
handling) without a host round trip. The 8-bit index also limits a single branch to a 256-way choice. Wider
choices need two levels.

Not measured: whether a word written while the pusher is fetching the *same* 32-byte line could be missed. Every
test here JUMPs to the word, which forces a new fetch. Rendering a method header or data (rather than a JUMP)
into the linear stream ahead of GET would depend on the prefetch distance, so it is untested and best avoided.
