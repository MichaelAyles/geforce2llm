# A small Q&A model for the GeForce2 MX

Scripts that train a llama2.c-architecture chat model sized for the NV11 scheme in
`../LLM_ON_NV11.md`: 8-bit weights and activations, every parameter a pixel drawn per token.
Data, checkpoints and exported models live outside the repository (default
`$TRAIN_DATA` = `/tmp/claude-1000/s/175030371435/scratchpad/train/data`; in that run the
scratchpad's `train/{venv,data,out}` were symlinks to `~/.cache/geforce2llm-train/`, because
`/tmp` is RAM-backed tmpfs).

| file | what it does |
|---|---|
| `facts_more.py` | more facts for the 28M model: capitals and continents of 140 countries, opposites, legs/wings/arms, animal, thing and people descriptions, more science, 45 k generated arithmetic questions with exact answers |
| `compare.py` | greedy answers of several checkpoints side by side (float and 8-bit), on `QUESTIONS` and `QUESTIONS_EXTRA` |
| `facts.py` | hand-written and generated short Q&A: capitals, colours, legs, sounds, science, tech, arithmetic, greetings, and the model's own identity ("What are you running on?") |
| `build_data.py` | `vocab`: sentencepiece BPE + llama2.c `tok4096.bin`; `pretrain`: token streams; `sft`: chat set with loss mask |
| `model.py` | llama2.c Transformer (same maths as run.c), optional 8-bit fake quantisation (QAT), legacy v0 `.bin` export (the format `../sim/model.py` and run.c read) |
| `train.py` | pretraining / fine-tuning loop (memmapped random windows, AdamW, cosine LR, bf16, torch.compile, checkpoint + export at every eval) |
| `questions.py` | the fixed evaluation questions and the prompt format |
| `sample.py` | held-out losses and greedy answers in float and 8-bit fake-quant, plus a logits check of the exported `.bin` through `../sim/model.py` |

## Recipe

```
python -m venv / uv venv (Python 3.12), torch 2.11 cu128, numpy sentencepiece pyarrow huggingface_hub
# raw data into $TRAIN_DATA/raw/<dataset>/... (huggingface_hub.hf_hub_download, repo_type="dataset"):
#   roneneldan/TinyStories              data/train-0000{0,1}-of-00004-*.parquet, data/validation-*.parquet
#   wikimedia/wikipedia                 20231101.simple/train-00000-of-00001.parquet
#   HuggingFaceTB/smol-smoltalk         data/train-0000{0,1}-of-00004.parquet
#   HuggingFaceTB/everyday-conversations-llama3.1-2k   data/train_sft-*.parquet
#   allenai/sciq                        data/train-*.parquet
python build_data.py vocab
python build_data.py pretrain
python build_data.py sft
python train.py --stage pretrain --out OUT/pre --iters 7000 --warmup 400 --lr 1e-3 --min-lr 1e-4 \
    --wiki-frac 0.35 --qat-from 0.85 --eval-every 500 --compile
python train.py --stage sft --init OUT/pre/ckpt.pt --out OUT/sft ...   (see the run notes below)
python sample.py OUT/sft/best.pt --bin OUT/sft/best.bin
```

## Model v2: 28M (overnight run, 7-8 December 2026) — the model for the card

Exact config (`ModelArgs`, as in the checkpoint and the 7-int .bin header):

| | |
|---|---|
| dim | 512 |
| n_layers | 8 |
| n_heads / n_kv_heads | 8 / 8 (head 64, no GQA) |
| hidden_dim (SwiGLU) | 1408 |
| vocab_size | 4096 (same tokenizer as the 12M model, `tok4096.bin`) |
| max_seq_len | 512 |
| norm_eps | 1e-5, RoPE theta 10000, classifier shared with the embedding |
| parameters | **27.80 M** (27.8 MB at int8; KV cache at int8 and full context 8 × 512 × 2 × 512 = 4 MB) |

Per layer: wq/wk/wv/wo 512 × 512, w1/w3 1408 × 512, w2 512 × 1408. Classifier 4096 × 512 (three
tiles of ≤ 2044 rows on the card). All dims are multiples of 64 and every matrix is under 2048 rows.

Recipe (data in `~/.cache/geforce2llm-train/data`, run in `~/.cache/geforce2llm-train`):

```
SFT_NAME=sft2 python build_data.py sft      # facts.py (n_arith=0) + facts_more.py + wiki_qa + SciQ + smoltalk + everyday
python train.py --stage pretrain --out out/v2pre --dim 512 --layers 8 --heads 8 --kv-heads 8 --hidden 1408 \
    --batch 16 --accum 8 --iters 14000 --warmup 500 --lr 8e-4 --min-lr 8e-5 --wiki-frac 0.4 \
    --sft-frac 0.08 --sft-name sft2 --qat-from 0.7 --eval-every 500 --compile --resume
    # (planned 15000, set to 14000 at step 11500; stopped at the step-12000 checkpoint, see below)
python train.py --stage sft --init out/v2pre/ckpt.pt --out out/v2sft --dim 512 --layers 8 --heads 8 \
    --kv-heads 8 --hidden 1408 --batch 16 --accum 4 --iters 1200 --warmup 100 --lr 3e-4 --min-lr 3e-5 \
    --pre-frac 0.2 --wiki-frac 0.4 --sft-name sft2 --qat-from 0 --eval-every 200 --compile --resume
python sample.py out/v2sft/best.pt --bin out/v2sft/best.bin --sft-names sft,sft2
python compare.py 12M=out/sft/best.pt 28M=out/v2sft/best.pt
```

What changed from the 12M run, and why:
* **Chat rows all through pretraining** (`--sft-frac 0.08`, loss on answers only): the facts are seen
  for the whole run, not only in a 1000-step fine-tune. The 12M model had the right facts in its
  fine-tune set (spider legs, capital of Italy, 2 + 2) and still got them wrong.
* **sft2 chat set**: 129.8 k conversations, 7.0 M tokens (4.25 M answer tokens), 2000 held out.
  facts.py 5.7 k (10 template repetitions, no arithmetic), facts_more.py 59.9 k (12 repetitions,
  45 k arithmetic, 10% two-turn chats), wiki_qa 22.6 k, SciQ 11.4 k, smoltalk 30 k, everyday 2.3 k.
  Arithmetic answers restate the operands ("9 times 3 is 27.").
* **QAT** from step 10500 (70% of the 15000 planned; 1500 steps before the stop) and through the
  whole fine-tune.

How the run went (wall time 23:40 to 08:02 including a 3 h 18 min suspend):
* Pretraining at ~51 ktok/s (1.25 s per 64 k-token step) in float; with QAT 2.4-2.7 s per step (the
  trainer's main thread at ~95% CPU, the GPU at its 45 W cap). At 11500 the total was cut from 15000
  to 14000 to stay on time. **The laptop then suspended from 04:27 to 07:45**, so pretraining was
  stopped at the step-12000 checkpoint (786 M tokens, ~4 h 47 min of training; LR already 1.2e-4,
  QAT for the last 1500 steps) and the fine-tune (16 min) run under `systemd-inhibit`.
* Held-out losses through pretraining (float until 10000, then 8-bit fake quant): step 2000
  TinyStories 1.64 / wiki 2.60 / chat 1.71; 6000: 1.46 / 2.37 / 1.43; 10000: 1.38 / 2.28 / 1.32;
  QAT on at 10500: 1.76 / 2.71 / 2.18 before any QAT step, 1.46 / 2.39 / 1.46 at 12000.
* Fine-tune: chat (sft2 val, 8-bit) 1.46 -> 1.33 in 1200 steps.

Final (`out/v2sft/best.pt` = step 1200 of the fine-tune; `best.bin` is the llama2.c export):

| held-out loss, 8-bit fake quant (float) | TinyStories | Simple Wikipedia | chat (sft2 val) |
|---|---|---|---|
| 12M | 1.643 (1.603) | 2.774 (2.714) | 1.534 (1.478) |
| **28M** | **1.493** (1.444) | **2.521** (2.423) | **1.328** (1.241) |

Correct greedy answers (8-bit; judged by hand): fixed `QUESTIONS` 27/30 (12M: 8/30),
`QUESTIONS_EXTRA` 21/30 (12M: 11/30). 50 of the 60 questions appear verbatim in the chat data (on
purpose: these are the facts it should know); the 10 that do not are the bananas, opposite-of-cold,
sleep, hello, red-fruit, moo, mouse-or-horse, flying-animal, gas and caterpillar questions. Right now:
2 + 2, 7 + 5, 9 x 3, 6 + 7, 8 x 4, 15 - 6, 12 / 3; spider 8 legs, ant 6; Rome, Tokyo, "Madrid is the
capital of Spain"; opposites; GPU, photosynthesis, Shakespeare, Mona Lisa, volcano, elephant, Moon.
Still wrong: comparison and inverted questions ("Which animal says moo?", "mouse or horse", largest
ocean, an animal that flies, caterpillars), "Hello! How are you?" answers with its own size, and a
few 8-bit-only slips (sleep, Newton, hottest planet). Float and 8-bit agree on 46 of 60 answers
(12M: 28); the gap between float and 8-bit loss is ~0.1 against ~0.05 for the 12M, so the card's
own rounding should be checked in the simulator before relying on it.

## Model v1: 12M (first run)

### Model

dim 384, 6 layers, 6 heads (head 64), no GQA, SwiGLU hidden 1024, vocab 4096, context 512,
classifier shared with the embedding: **12.19 M parameters** (12.2 MB at int8; KV cache at
int8 and full context 6 × 512 × 2 × 384 = 2.4 MB). The classifier is 4096 × 384 = 1.57 M weights,
two 2048-row tiles.

### Tokenizer and chat format

* sentencepiece BPE, 4096 pieces, byte fallback, digits split, trained on TinyStories, Simple
  Wikipedia and chat text. `tok4096.bin` is the llama2.c tokenizer format.
* Prompt: `BOS <|user|> question <|assistant|>`; the model answers and ends with **EOS (id 2)**.
  Multi-turn: `... answer EOS <|user|> next question <|assistant|> ...`.
* `<|user|>` = id 3 and `<|assistant|>` = id 4 are single tokens (user-defined symbols). run.c's
  BPE encoder cannot produce them from text: insert the ids directly.
* Because of those two symbols, the 256 byte-fallback tokens are at ids **5..260**, not 3..258:
  run.c's encoder (and `sim/model.py`'s `Tokenizer.encode`) map an unknown byte to `byte + 3`, so
  use `+ 5` with this tokenizer. Decoding is unaffected (pieces are `<0xNN>` strings).
  Every printable ASCII character is in the vocabulary, so this only matters for other bytes.
* run.c stops on BOS (1); this model stops with EOS (2).

### Data

| stage | source | size |
|---|---|---|
| pretrain | TinyStories (2 of 4 parquet shards, 1.06 M stories) | 248 M tokens |
| pretrain | Simple English Wikipedia 2023-11, prose paragraphs only, ≤ 2.5 k chars per article, place/species/album stubs thinned to 10 %; every 50th article held out | 41.7 M tokens (+0.9 M val) |
| fine-tune | `facts.py`, 10 template-varied repetitions + 6.6 k arithmetic | 13.4 k conversations |
| fine-tune | "What is X?" → first sentence of the 22 k longest suitable Simple Wikipedia articles (+ "What is ABBR?") | 22.6 k |
| fine-tune | SciQ train questions → the correct answer | 11.4 k |
| fine-tune | smol-smoltalk (magpie-ultra-short, openhermes, everyday, rewrite), single-line prompts, no code/markdown, answers cut to ≤ 3 sentences / 320 chars | 30 k |
| fine-tune | everyday-conversations, multi-turn, answers shortened | 2.3 k |

Fine-tune total 77.6 k conversations, 5.5 M tokens (3.5 M answer tokens); 2000 held out.

### Low-precision robustness

* weight decay 0.1 on all matrices, grad clip 1.0
* quantisation-aware training (`--qat-from`): from 85 % of pretraining on, and through the
  fine-tune, every matvec input and output, q/k/v, the attention output and the residual stream
  after each add are fake-quantised to 8 bits per tensor, and weights to 8 bits per output row
  (straight-through gradients). This is the "storage floor" of `../sim/fakequant.py`, not the
  combiner's product rounding.
