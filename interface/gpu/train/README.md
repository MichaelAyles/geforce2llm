# A small Q&A model for the GeForce2 MX

Scripts that train a llama2.c-architecture chat model sized for the NV11 scheme in
`../LLM_ON_NV11.md`: 8-bit weights and activations, every parameter a pixel drawn per token.
Data, checkpoints and exported models live outside the repository (default
`$TRAIN_DATA` = `/tmp/claude-1000/s/175030371435/scratchpad/train/data`; in that run the
scratchpad's `train/{venv,data,out}` were symlinks to `~/.cache/geforce2llm-train/`, because
`/tmp` is RAM-backed tmpfs).

| file | what it does |
|---|---|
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
