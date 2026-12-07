"""Pretrain or chat-fine-tune the llama2.c model on one small GPU.

    python train.py --stage pretrain --out OUT/pre ...
    python train.py --stage sft --init OUT/pre/ckpt.pt --out OUT/sft ...

Batches are random windows of a uint16 token stream (np.memmap, so RAM use stays small).
Pretraining mixes TinyStories and Simple Wikipedia rows by --wiki-frac. The fine-tune samples
--pre-frac of its rows from the pretraining stream (loss on everything) and the rest from the chat
stream (loss on answers only). Checkpoints (ckpt.pt) and the llama2.c export (model.bin) are
written at every eval.
"""
import argparse
import json
import math
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from model import QAT, ModelArgs, Transformer, legacy_export  # noqa: E402
from questions import QUESTIONS, chat_prompt  # noqa: E402

DATA = os.environ.get("TRAIN_DATA", "/tmp/claude-1000/s/175030371435/scratchpad/train/data")


def mm(name, dtype=np.uint16):
    return np.memmap(os.path.join(DATA, name), dtype=dtype, mode="r")


class Stream:
    def __init__(self, name, mask=None):
        self.t = mm(name)
        self.m = mm(mask, np.uint8) if mask else None

    def sample(self, rng, n, T):
        ix = rng.integers(0, len(self.t) - T - 1, n)
        x = np.stack([self.t[i:i + T + 1] for i in ix]).astype(np.int64)
        if self.m is None:
            m = np.ones((n, T), np.uint8)
        else:
            m = np.stack([self.m[i + 1:i + T + 1] for i in ix])
        return x, m


def get_batch(sources, rng, B, T, device):
    """sources: [(Stream, weight)]; rows drawn per weight."""
    w = np.array([s[1] for s in sources], float)
    counts = rng.multinomial(B, w / w.sum())
    xs, ms = [], []
    for (s, _), c in zip(sources, counts):
        if c:
            x, m = s.sample(rng, c, T)
            xs.append(x); ms.append(m)
    x = torch.from_numpy(np.concatenate(xs)).to(device, non_blocking=True)
    m = torch.from_numpy(np.concatenate(ms)).to(device, non_blocking=True)
    return x[:, :-1], x[:, 1:], m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["pretrain", "sft"], required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--init", default="", help="checkpoint to start from (weights only)")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--dim", type=int, default=384)
    ap.add_argument("--layers", type=int, default=6)
    ap.add_argument("--heads", type=int, default=6)
    ap.add_argument("--kv-heads", type=int, default=6)
    ap.add_argument("--hidden", type=int, default=1024)
    ap.add_argument("--vocab", type=int, default=4096)
    ap.add_argument("--seq", type=int, default=512)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--accum", type=int, default=2)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--min-lr", type=float, default=1e-4)
    ap.add_argument("--warmup", type=int, default=500)
    ap.add_argument("--iters", type=int, default=20000)
    ap.add_argument("--wd", type=float, default=0.1)
    ap.add_argument("--dropout", type=float, default=0.0)
    ap.add_argument("--wiki-frac", type=float, default=0.4)
    ap.add_argument("--pre-frac", type=float, default=0.2)
    ap.add_argument("--sft-frac", type=float, default=0.0,
                    help="pretrain stage: share of rows drawn from the chat set (loss on answers only)")
    ap.add_argument("--sft-name", default="sft", help="chat set file prefix: NAME_train.bin, NAME_train_mask.bin, ...")
    ap.add_argument("--qat-from", type=float, default=2.0, help="fraction of --iters after which 8-bit fake quant is on")
    ap.add_argument("--eval-every", type=int, default=1000)
    ap.add_argument("--eval-batches", type=int, default=20)
    ap.add_argument("--compile", action="store_true")
    ap.add_argument("--seed", type=int, default=1337)
    a = ap.parse_args()

    os.makedirs(a.out, exist_ok=True)
    dev = "cuda"
    torch.manual_seed(a.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    rng = np.random.default_rng(a.seed)

    margs = ModelArgs(dim=a.dim, n_layers=a.layers, n_heads=a.heads, n_kv_heads=a.kv_heads,
                      vocab_size=a.vocab, hidden_dim=a.hidden, max_seq_len=a.seq, dropout=a.dropout)
    model = Transformer(margs)
    step0 = 0
    ck_path = os.path.join(a.out, "ckpt.pt")
    ck = None
    if a.resume and os.path.exists(ck_path):
        ck = torch.load(ck_path, map_location="cpu")
        model.load_state_dict(ck["model"])
        step0 = ck["step"]
    elif a.init:
        model.load_state_dict(torch.load(a.init, map_location="cpu")["model"])
    rng = np.random.default_rng(a.seed + step0)       # a resumed run does not replay the first batches
    model.to(dev)
    print(f"params {model.num_params() / 1e6:.2f} M  {margs}", flush=True)
    opt = model.configure_optimizer(a.wd, a.lr, (0.9, 0.95))
    if ck is not None:
        opt.load_state_dict(ck["opt"])
    fwd = torch.compile(model) if a.compile else model

    ts, wiki = Stream("pre_ts.bin"), Stream("pre_wiki.bin")
    pre = [(ts, 1 - a.wiki_frac), (wiki, a.wiki_frac)]
    sft = Stream(f"{a.sft_name}_train.bin", f"{a.sft_name}_train_mask.bin")
    if a.stage == "pretrain":
        train_src = [(s, w * (1 - a.sft_frac)) for s, w in pre] + ([(sft, a.sft_frac)] if a.sft_frac > 0 else [])
    else:
        train_src = [(sft, 1 - a.pre_frac), (ts, a.pre_frac * (1 - a.wiki_frac)), (wiki, a.pre_frac * a.wiki_frac)]
    evals = {"ts": [(Stream("pre_val_ts.bin"), 1)], "wiki": [(Stream("pre_val_wiki.bin"), 1)],
             "sft": [(Stream(f"{a.sft_name}_val.bin", f"{a.sft_name}_val_mask.bin"), 1)]}

    import sentencepiece as spm
    sp = spm.SentencePieceProcessor(model_file=os.path.join(DATA, f"tok{a.vocab}.model"))

    def lr_at(it):
        if it < a.warmup:
            return a.lr * (it + 1) / a.warmup
        r = min(1.0, (it - a.warmup) / max(1, a.iters - a.warmup))
        return a.min_lr + 0.5 * (1 + math.cos(math.pi * r)) * (a.lr - a.min_lr)

    @torch.no_grad()
    def evaluate():
        model.eval()
        out = {}
        erng = np.random.default_rng(0)
        for k, src in evals.items():
            ls = []
            for _ in range(a.eval_batches):
                x, y, m = get_batch(src, erng, a.batch, a.seq, dev)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    _, loss = fwd(x, y, m)
                ls.append(loss.item())
            out[k] = float(np.mean(ls))
        model.train()
        return out

    @torch.no_grad()
    def samples(n=8):
        model.eval()
        res = []
        for q in QUESTIONS[:n]:
            ids = torch.tensor([chat_prompt(sp, q)], device=dev)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                o = model.generate(ids, 60)
            res.append((q, sp.decode([t for t in o[0, ids.shape[1]:].tolist() if t > 4])))
        model.train()
        return res

    def save(step, ev):
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "step": step, "args": vars(a),
                    "margs": vars(margs), "eval": ev}, ck_path + ".tmp")
        os.replace(ck_path + ".tmp", ck_path)
        legacy_export(model, os.path.join(a.out, "model.bin"))

    model.train()
    t0 = time.time()
    tok_per_step = a.batch * a.accum * a.seq
    hist = []
    best = [float('inf')]
    skipped = 0
    x, y, m = get_batch(train_src, rng, a.batch, a.seq, dev)
    for it in range(step0, a.iters + 1):
        QAT["on"] = it >= a.qat_from * a.iters
        if it % a.eval_every == 0 or it == a.iters:
            ev = evaluate()
            ev["qat"] = QAT["on"]
            hist.append({"step": it, **ev})
            print(f"EVAL step {it} " + " ".join(f"{k} {v:.4f}" for k, v in ev.items() if k != "qat")
                  + f" qat {QAT['on']} elapsed {(time.time() - t0) / 60:.1f} min", flush=True)
            for q, ans in samples():
                print(f"   Q: {q}  A: {ans}", flush=True)
            if not all(math.isfinite(v) for k, v in ev.items() if k != "qat"):
                print(f"non-finite eval loss at step {it}: not saving, stopping (resume from the last checkpoint)",
                      flush=True)
                sys.exit(2)
            if it > step0:
                save(it, ev)
                key = "sft" if a.stage == "sft" else "wiki"
                if ev[key] < best[0]:
                    best[0] = ev[key]
                    import shutil
                    shutil.copy(ck_path, os.path.join(a.out, "best.pt"))
                    shutil.copy(os.path.join(a.out, "model.bin"), os.path.join(a.out, "best.bin"))
                    print(f"   new best {key} {ev[key]:.4f} at step {it}", flush=True)
            with open(os.path.join(a.out, "evals.jsonl"), "a") as f:
                f.write(json.dumps(hist[-1]) + "\n")
            if it == a.iters:
                break
        lr = lr_at(it)
        for g in opt.param_groups:
            g["lr"] = lr
        for micro in range(a.accum):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                _, loss = fwd(x, y, m)
            x, y, m = get_batch(train_src, rng, a.batch, a.seq, dev)
            (loss / a.accum).backward()
        gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        if torch.isfinite(gn):
            opt.step()
        else:                                    # one non-finite gradient would turn every weight into NaN
            skipped += 1
            print(f"step {it}: non-finite gradient, step skipped ({skipped} so far)", flush=True)
        opt.zero_grad(set_to_none=True)
        if it % 50 == 0:
            el = time.time() - t0
            done = it - step0 + 1
            print(f"step {it} loss {loss.item():.4f} lr {lr:.2e} gnorm {gn:.2f} "
                  f"{done * tok_per_step / el / 1e3:.1f} ktok/s  eta {(a.iters - it) * el / done / 60:.0f} min",
                  flush=True)
    print(f"done in {(time.time() - t0) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
