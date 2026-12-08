"""Evaluate a checkpoint: held-out losses, greedy answers to the fixed questions in float and with
8-bit fake quantisation, and a check that the exported llama2.c .bin gives the same logits in the
project's float reference (interface/gpu/sim/model.py, the run.c port).

    python sample.py OUT/sft/best.pt [--bin OUT/sft/best.bin] [--qat] [--n 30]
"""
import argparse
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from model import QAT, ModelArgs, Transformer  # noqa: E402
from questions import QUESTIONS, chat_prompt  # noqa: E402
from train import DATA, Stream, get_batch  # noqa: E402


def answer(model, sp, q, dev, max_new=80):
    ids = torch.tensor([chat_prompt(sp, q)], device=dev)
    o = model.generate(ids, max_new)[0, ids.shape[1]:].tolist()
    stop = o[-1] in (1, 2)
    return sp.decode([t for t in o if t > 4]) + ("" if stop else " [...]")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt")
    ap.add_argument("--bin", default="")
    ap.add_argument("--n", type=int, default=len(QUESTIONS))
    ap.add_argument("--batches", type=int, default=40)
    ap.add_argument("--sft-names", default="sft", help="comma-separated chat validation sets (NAME_val.bin)")
    a = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    ck = torch.load(a.ckpt, map_location="cpu")
    margs = ModelArgs(**ck["margs"])
    model = Transformer(margs)
    model.load_state_dict(ck["model"])
    model.to(dev).eval()
    import sentencepiece as spm
    sp = spm.SentencePieceProcessor(model_file=os.path.join(DATA, f"tok{margs.vocab_size}.model"))
    print(f"{a.ckpt}: step {ck['step']}, {model.num_params() / 1e6:.2f} M params, {margs}")

    for qat in (False, True):
        QAT["on"] = qat
        rng = np.random.default_rng(0)
        res = {}
        with torch.no_grad():
            sets = {"ts": [(Stream("pre_val_ts.bin"), 1)], "wiki": [(Stream("pre_val_wiki.bin"), 1)]}
            for n in a.sft_names.split(","):
                sets[n] = [(Stream(f"{n}_val.bin", f"{n}_val_mask.bin"), 1)]
            for k, src in sets.items():
                ls = [model(*get_batch(src, rng, 16, margs.max_seq_len, dev))[1].item() for _ in range(a.batches)]
                res[k] = np.mean(ls)
        print(("8-bit fake-quant" if qat else "float32") + " val loss: " + "  ".join(f"{k} {v:.3f}" for k, v in res.items()))
    for q in QUESTIONS[:a.n]:
        QAT["on"] = False
        f = answer(model, sp, q, dev)
        QAT["on"] = True
        g = answer(model, sp, q, dev)
        print(f"Q: {q}\n  float: {f}\n  8-bit: {g}" if g != f else f"Q: {q}\n  float = 8-bit: {f}")
    QAT["on"] = False

    if a.bin:
        sys.path.insert(0, os.path.join(HERE, "..", "sim"))
        import model as _m  # noqa  (this directory's model.py is already imported as "model")
        import importlib.util
        spec = importlib.util.spec_from_file_location("simmodel", os.path.join(HERE, "..", "sim", "model.py"))
        sm = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(sm)
        cfg, w = sm.load_checkpoint(a.bin)
        fm = sm.FloatModel(cfg, w)
        toks = chat_prompt(sp, QUESTIONS[0])
        for pos, t in enumerate(toks):
            lg = fm.forward(t, pos)
        lg = np.asarray(lg if not isinstance(lg, dict) else lg["logits"], np.float32)
        with torch.no_grad():
            ref = model(torch.tensor([toks], device=dev))[0, -1].float().cpu().numpy()
        err = np.abs(lg - ref).max() / np.abs(ref).max()
        print(f"export check ({a.bin}): sim/model.py float logits vs torch, max rel diff {err:.2e}, "
              f"argmax {lg.argmax()} vs {ref.argmax()}")


if __name__ == "__main__":
    main()
