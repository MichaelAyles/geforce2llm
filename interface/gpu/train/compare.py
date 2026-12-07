"""Greedy answers of two or more checkpoints side by side, in float and with 8-bit fake quantisation.

    python compare.py NAME=OUT/a/best.pt NAME2=OUT/b/best.pt [--extra] > compare.txt
"""
import argparse
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from model import QAT, ModelArgs, Transformer  # noqa: E402
from questions import QUESTIONS, QUESTIONS_EXTRA  # noqa: E402
from sample import answer  # noqa: E402
from train import DATA  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("models", nargs="+", help="name=checkpoint")
    a = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    import sentencepiece as spm
    sp = spm.SentencePieceProcessor(model_file=os.path.join(DATA, "tok4096.model"))
    models = []
    for spec in a.models:
        name, path = spec.split("=", 1)
        ck = torch.load(path, map_location="cpu")
        m = Transformer(ModelArgs(**ck["margs"]))
        m.load_state_dict(ck["model"])
        m.to(dev).eval()
        models.append((name, m))
        print(f"{name}: {path}, step {ck['step']}, {m.num_params() / 1e6:.2f} M params, {ck['margs']}")
    for title, qs in (("Fixed questions (questions.QUESTIONS)", QUESTIONS),
                      ("Extra questions (questions.QUESTIONS_EXTRA)", QUESTIONS_EXTRA)):
        print(f"\n===== {title}\n")
        for q in qs:
            print(f"Q: {q}")
            for name, m in models:
                QAT["on"] = False
                f = answer(m, sp, q, dev)
                QAT["on"] = True
                g = answer(m, sp, q, dev)
                if f == g:
                    print(f"  {name:>6} float = 8-bit: {f}")
                else:
                    print(f"  {name:>6} float: {f}\n  {name:>6} 8-bit: {g}")
            print()
    QAT["on"] = False


if __name__ == "__main__":
    main()
