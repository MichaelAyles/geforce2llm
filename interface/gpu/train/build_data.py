"""Build the tokenizer, the pretraining stream and the chat fine-tuning set.

    python build_data.py vocab      # sentencepiece BPE (VOCAB tokens) on a mixed text sample
    python build_data.py pretrain   # TinyStories + cleaned Simple English Wikipedia -> uint16 token stream
    python build_data.py sft        # chat conversations -> uint16 tokens + uint8 loss mask

DATA (default: <scratchpad>/train/data) must hold the raw parquet files under raw/ (see README).
Documents are BOS-separated, llama2.c style. Chat format, one conversation:

    BOS <|user|> question <|assistant|> answer EOS <|user|> ... EOS

Loss (mask = 1) is only on the answer tokens and their EOS.
"""
import glob
import json
import os
import random
import re
import sys
from multiprocessing import Pool

import numpy as np
import pyarrow.parquet as pq

DATA = os.environ.get("TRAIN_DATA", "/tmp/claude-1000/s/175030371435/scratchpad/train/data")
RAW = os.path.join(DATA, "raw")
VOCAB = int(os.environ.get("VOCAB", "4096"))
TOK = os.path.join(DATA, f"tok{VOCAB}")
SFT_NAME = os.environ.get("SFT_NAME", "sft")      # output prefix of the chat set
USER, ASSIST = "<|user|>", "<|assistant|>"

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def ascii_ok(s, frac=0.995):
    if not s:
        return False
    bad = sum(1 for ch in s if ord(ch) > 127)
    return bad <= (1 - frac) * len(s)


def clean_unicode(s):
    return (s.replace("’", "'").replace("‘", "'").replace("“", '"').replace("”", '"')
            .replace("–", "-").replace("—", " - ").replace(" ", " ").replace("…", "..."))


# ------------------------------------------------------------------------------------------- sources

def tinystories(split="train"):
    pat = "train-*.parquet" if split == "train" else "validation-*.parquet"
    for f in sorted(glob.glob(os.path.join(RAW, "TinyStories/data", pat))):
        pf = pq.ParquetFile(f)
        for rg in range(pf.num_row_groups):
            for t in pf.read_row_group(rg, columns=["text"]).column("text").to_pylist():
                t = clean_unicode(t.strip())
                if t and ascii_ok(t):
                    yield t


STOP_SECTIONS = ("References", "Related pages", "Other websites", "Notes", "Sources", "Gallery",
                 "Further reading", "External links", "Footnotes")
STUB = re.compile(r" is a (commune|municipality|village|town|city|comune|census-designated|genus|species|"
                  r"family|hamlet|parish|district|province|department|river|lake|footballer|asteroid|"
                  r"moth|beetle|plant|album|single|song|film|television|video game|small town|former)")


def wiki_articles():
    """(title, cleaned text) of Simple English Wikipedia: prose paragraphs only, up to the first
    reference-like section, at most ~2500 characters."""
    f = glob.glob(os.path.join(RAW, "wikipedia/*/*.parquet"))[0]
    pf = pq.ParquetFile(f)
    for rg in range(pf.num_row_groups):
        tb = pf.read_row_group(rg, columns=["title", "text"])
        for title, text in zip(tb.column("title").to_pylist(), tb.column("text").to_pylist()):
            if title.startswith(("List of", "Lists of")) or re.fullmatch(r"[\d\s\-BC]+", title):
                continue
            paras = []
            for p in clean_unicode(text).split("\n"):
                p = p.strip()
                if p in STOP_SECTIONS or p.rstrip(":") in STOP_SECTIONS:
                    break
                if len(p) < 50 or p[-1] not in '.!?"':
                    continue
                if not ascii_ok(p, 0.99):
                    continue
                paras.append(p)
                if sum(map(len, paras)) > 2500:
                    break
            if paras:
                yield title, "\n".join(paras)


def wiki_docs(rng):
    """Pretraining documents; the endless place/species/album stubs are thinned to 10%."""
    for title, text in wiki_articles():
        if len(text) < 200:
            continue
        first = text.split("\n")[0][:200]
        if STUB.search(first) and rng.random() > 0.1:
            continue
        yield text


PERSON = re.compile(r"\b(was|is) an? [\w\- ,]*?(politician|actor|actress|singer|writer|player|scientist|painter|"
                    r"composer|musician|author|poet|king|queen|emperor|president|philosopher|inventor|"
                    r"physicist|chemist|mathematician|businessman|director|rapper|athlete|footballer|engineer)")


def first_sentences(text, maxlen=220):
    s = text.split("\n")[0]
    s = re.sub(r"\s*\([^()]*\)", "", s)           # drop pronunciations, dates, abbreviations
    s = re.sub(r"\s+", " ", s).strip()
    parts = re.split(r"(?<=[a-z0-9\)])\. (?=[A-Z])", s)
    out = parts[0].rstrip(".") + "."
    if len(out) < 60 and len(parts) > 1:
        out = out + " " + parts[1].rstrip(".") + "."
    if len(out) > maxlen or len(out) < 25:
        return None
    return out


def wiki_qa(rng, n=40000):
    """'What is X?' -> the article's first sentence, for the n longest suitable articles (length
    as a proxy for how basic and important the topic is)."""
    cands = []
    for title, text in wiki_articles():
        if "(" in title or ":" in title or len(title) > 40 or len(text) < 600:
            continue
        first_para = text.split("\n")[0]
        if STUB.search(first_para[:200]):
            continue
        ans = first_sentences(text)
        if not ans or " ." in ans or " ," in ans or not ascii_ok(ans + title, 1.0):
            continue
        cands.append((len(text), title, ans, first_para))
    cands.sort(reverse=True)
    out = []
    for _, title, ans, para in cands[:n]:
        low = title[0].lower() + title[1:]
        m = re.match(r"(An?|The) (.+?) (is|are|was|were) ", ans)
        if m and m.group(2).lower() == title.lower():
            q = f"What {m.group(3)} {m.group(1).lower()} {m.group(2)}?" if m.group(3) in ("is", "are") \
                else f"What {m.group(3)} {m.group(1).lower()} {m.group(2)}?"
        elif ans.startswith(title + " "):
            verb = re.match(re.escape(title) + r" (is|are|was|were) ", ans)
            if not verb:
                continue
            v = verb.group(1)
            if PERSON.search(ans[:160]):
                q = f"Who {v} {title}?"
            else:
                q = f"What {v} {title}?"
        else:
            continue
        r = rng.random()
        if r < 0.15:
            q = rng.choice(["Tell me about {}.", "What do you know about {}?", "Can you explain {}?"]).format(
                title if title[0].isupper() and " " in title and not ans.startswith(("A ", "An ")) else low)
        elif r < 0.25:
            q = q.lower()
        out.append([(q, ans)])
        ab = re.search(r"\(([A-Z]{2,6})\)", para[:200])   # "graphics processing unit (GPU)"
        if ab:
            out.append([(f"What is {'an' if ab.group(1)[0] in 'AEFHILMNORSX' else 'a'} {ab.group(1)}?"
                         if ans.startswith(("A ", "An ")) else f"What is {ab.group(1)}?", ans)])
    return out


def sciq():
    out = []
    tb = pq.read_table(glob.glob(os.path.join(RAW, "sciq/data/train-*.parquet"))[0])
    for q, a, sup in zip(tb.column("question").to_pylist(), tb.column("correct_answer").to_pylist(),
                         tb.column("support").to_pylist()):
        if len(q) > 200 or not ascii_ok(q + a) or "_" in q:
            continue
        ans = a[0].upper() + a[1:]
        if not ans.endswith("."):
            ans += "."
        out.append([(q.strip(), ans)])
    return out


BAD_ANSWER = re.compile(r"```|\*\*|^#|\n\s*[\*\-] |\n\s*\d+\. |\bAs an AI\b|\bI'm an AI\b|\bAI language model\b|"
                        r"\bas a text-based\b|https?://", re.M)


def shorten(a, max_chars=320, max_sent=3):
    a = a.strip().split("\n\n")[0].strip()
    sents = re.split(r"(?<=[.!?])\s+(?=[A-Z\"'])", a)
    out = ""
    for i, s in enumerate(sents):
        if i >= max_sent or (out and len(out) + len(s) + 1 > max_chars):
            break
        out = (out + " " + s).strip()
    if not out or len(out) > max_chars or out[-1] not in '.!?"':
        return None
    return out


def smoltalk():
    out = []
    keep = {"smol-magpie-ultra-short", "openhermes-50k", "everyday-conversations", "explore-instruct-rewrite"}
    for f in sorted(glob.glob(os.path.join(RAW, "smol-smoltalk/data/train-*.parquet"))):
        tb = pq.read_table(f)
        for src, msgs in zip(tb.column("source").to_pylist(), tb.column("messages").to_pylist()):
            if src not in keep:
                continue
            msgs = [m for m in msgs if m["role"] != "system"]
            if len(msgs) < 2 or msgs[0]["role"] != "user":
                continue
            u = clean_unicode(msgs[0]["content"].strip())
            a = clean_unicode(msgs[1]["content"])
            if len(u) > 220 or "\n" in u or not ascii_ok(u + a, 1.0) or BAD_ANSWER.search(a):
                continue
            a = shorten(a)
            if a:
                out.append([(u, a)])
    random.Random(4).shuffle(out)
    return out[:30000]


def everyday():
    out = []
    for f in glob.glob(os.path.join(RAW, "everyday-conversations-llama3.1-2k/data/train_sft-*.parquet")):
        for msgs in pq.read_table(f).column("messages").to_pylist():
            turns, i = [], 0
            msgs = [m for m in msgs if m["role"] != "system"]
            while i + 1 < len(msgs) and msgs[i]["role"] == "user" and msgs[i + 1]["role"] == "assistant":
                u, a = clean_unicode(msgs[i]["content"].strip()), clean_unicode(msgs[i + 1]["content"].strip())
                a = shorten(a, 300, 3)
                if not a or not ascii_ok(u + a, 1.0):
                    break
                turns.append((u, a))
                i += 2
            if turns:
                out.append(turns)
    return out


# ------------------------------------------------------------------------------------------- tokenizer

def cmd_vocab():
    import sentencepiece as spm
    rng = random.Random(0)
    path = os.path.join(DATA, "vocab_sample.txt")
    with open(path, "w") as fo:
        for i, t in enumerate(tinystories()):
            if i >= 200000:
                break
            fo.write(t.replace("\n", " ") + "\n")
        for i, t in enumerate(wiki_docs(rng)):
            if i >= 60000:
                break
            fo.write(t.replace("\n", " ") + "\n")
        from facts import facts
        for conv in facts(rng, reps=2) + smoltalk()[:20000]:
            for q, a in conv:
                fo.write(q + " " + a + "\n")
    spm.SentencePieceTrainer.train(
        input=path, model_prefix=TOK, model_type="bpe", vocab_size=VOCAB, self_test_sample_size=0,
        input_format="text", character_coverage=1.0, num_threads=8, split_digits=True,
        allow_whitespace_only_pieces=True, byte_fallback=True, unk_surface=r" \342\201\207 ",
        normalization_rule_name="identity", user_defined_symbols=[USER, ASSIST],
        input_sentence_size=400000, shuffle_input_sentence=True, max_sentence_length=8000)
    os.remove(path)
    export_tokenizer()


def export_tokenizer():
    """llama2.c tokenizer.bin format (llama2.c tokenizer.py export)."""
    import sentencepiece as spm
    import struct
    sp = spm.SentencePieceProcessor(model_file=TOK + ".model")
    tokens, scores = [], []
    for i in range(sp.vocab_size()):
        t = sp.id_to_piece(i)
        s = sp.get_score(i)
        if i == sp.bos_id():
            t = "\n<s>\n"
        elif i == sp.eos_id():
            t = "\n</s>\n"
        t = t.replace("▁", " ")
        tokens.append(t.encode("utf-8"))
        scores.append(s)
    max_len = max(len(t) for t in tokens)
    with open(TOK + ".bin", "wb") as f:
        f.write(struct.pack("I", max_len))
        for b, s in zip(tokens, scores):
            f.write(struct.pack("fI", s, len(b)))
            f.write(b)
    print("wrote", TOK + ".bin", "user/assistant ids:", sp.piece_to_id(USER), sp.piece_to_id(ASSIST))


# ------------------------------------------------------------------------------------------- tokenise

_sp = None


def _enc(texts):
    global _sp
    if _sp is None:
        import sentencepiece as spm
        _sp = spm.SentencePieceProcessor(model_file=TOK + ".model")
    out = []
    for ids in _sp.encode(texts):
        out.append(np.array([1] + ids, dtype=np.uint16))
    return np.concatenate(out) if out else np.zeros(0, np.uint16)


def batched(it, n):
    b = []
    for x in it:
        b.append(x)
        if len(b) == n:
            yield b
            b = []
    if b:
        yield b


def write_stream(name, docs, workers=8):
    path = os.path.join(DATA, name)
    n = 0
    with open(path, "wb") as fo, Pool(workers) as pool:
        for arr in pool.imap(_enc, batched(docs, 2000)):
            fo.write(arr.tobytes())
            n += len(arr)
    print(f"{name}: {n / 1e6:.1f} M tokens")
    return n


def cmd_pretrain():
    rng = random.Random(1)
    write_stream("pre_val_ts.bin", tinystories("val"))
    # wiki: hold out every 50th article for validation
    wdocs = list(wiki_docs(rng))
    val = wdocs[::50]
    train = [d for i, d in enumerate(wdocs) if i % 50]
    write_stream("pre_val_wiki.bin", iter(val))
    write_stream("pre_wiki.bin", iter(train))
    del wdocs, val, train
    write_stream("pre_ts.bin", tinystories("train"))


def encode_conv(sp, conv, uid, aid):
    toks, mask = [1], [0]
    for q, a in conv:
        qi = [uid] + sp.encode(q) + [aid]
        ai = sp.encode(a) + [2]
        toks += qi + ai
        mask += [0] * len(qi) + [1] * len(ai)
    return toks, mask


def cmd_sft():
    import sentencepiece as spm
    from facts import facts
    from facts_more import more_facts
    sp = spm.SentencePieceProcessor(model_file=TOK + ".model")
    uid, aid = sp.piece_to_id(USER), sp.piece_to_id(ASSIST)
    rng = random.Random(2)
    more = more_facts(random.Random(5), reps=12, n_arith=40000)
    r6 = random.Random(6)
    more += [r6.choice(more) + r6.choice(more) for _ in range(len(more) // 10)]   # some two-turn chats
    sets = {
        "facts": facts(random.Random(3), reps=10, n_arith=0),
        "facts_more": more,
        "wiki_qa": wiki_qa(rng),
        "sciq": sciq(),
        "smoltalk": smoltalk(),
        "everyday": everyday(),
    }
    allc = []
    for k, v in sets.items():
        print(f"{k}: {len(v)} conversations; e.g. {v[0]}")
        allc += [(k, c) for c in v]
    rng.shuffle(allc)
    nval = 2000
    for split, part in (("val", allc[:nval]), ("train", allc[nval:])):
        T, M = [], []
        for _, conv in part:
            t, m = encode_conv(sp, conv, uid, aid)
            T += t
            M += m
        np.array(T, np.uint16).tofile(os.path.join(DATA, f"{SFT_NAME}_{split}.bin"))
        np.array(M, np.uint8).tofile(os.path.join(DATA, f"{SFT_NAME}_{split}_mask.bin"))
        print(f"{SFT_NAME} {split}: {len(part)} conversations, {len(T) / 1e6:.2f} M tokens, {sum(M) / 1e6:.2f} M answer tokens")
    with open(os.path.join(DATA, f"{SFT_NAME}_val.jsonl"), "w") as f:
        for k, c in allc[:nval]:
            f.write(json.dumps({"src": k, "conv": c}) + "\n")


if __name__ == "__main__":
    {"vocab": cmd_vocab, "pretrain": cmd_pretrain, "sft": cmd_sft, "export_tok": export_tokenizer}[sys.argv[1]]()
