"""llama2.c checkpoint + tokenizer loading, and the float32 reference forward pass.

The reference follows karpathy/llama2.c run.c line for line (same op order, float32,
rmsnorm eps 1e-5, RoPE with freq = 10000^(-(i % head_size)/head_size)).  Every
intermediate the GPU version also produces is recorded under the same name, so the two
can be compared op by op (and, later, against values read back from the real card).

Model files are not in the repository: point LLM_MODEL_DIR (default: ~/.cache/geforce2llm-dl) at a directory
holding stories260K.bin and tok512.bin from https://huggingface.co/karpathy/tinyllamas/tree/main/stories260K,
plus the minueza/, q12/ and q28/ folders; the calibration pickles are cached there too
"""
import os
import struct
import numpy as np

MODEL_DIR = os.environ.get("LLM_MODEL_DIR", os.path.expanduser("~/.cache/geforce2llm-dl"))

# --net name -> (checkpoint, tokenizer), all from huggingface.co/karpathy/tinyllamas (the 15M/42M
# models use llama2.c's 32000-token tokenizer.bin, the 260K one its own 512-token tok512.bin)
NETS = {"260K": ("stories260K.bin", "tok512.bin"),
        "15M": ("stories15M.bin", "tokenizer.bin"),
        "42M": ("stories42M.bin", "tokenizer.bin"),
        "110M": ("stories110M.bin", "tokenizer.bin"),
        # Hugging Face Llama/Mistral checkpoint directory (config.json, model.safetensors,
        # tokenizer.json): Felladrin/Minueza-32M-Chat
        "minueza": ("minueza", None),
        # our own 12M Q&A model (gpu/train: dim 384, 6 layers, vocab 4096, trained with 8-bit fake
        # quantisation): the fine-tune's best.bin and its sentencepiece tokenizer in llama2.c format
        "q12": ("q12/best.bin", "q12/tok4096.bin"),
        # its 28M successor (gpu/train v2: dim 512, 8 layers, 8 heads, hidden 1408, same tokenizer)
        "q28": ("q28/best.bin", "q28/tok4096.bin")}
CHAT_NETS = ("q12", "q28")          # BOS <|user|> question <|assistant|> ... EOS (ChatTokenizer)


def load_net(name="260K", seq_len=None):
    """(cfg, weights, tokenizer) of a named model in MODEL_DIR."""
    ck, tk = NETS[name]
    if tk is None:
        cfg, w = load_hf(os.path.join(MODEL_DIR, ck), seq_len or 512)
        return cfg, w, HFTokenizer(os.path.join(MODEL_DIR, ck))
    cfg, w = load_checkpoint(os.path.join(MODEL_DIR, ck))
    if name in CHAT_NETS:
        if seq_len:
            cfg.seq_len = seq_len
        return cfg, w, ChatTokenizer(os.path.join(MODEL_DIR, tk), cfg.vocab_size)
    return cfg, w, Tokenizer(os.path.join(MODEL_DIR, tk), cfg.vocab_size)


class Config:
    def __init__(self, dim, hidden_dim, n_layers, n_heads, n_kv_heads, vocab_size, seq_len):
        self.dim, self.hidden_dim, self.n_layers = dim, hidden_dim, n_layers
        self.n_heads, self.n_kv_heads = n_heads, n_kv_heads
        self.shared = vocab_size > 0
        self.vocab_size, self.seq_len = abs(vocab_size), seq_len
        self.head_size = dim // n_heads
        self.kv_dim = dim * n_kv_heads // n_heads
        self.kv_mul = n_heads // n_kv_heads
        self.eps, self.theta = 1e-5, 10000.0         # llama2.c's; load_hf sets the model's

    def __repr__(self):
        return (f"dim={self.dim} hidden={self.hidden_dim} layers={self.n_layers} heads={self.n_heads} "
                f"kv_heads={self.n_kv_heads} vocab={self.vocab_size} seq={self.seq_len}")


def load_checkpoint(path=None):
    path = path or os.path.join(MODEL_DIR, "stories260K.bin")
    raw = open(path, "rb").read()
    cfg = Config(*struct.unpack("7i", raw[:28]))
    f = np.frombuffer(raw[28:], dtype=np.float32)
    d, h, L, hs = cfg.dim, cfg.hidden_dim, cfg.n_layers, cfg.head_size
    off = 0

    def take(*shape):
        nonlocal off
        n = int(np.prod(shape))
        a = f[off:off + n].reshape(shape).copy()
        off += n
        return a

    w = {}
    w["emb"] = take(cfg.vocab_size, d)
    w["rms_att"] = take(L, d)
    w["wq"] = take(L, d, d)                       # [layer, out, in]
    w["wk"] = take(L, cfg.kv_dim, d)
    w["wv"] = take(L, cfg.kv_dim, d)
    w["wo"] = take(L, d, d)
    w["rms_ffn"] = take(L, d)
    w["w1"] = take(L, h, d)
    w["w2"] = take(L, d, h)
    w["w3"] = take(L, h, d)
    w["rms_final"] = take(d)
    off += cfg.seq_len * hs // 2 * 2              # legacy freq_cis_real/imag
    w["wcls"] = w["emb"] if cfg.shared else take(cfg.vocab_size, d)
    return cfg, w


def read_safetensors(path):
    """name -> float32 array, without the safetensors package (8-byte header length, JSON
    header, raw little-endian data)"""
    import json
    raw = open(path, "rb").read()
    n = struct.unpack("<Q", raw[:8])[0]
    hdr = json.loads(raw[8:8 + n])
    base = 8 + n
    dt = {"F32": np.float32, "F16": np.float16, "BF16": None}
    out = {}
    for k, v in hdr.items():
        if k == "__metadata__":
            continue
        a, b = v["data_offsets"]
        buf = raw[base + a:base + b]
        if v["dtype"] == "BF16":
            x = (np.frombuffer(buf, np.uint16).astype(np.uint32) << 16).view(np.float32)
        else:
            x = np.frombuffer(buf, dt[v["dtype"]]).astype(np.float32)
        out[k] = x.reshape(v["shape"])
    return out


def load_hf(path, seq_len=512):
    """A Hugging Face LlamaForCausalLM / MistralForCausalLM directory -> (Config, weights) in
    this file's layout.  HF applies RoPE to the pairs (i, i + head/2) ("rotate_half"),
    llama2.c to (2i, 2i + 1); the q and k rows are permuted per head into the llama2.c order
    (the same permutation llama2.c's export.py undoes), which leaves q.k unchanged.  The
    sliding window (Mistral) is ignored: it is wider than any context used here."""
    import json
    hc = json.load(open(os.path.join(path, "config.json")))
    t = read_safetensors(os.path.join(path, "model.safetensors"))
    d, L = hc["hidden_size"], hc["num_hidden_layers"]
    nh, nkv = hc["num_attention_heads"], hc.get("num_key_value_heads", hc["num_attention_heads"])
    tied = hc.get("tie_word_embeddings", False)
    V = hc["vocab_size"]
    cfg = Config(d, hc["intermediate_size"], L, nh, nkv, V if tied else -V, seq_len)
    cfg.eps, cfg.theta = float(hc.get("rms_norm_eps", 1e-6)), float(hc.get("rope_theta", 10000.0))
    hs = cfg.head_size

    def perm(Wm, heads):          # per head: new row 2i = old i, 2i + 1 = old i + hs/2
        Wm = Wm.reshape(heads, 2, hs // 2, -1).transpose(0, 2, 1, 3)
        return Wm.reshape(heads * hs, -1)

    P = "model.layers.{}."
    st = lambda name: np.stack([t[P.format(l) + name] for l in range(L)])
    w = {"emb": t["model.embed_tokens.weight"],
         "rms_att": st("input_layernorm.weight"),
         "wq": np.stack([perm(t[P.format(l) + "self_attn.q_proj.weight"], nh) for l in range(L)]),
         "wk": np.stack([perm(t[P.format(l) + "self_attn.k_proj.weight"], nkv) for l in range(L)]),
         "wv": st("self_attn.v_proj.weight"), "wo": st("self_attn.o_proj.weight"),
         "rms_ffn": st("post_attention_layernorm.weight"),
         "w1": st("mlp.gate_proj.weight"), "w3": st("mlp.up_proj.weight"),
         "w2": st("mlp.down_proj.weight"), "rms_final": t["model.norm.weight"]}
    w["wcls"] = w["emb"] if tied else t["lm_head.weight"]
    return cfg, w


class HFTokenizer:
    """tokenizer.json through the `tokenizers` package (Minueza: the Llama 2 sentencepiece
    vocabulary plus <|im_end|> = 32000, <|im_start|> = 32001; no BOS by default)."""

    def __init__(self, path):
        import json
        from tokenizers import Tokenizer as T
        self.t = T.from_file(os.path.join(path, "tokenizer.json"))
        tc = json.load(open(os.path.join(path, "tokenizer_config.json")))
        self.template = tc.get("chat_template")
        self.add_bos = tc.get("add_bos_token", True)
        self.eos = self.t.token_to_id(tc.get("eos_token", "</s>"))

    def encode(self, text, bos=None):
        ids = self.t.encode(text, add_special_tokens=False).ids
        bos = self.add_bos if bos is None else bos
        return ([1] if bos else []) + ids

    def chat(self, question):
        """the chat template (ChatML) with one user turn and the generation prompt"""
        return self.encode(f"<|im_start|>user\n{question}<|im_end|>\n<|im_start|>assistant\n")

    def decode(self, toks):
        return self.t.decode(list(toks), skip_special_tokens=False)


class Tokenizer:
    byte_offset = 3               # id of byte-fallback token <0x00> (llama2.c's tokenizers)

    def __init__(self, path=None, vocab_size=512):
        path = path or os.path.join(MODEL_DIR, "tok512.bin")
        raw = open(path, "rb").read()
        self.max_len = struct.unpack("i", raw[:4])[0]
        p = 4
        self.vocab, self.scores = [], []
        for _ in range(vocab_size):
            s, n = struct.unpack("fi", raw[p:p + 8]); p += 8
            self.vocab.append(raw[p:p + n]); p += n
            self.scores.append(s)
        self.lookup = {t: i for i, t in enumerate(self.vocab)}

    def piece(self, prev, tok):
        b = self.vocab[tok]
        if prev == 1 and b.startswith(b" "):
            b = b[1:]
        if b.startswith(b"<0x") and b.endswith(b">") and len(b) == 6:
            b = bytes([int(b[3:5], 16)])
        return b

    def decode(self, toks):
        out, prev = b"", 1
        for t in toks:
            out += self.piece(prev, t)
            prev = t
        return out.decode("utf-8", "replace")

    def encode(self, text, bos=True):
        # llama2.c's greedy BPE merge by score, with the dummy-prefix space
        toks = []
        text = " " + text if text else text
        for cp in text:                     # run.c: a UTF-8 codepoint, else its bytes as fallback tokens
            b = cp.encode("utf-8")
            if b in self.lookup:
                toks.append(self.lookup[b])
            else:
                toks += [ch + self.byte_offset for ch in b]
        while True:
            best, bi, bid = -1e10, -1, -1
            for i in range(len(toks) - 1):
                m = self.vocab[toks[i]] + self.vocab[toks[i + 1]]
                j = self.lookup.get(m)
                if j is not None and self.scores[j] > best:
                    best, bi, bid = self.scores[j], i, j
            if bi < 0:
                break
            toks[bi:bi + 2] = [bid]
        return ([1] if bos else []) + toks


class ChatTokenizer(Tokenizer):
    """gpu/train's tok4096: <|user|> = 3 and <|assistant|> = 4 are single tokens, so the byte-fallback
    tokens are at 5..260; prompt BOS <|user|> question <|assistant|>, the answer ends with EOS (2)"""
    byte_offset = 5
    eos = 2
    USER, ASSISTANT = 3, 4

    def chat(self, question):
        return [1, self.USER] + self.encode(question, bos=False) + [self.ASSISTANT]

    def decode(self, toks):
        return super().decode([t for t in toks if t > 4 or t == 0])


def rope_tables(cfg):
    """cos/sin per (pos, element) exactly as run.c (float32 powf/cosf)."""
    i = np.arange(0, cfg.dim, 2)
    hd = (i % cfg.head_size).astype(np.float32)
    freq = (1.0 / np.power(np.float32(cfg.theta), hd / np.float32(cfg.head_size))).astype(np.float32)
    pos = np.arange(cfg.seq_len, dtype=np.float32)[:, None]
    val = (pos * freq[None, :]).astype(np.float32)
    return np.cos(val).astype(np.float32), np.sin(val).astype(np.float32)   # [seq, dim/2]


class FloatModel:
    """float32 reference, one token at a time with a KV cache (like run.c)."""

    def __init__(self, cfg, w):
        self.cfg, self.w = cfg, w
        self.cos, self.sin = rope_tables(cfg)
        self.reset()

    def reset(self):
        c = self.cfg
        self.kc = np.zeros((c.n_layers, c.seq_len, c.kv_dim), np.float32)
        self.vc = np.zeros((c.n_layers, c.seq_len, c.kv_dim), np.float32)

    def rmsnorm(self, x, g):
        ss = np.float32(np.dot(x, x) / np.float32(len(x)) + np.float32(self.cfg.eps))
        return (g * (x * np.float32(1.0 / np.sqrt(ss)))).astype(np.float32)

    def rope(self, v, pos, n):
        out = v.copy()
        c, s = self.cos[pos, :n // 2], self.sin[pos, :n // 2]
        v0, v1 = v[0:n:2], v[1:n:2]
        out[0:n:2] = v0 * c - v1 * s
        out[1:n:2] = v0 * s + v1 * c
        return out

    def forward(self, token, pos, rec=None):
        c, w = self.cfg, self.w
        hs = c.head_size
        R = rec if rec is not None else {}
        x = w["emb"][token].copy()
        R["emb"] = x.copy()
        for l in range(c.n_layers):
            xb = self.rmsnorm(x, w["rms_att"][l]); R[f"L{l}.attn_norm"] = xb
            R[f"L{l}.attn_norm_n"] = self.rmsnorm(x, np.float32(1.0))
            q = w["wq"][l] @ xb
            k = w["wk"][l] @ xb
            v = w["wv"][l] @ xb
            R[f"L{l}.q"], R[f"L{l}.k"], R[f"L{l}.v"] = q, k, v
            q = self.rope(q, pos, c.dim)
            k = self.rope(k, pos, c.kv_dim)
            R[f"L{l}.q_rope"], R[f"L{l}.k_rope"] = q, k
            self.kc[l, pos], self.vc[l, pos] = k, v
            att_out = np.zeros(c.dim, np.float32)
            att_all, sc_all = [], []
            for h in range(c.n_heads):
                g = h // c.kv_mul
                qh = q[h * hs:(h + 1) * hs]
                K = self.kc[l, :pos + 1, g * hs:(g + 1) * hs]
                V = self.vc[l, :pos + 1, g * hs:(g + 1) * hs]
                sc = (K @ qh) / np.float32(np.sqrt(hs))
                e = np.exp(sc - sc.max())
                p = e / e.sum()
                att_all.append(p)
                sc_all.append(sc)
                att_out[h * hs:(h + 1) * hs] = p @ V
            R[f"L{l}.att_p"] = np.concatenate(att_all)
            R[f"L{l}.scores"] = np.concatenate(sc_all)
            R[f"L{l}.att_out"] = att_out
            o = w["wo"][l] @ att_out; R[f"L{l}.wo"] = o
            x = (x + o).astype(np.float32); R[f"L{l}.x_mid"] = x.copy()
            xb = self.rmsnorm(x, w["rms_ffn"][l]); R[f"L{l}.ffn_norm"] = xb
            R[f"L{l}.ffn_norm_n"] = self.rmsnorm(x, np.float32(1.0))
            h1 = w["w1"][l] @ xb
            h3 = w["w3"][l] @ xb
            R[f"L{l}.h1"], R[f"L{l}.h3"] = h1, h3
            hg = (h1 * (1.0 / (1.0 + np.exp(-h1))) * h3).astype(np.float32); R[f"L{l}.swiglu"] = hg
            d = w["w2"][l] @ hg; R[f"L{l}.w2"] = d
            x = (x + d).astype(np.float32); R[f"L{l}.x_out"] = x.copy()
        xf = self.rmsnorm(x, w["rms_final"]); R["final_norm"] = xf
        R["final_norm_n"] = self.rmsnorm(x, np.float32(1.0))
        logits = w["wcls"] @ xf
        R["logits"] = logits
        return logits
