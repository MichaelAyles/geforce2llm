"""llama2.c checkpoint + tokenizer loading, and the float32 reference forward pass.

The reference follows karpathy/llama2.c run.c line for line (same op order, float32,
rmsnorm eps 1e-5, RoPE with freq = 10000^(-(i % head_size)/head_size)).  Every
intermediate the GPU version also produces is recorded under the same name, so the two
can be compared op by op (and, later, against values read back from the real card).

Model files are not in the repository: point LLM_MODEL_DIR (default: the scratchpad
used when this was written) at a directory holding stories260K.bin and tok512.bin from
https://huggingface.co/karpathy/tinyllamas/tree/main/stories260K
"""
import os
import struct
import numpy as np

MODEL_DIR = os.environ.get("LLM_MODEL_DIR", "/tmp/claude-1000/s/175030371435/scratchpad/dl")


class Config:
    def __init__(self, dim, hidden_dim, n_layers, n_heads, n_kv_heads, vocab_size, seq_len):
        self.dim, self.hidden_dim, self.n_layers = dim, hidden_dim, n_layers
        self.n_heads, self.n_kv_heads = n_heads, n_kv_heads
        self.shared = vocab_size > 0
        self.vocab_size, self.seq_len = abs(vocab_size), seq_len
        self.head_size = dim // n_heads
        self.kv_dim = dim * n_kv_heads // n_heads
        self.kv_mul = n_heads // n_kv_heads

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


class Tokenizer:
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
        for ch in text.encode("utf-8"):
            b = bytes([ch])
            toks.append(self.lookup[b] if b in self.lookup else ch + 3)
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


def rope_tables(cfg):
    """cos/sin per (pos, element) exactly as run.c (float32 powf/cosf)."""
    i = np.arange(0, cfg.dim, 2)
    hd = (i % cfg.head_size).astype(np.float32)
    freq = (1.0 / np.power(np.float32(10000.0), hd / np.float32(cfg.head_size))).astype(np.float32)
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

    @staticmethod
    def rmsnorm(x, g):
        ss = np.float32(np.dot(x, x) / np.float32(len(x)) + np.float32(1e-5))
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
