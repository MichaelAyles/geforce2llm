"""llama2.c Transformer (same maths as karpathy/llama2.c model.py and run.c), plus optional
8-bit fake quantisation for quantisation-aware training, and the legacy (version 0) .bin export
that run.c and interface/gpu/sim/model.py read.

Architecture: token embedding shared with the classifier, pre-RMSNorm (eps 1e-5), attention with
interleaved-pair RoPE (theta 10000), SwiGLU FFN, no biases, final RMSNorm.

Fake quantisation (qat=True) mimics what the GeForce2 scheme stores at 8 bits:
  * weights: symmetric per output row, 255 levels (E8 is odd codes -255..255; 8-bit per row here)
  * activations: every matvec input and output, the q/k/v going into attention and the residual
    stream after each add, symmetric per tensor (S8: 255 levels, exact zero), scale from the
    tensor's absmax in the batch
Gradients pass straight through (STE).
"""
import math
import struct
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class ModelArgs:
    dim: int = 384
    n_layers: int = 6
    n_heads: int = 6
    n_kv_heads: int = 6
    vocab_size: int = 4096
    hidden_dim: int = 1024
    max_seq_len: int = 512
    dropout: float = 0.0
    norm_eps: float = 1e-5


QAT = {"on": False, "act_levels": 127, "w_levels": 127}


def fq_act(x):
    if not QAT["on"]:
        return x
    n = QAT["act_levels"]
    s = x.detach().abs().amax().clamp(min=1e-8) / n
    return x + ((x / s).round().clamp(-n, n) * s - x).detach()


def fq_w(w):
    if not QAT["on"]:
        return w
    n = QAT["w_levels"]
    s = w.detach().abs().amax(dim=1, keepdim=True).clamp(min=1e-8) / n
    return w + ((w / s).round() * s - w).detach()


class QLinear(nn.Linear):
    def forward(self, x):
        return fq_act(F.linear(fq_act(x), fq_w(self.weight)))


class RMSNorm(nn.Module):
    def __init__(self, dim, eps):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        x32 = x.float()
        return (x32 * torch.rsqrt(x32.pow(2).mean(-1, keepdim=True) + self.eps)).type_as(x) * self.weight


def precompute_freqs_cis(dim, end, theta=10000.0):
    freqs = 1.0 / (theta ** (torch.arange(0, dim, 2)[: (dim // 2)].float() / dim))
    t = torch.arange(end)
    freqs = torch.outer(t, freqs).float()
    return torch.cos(freqs), torch.sin(freqs)


def apply_rotary_emb(xq, xk, cos, sin):
    # interleaved pairs (x0, x1), (x2, x3), ... as llama2.c / run.c
    def rot(x):
        xr, xi = x.float().reshape(x.shape[:-1] + (-1, 2)).unbind(-1)
        c, s = cos.view(1, cos.shape[0], 1, cos.shape[1]), sin.view(1, sin.shape[0], 1, sin.shape[1])
        o = torch.stack([xr * c - xi * s, xr * s + xi * c], dim=-1).flatten(3)
        return o.type_as(x)
    return rot(xq), rot(xk)


class Attention(nn.Module):
    def __init__(self, a: ModelArgs):
        super().__init__()
        self.n_heads, self.n_kv = a.n_heads, a.n_kv_heads
        self.hd = a.dim // a.n_heads
        self.wq = QLinear(a.dim, a.n_heads * self.hd, bias=False)
        self.wk = QLinear(a.dim, a.n_kv_heads * self.hd, bias=False)
        self.wv = QLinear(a.dim, a.n_kv_heads * self.hd, bias=False)
        self.wo = QLinear(a.n_heads * self.hd, a.dim, bias=False)
        self.dropout = a.dropout

    def forward(self, x, cos, sin):
        B, T, _ = x.shape
        q = self.wq(x).view(B, T, self.n_heads, self.hd)
        k = self.wk(x).view(B, T, self.n_kv, self.hd)
        v = self.wv(x).view(B, T, self.n_kv, self.hd)
        q, k = apply_rotary_emb(q, k, cos, sin)
        q, k = fq_act(q), fq_act(k)
        if self.n_kv != self.n_heads:
            r = self.n_heads // self.n_kv
            k = k.repeat_interleave(r, dim=2)
            v = v.repeat_interleave(r, dim=2)
        q, k, v = (t.transpose(1, 2) for t in (q, k, v))
        o = F.scaled_dot_product_attention(q, k, v, dropout_p=self.dropout if self.training else 0.0, is_causal=True)
        o = fq_act(o.transpose(1, 2).contiguous().view(B, T, -1))
        return self.wo(o)


class FeedForward(nn.Module):
    def __init__(self, a: ModelArgs):
        super().__init__()
        self.w1 = QLinear(a.dim, a.hidden_dim, bias=False)
        self.w2 = QLinear(a.hidden_dim, a.dim, bias=False)
        self.w3 = QLinear(a.dim, a.hidden_dim, bias=False)

    def forward(self, x):
        return self.w2(fq_act(F.silu(self.w1(x)) * self.w3(x)))


class Block(nn.Module):
    def __init__(self, a: ModelArgs):
        super().__init__()
        self.attention = Attention(a)
        self.feed_forward = FeedForward(a)
        self.attention_norm = RMSNorm(a.dim, a.norm_eps)
        self.ffn_norm = RMSNorm(a.dim, a.norm_eps)

    def forward(self, x, cos, sin):
        h = fq_act(x + self.attention(self.attention_norm(x), cos, sin))
        return fq_act(h + self.feed_forward(self.ffn_norm(h)))


class Transformer(nn.Module):
    def __init__(self, a: ModelArgs):
        super().__init__()
        self.params = a
        self.tok_embeddings = nn.Embedding(a.vocab_size, a.dim)
        self.layers = nn.ModuleList([Block(a) for _ in range(a.n_layers)])
        self.norm = RMSNorm(a.dim, a.norm_eps)
        self.output = nn.Linear(a.dim, a.vocab_size, bias=False)
        self.tok_embeddings.weight = self.output.weight
        cos, sin = precompute_freqs_cis(a.dim // a.n_heads, a.max_seq_len)
        self.register_buffer("freqs_cos", cos, persistent=False)
        self.register_buffer("freqs_sin", sin, persistent=False)
        self.apply(self._init)
        for n, p in self.named_parameters():
            if n.endswith("w3.weight") or n.endswith("wo.weight"):
                nn.init.normal_(p, 0.0, 0.02 / math.sqrt(2 * a.n_layers))

    def _init(self, m):
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, 0.0, 0.02)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, 0.0, 0.02)

    def forward(self, tokens, targets=None, mask=None):
        B, T = tokens.shape
        h = fq_act(self.tok_embeddings(tokens))
        cos, sin = self.freqs_cos[:T], self.freqs_sin[:T]
        for layer in self.layers:
            h = layer(h, cos, sin)
        h = self.norm(h)
        logits = F.linear(fq_act(h), fq_w(self.output.weight))
        if targets is None:
            return logits
        loss = F.cross_entropy(logits.float().view(-1, logits.size(-1)), targets.reshape(-1), reduction="none")
        if mask is None:
            return logits, loss.mean()
        m = mask.reshape(-1).float()
        return logits, (loss * m).sum() / m.sum().clamp(min=1)

    def num_params(self):
        return sum(p.numel() for p in self.parameters())

    def configure_optimizer(self, wd, lr, betas):
        decay = [p for n, p in self.named_parameters() if p.dim() >= 2]
        nodecay = [p for n, p in self.named_parameters() if p.dim() < 2]
        return torch.optim.AdamW([{"params": decay, "weight_decay": wd}, {"params": nodecay, "weight_decay": 0.0}],
                                 lr=lr, betas=betas, fused=True)

    @torch.no_grad()
    def generate(self, ids, max_new, stop=(1, 2)):
        for _ in range(max_new):
            x = ids[:, -self.params.max_seq_len:]
            nxt = self(x)[:, -1].argmax(-1, keepdim=True)
            ids = torch.cat([ids, nxt], 1)
            if nxt.item() in stop:
                break
        return ids


def legacy_export(model, path):
    """llama2.c version-0 .bin: 7 int32 header then float32 weights; positive vocab = shared classifier."""
    p = model.params
    out = open(path, "wb")
    out.write(struct.pack("iiiiiii", p.dim, p.hidden_dim, p.n_layers, p.n_heads, p.n_kv_heads,
                          p.vocab_size, p.max_seq_len))

    def w(t):
        out.write(t.detach().cpu().float().contiguous().numpy().tobytes())

    w(model.tok_embeddings.weight)
    for name in ("attention_norm", "attention.wq", "attention.wk", "attention.wv", "attention.wo",
                 "ffn_norm", "feed_forward.w1", "feed_forward.w2", "feed_forward.w3"):
        for layer in model.layers:
            w(layer.get_submodule(name).weight)
    w(model.norm.weight)
    w(model.freqs_cos[:p.max_seq_len])
    w(model.freqs_sin[:p.max_seq_len])
    out.close()
