"""Decoder-only Transformer (RoPE, pre-LN) and a parameter-matched LSTM baseline.

Both share the same input embedding: token embedding + multi-hot instrument-family
embedding for instrument-set control tokens (`inst` is a 17-bit mask per position),
and an output head tied to the token embedding.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from .midi_io import N_FAM


@dataclass
class ModelConfig:
    vocab: int
    d_model: int = 512
    n_layers: int = 8
    n_heads: int = 8
    d_ff: int = 2048
    dropout: float = 0.1
    max_len: int = 1024
    arch: str = "transformer"  # or "lstm"
    lstm_hidden: int = 1024
    lstm_layers: int = 3


class InputEmbedding(nn.Module):
    def __init__(self, vocab, d):
        super().__init__()
        self.tok = nn.Embedding(vocab, d)
        self.fam = nn.Parameter(torch.zeros(N_FAM, d))
        nn.init.normal_(self.tok.weight, std=0.02)
        nn.init.normal_(self.fam, std=0.02)
        self.register_buffer("bits", 2 ** torch.arange(N_FAM, dtype=torch.int32), persistent=False)

    def forward(self, ids, inst):
        x = self.tok(ids)
        mh = ((inst.unsqueeze(-1) & self.bits) != 0).to(x.dtype)  # (B,T,17)
        return x + mh @ self.fam.to(x.dtype)


def rope_cache(T, dh, device, base=10000.0):
    inv = 1.0 / (base ** (torch.arange(0, dh, 2, device=device).float() / dh))
    t = torch.arange(T, device=device).float()
    fr = torch.outer(t, inv)
    return torch.cos(fr), torch.sin(fr)


def apply_rope(x, cos, sin):  # x: (B,H,T,dh)
    x1, x2 = x[..., 0::2], x[..., 1::2]
    c, s = cos[None, None].to(x.dtype), sin[None, None].to(x.dtype)
    out = torch.stack([x1 * c - x2 * s, x1 * s + x2 * c], dim=-1)
    return out.flatten(-2)


class Block(nn.Module):
    def __init__(self, c: ModelConfig):
        super().__init__()
        self.h, self.dh = c.n_heads, c.d_model // c.n_heads
        self.ln1, self.ln2 = nn.LayerNorm(c.d_model), nn.LayerNorm(c.d_model)
        self.qkv = nn.Linear(c.d_model, 3 * c.d_model)
        self.proj = nn.Linear(c.d_model, c.d_model)
        self.ff = nn.Sequential(nn.Linear(c.d_model, c.d_ff), nn.GELU(), nn.Linear(c.d_ff, c.d_model))
        self.drop = nn.Dropout(c.dropout)
        self.p = c.dropout

    def forward(self, x, cos, sin, cache=None, t0=0):
        B, T, D = x.shape
        q, k, v = self.qkv(self.ln1(x)).view(B, T, 3, self.h, self.dh).permute(2, 0, 3, 1, 4)
        q, k = apply_rope(q, cos[t0:t0 + T], sin[t0:t0 + T]), apply_rope(k, cos[t0:t0 + T], sin[t0:t0 + T])
        if cache is not None:
            ck, cv = cache
            ck[:, :, t0:t0 + T] = k
            cv[:, :, t0:t0 + T] = v
            k, v = ck[:, :, :t0 + T], cv[:, :, :t0 + T]
            causal = T > 1
            if causal and t0 > 0:
                raise ValueError("chunked prefill with existing cache not supported")
        else:
            causal = True
        a = F.scaled_dot_product_attention(q, k, v, is_causal=causal,
                                           dropout_p=self.p if self.training else 0.0)
        x = x + self.drop(self.proj(a.transpose(1, 2).reshape(B, T, D)))
        x = x + self.drop(self.ff(self.ln2(x)))
        return x


class MusicTransformer(nn.Module):
    def __init__(self, c: ModelConfig):
        super().__init__()
        self.c = c
        self.emb = InputEmbedding(c.vocab, c.d_model)
        self.drop = nn.Dropout(c.dropout)
        self.blocks = nn.ModuleList([Block(c) for _ in range(c.n_layers)])
        self.ln = nn.LayerNorm(c.d_model)
        cos, sin = rope_cache(c.max_len, c.d_model // c.n_heads, "cpu")
        self.register_buffer("cos", cos, persistent=False)
        self.register_buffer("sin", sin, persistent=False)
        self.apply(self._init)
        for b in self.blocks:  # GPT-2 style scaled init of residual projections
            nn.init.normal_(b.proj.weight, std=0.02 / math.sqrt(2 * c.n_layers))
            nn.init.normal_(b.ff[2].weight, std=0.02 / math.sqrt(2 * c.n_layers))

    @staticmethod
    def _init(m):
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, std=0.02)
            nn.init.zeros_(m.bias)

    def hidden(self, ids, inst, caches=None, t0=0):
        x = self.drop(self.emb(ids, inst))
        for i, b in enumerate(self.blocks):
            x = b(x, self.cos, self.sin, None if caches is None else caches[i], t0)
        return self.ln(x)

    def forward(self, ids, inst, caches=None, t0=0):
        return self.hidden(ids, inst, caches, t0) @ self.emb.tok.weight.T

    def new_cache(self, B, device, dtype):
        c = self.c
        return [(torch.zeros(B, c.n_heads, c.max_len, c.d_model // c.n_heads, device=device, dtype=dtype),
                 torch.zeros(B, c.n_heads, c.max_len, c.d_model // c.n_heads, device=device, dtype=dtype))
                for _ in range(c.n_layers)]


class MusicLSTM(nn.Module):
    def __init__(self, c: ModelConfig):
        super().__init__()
        self.c = c
        self.emb = InputEmbedding(c.vocab, c.d_model)
        self.drop = nn.Dropout(c.dropout)
        self.lstm = nn.LSTM(c.d_model, c.lstm_hidden, c.lstm_layers, batch_first=True,
                            dropout=c.dropout if c.lstm_layers > 1 else 0.0)
        self.out = nn.Linear(c.lstm_hidden, c.d_model)
        self.ln = nn.LayerNorm(c.d_model)

    def hidden(self, ids, inst, caches=None, t0=0):
        x = self.drop(self.emb(ids, inst))
        state = None if caches is None or t0 == 0 else caches["state"]
        y, state = self.lstm(x, state)
        if caches is not None:
            caches["state"] = state
        return self.ln(self.out(self.drop(y)))

    def forward(self, ids, inst, caches=None, t0=0):
        return self.hidden(ids, inst, caches, t0) @ self.emb.tok.weight.T

    def new_cache(self, B, device, dtype):
        return {"state": None}


def amp_dtype():
    """bf16 on GPUs with native support (compute capability >= 8.0, e.g. RTX 3060); fp16 otherwise
    (e.g. Kaggle T4/P100). Training with fp16 uses a GradScaler."""
    import os
    if os.environ.get("TAHC_AMP") == "fp16":  # testing override
        return torch.float16
    major, _ = torch.cuda.get_device_capability()
    return torch.bfloat16 if major >= 8 else torch.float16


def build_model(c: ModelConfig):
    return MusicTransformer(c) if c.arch == "transformer" else MusicLSTM(c)


def n_params(m):
    return sum(p.numel() for p in m.parameters())
