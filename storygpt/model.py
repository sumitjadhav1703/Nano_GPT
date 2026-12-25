"""The version 2 story model: the Qwen3 decoder design with tied embeddings."""

from dataclasses import dataclass
import math

import torch
from torch import nn
from torch.nn import functional as F

from .tokenizer import END, PAD


@dataclass(frozen=True)
class Config:
    vocab_size: int = 4096
    context: int = 512
    width: int = 512
    layers: int = 10
    heads: int = 8
    hidden: int = 1344
    rope_theta: float = 10000.0
    norm_eps: float = 1e-6
    kv_heads: int | None = None  # grouped-query attention; None means one key and value head per query head
    tied: bool = True  # False gives a separate output head, MaxText's default logits_dense

    def __post_init__(self):
        if self.width % self.heads:
            raise ValueError(f"width {self.width} is not divisible by heads {self.heads}")
        if self.kv_heads is not None and not (0 < self.kv_heads <= self.heads and self.heads % self.kv_heads == 0):
            raise ValueError(f"heads {self.heads} cannot share {self.kv_heads} key and value heads")
        if self.head_dim % 2:
            raise ValueError(f"head dimension {self.head_dim} must be even for rotary positions")

    @property
    def head_dim(self):
        return self.width // self.heads

    @property
    def num_kv_heads(self):
        return self.kv_heads or self.heads


class RMSNorm(nn.Module):
    def __init__(self, size, eps):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(size))
        self.eps = eps

    def forward(self, x):
        # Squares overflow fp16, so autocast must not touch this.
        with torch.autocast(x.device.type, enabled=False):
            x = x.float()
            return self.weight * x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)


def rotate(x, cos, sin):
    first, second = x.chunk(2, -1)
    return x * cos + torch.cat((-second, first), -1) * sin


class Attention(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.head_dim = config.head_dim
        self.q_proj = nn.Linear(config.width, config.width, bias=False)
        self.k_proj = nn.Linear(config.width, config.num_kv_heads * config.head_dim, bias=False)
        self.v_proj = nn.Linear(config.width, config.num_kv_heads * config.head_dim, bias=False)
        self.o_proj = nn.Linear(config.width, config.width, bias=False)
        self.q_norm = RMSNorm(config.head_dim, config.norm_eps)
        self.k_norm = RMSNorm(config.head_dim, config.norm_eps)

    def forward(self, x, cos, sin, cache, index, mask):
        batch, length, width = x.shape
        q, k, v = (project(x).view(batch, length, -1, self.head_dim).transpose(1, 2)
                   for project in (self.q_proj, self.k_proj, self.v_proj))
        q, k = rotate(self.q_norm(q), cos, sin), rotate(self.k_norm(k), cos, sin)
        if cache is not None:
            if cache[index] is not None:
                k, v = (torch.cat(pair, 2) for pair in zip(cache[index], (k, v)))
                # Each new token sees the whole cache and the new tokens up to itself.
                past = k.size(2) - length
                mask = torch.ones(length, k.size(2), dtype=torch.bool, device=x.device).tril(past)
            cache[index] = k, v
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, is_causal=mask is None,
                                           enable_gqa=k.size(1) != q.size(1))
        return self.o_proj(y.transpose(1, 2).reshape(batch, length, width))


class MLP(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.gate_proj = nn.Linear(config.width, config.hidden, bias=False)
        self.up_proj = nn.Linear(config.width, config.hidden, bias=False)
        self.down_proj = nn.Linear(config.hidden, config.width, bias=False)

    def forward(self, x):
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class Block(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.input_layernorm = RMSNorm(config.width, config.norm_eps)
        self.self_attn = Attention(config)
        self.post_attention_layernorm = RMSNorm(config.width, config.norm_eps)
        self.mlp = MLP(config)

    def forward(self, x, cos, sin, cache, index, mask):
        x = x + self.self_attn(self.input_layernorm(x), cos, sin, cache, index, mask)
        return x + self.mlp(self.post_attention_layernorm(x))


class StoryGPT(nn.Module):
    """Module names follow Hugging Face Qwen3, so weights can be compared one to one."""

    def __init__(self, config):
        super().__init__()
        self.config = config
        self.embed_tokens = nn.Embedding(config.vocab_size, config.width)
        self.layers = nn.ModuleList(Block(config) for _ in range(config.layers))
        self.norm = RMSNorm(config.width, config.norm_eps)
        if not config.tied:
            self.lm_head = nn.Linear(config.width, config.vocab_size, bias=False)
        frequencies = config.rope_theta ** (-torch.arange(0, config.head_dim, 2).float() / config.head_dim)
        angles = torch.outer(torch.arange(config.context).float(), frequencies).repeat(1, 2)
        self.register_buffer("cos", angles.cos(), persistent=False)
        self.register_buffer("sin", angles.sin(), persistent=False)
        for name, parameter in self.named_parameters():
            if parameter.ndim == 2:
                residual = name.endswith(("o_proj.weight", "down_proj.weight"))
                nn.init.normal_(parameter, std=0.02 / math.sqrt(2 * config.layers) if residual else 0.02)

    def new_cache(self):
        """An empty cache. Every forward call that receives it appends its tokens."""
        return [None] * self.config.layers

    def forward(self, tokens, cache=None, segments=None):
        """Segments, when given, number the packed documents of each row: a token sees only its own document."""
        start = cache[0][0].size(2) if cache and cache[0] is not None else 0
        stop = start + tokens.size(1)
        if stop > self.config.context:
            raise ValueError(f"{stop} tokens do not fit the {self.config.context}-token context")
        mask = None
        if segments is not None:
            if cache is not None:
                raise ValueError("segments are for packed training rows and do not work with a cache")
            causal = torch.ones(tokens.size(1), tokens.size(1), dtype=torch.bool, device=tokens.device).tril()
            mask = (segments[:, None, :, None] == segments[:, None, None, :]) & causal
        x = self.embed_tokens(tokens)
        cos, sin = self.cos[start:stop], self.sin[start:stop]
        for index, layer in enumerate(self.layers):
            x = layer(x, cos, sin, cache, index, mask)
        return F.linear(self.norm(x), (self.embed_tokens if self.config.tied else self.lm_head).weight)


def segments(rows):
    """Number the documents of packed rows: a new one starts after each END."""
    ends = (rows == END).long()
    return ends.cumsum(1) - ends


def summed_loss(model, rows, documents=False):
    """Return the summed cross entropy of packed rows and the number of non-pad targets.

    With documents, each token attends only to its own document (version 3 corpus rows)."""
    rows = rows.long()
    targets = rows[:, 1:].flatten()
    inputs = rows[:, :-1]
    logits = model(inputs, segments=segments(inputs) if documents else None).flatten(0, 1).float()
    return F.cross_entropy(logits, targets, ignore_index=PAD, reduction="sum"), (targets != PAD).sum()
