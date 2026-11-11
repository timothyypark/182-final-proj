import math

import torch
from torch import nn
from torch.nn import functional as F


class CausalAttention(nn.Module):
    def __init__(self, width, heads, dropout):
        super().__init__()
        self.heads = heads
        self.dropout = dropout
        self.qkv = nn.Linear(width, 3 * width)
        self.out = nn.Linear(width, width)

    def forward(self, x):
        b, t, d = x.shape
        q, k, v = self.qkv(x).reshape(b, t, 3, self.heads, d // self.heads).unbind(2)
        result = F.scaled_dot_product_attention(
            q.transpose(1, 2),
            k.transpose(1, 2),
            v.transpose(1, 2),
            is_causal=True,
            dropout_p=self.dropout if self.training else 0,
        )
        return self.out(result.transpose(1, 2).reshape(b, t, d))


class Block(nn.Module):
    def __init__(self, width, heads, mlp_dim, dropout):
        super().__init__()
        self.norm1, self.norm2 = nn.LayerNorm(width), nn.LayerNorm(width)
        self.attention = CausalAttention(width, heads, dropout)
        self.mlp = nn.Sequential(
            nn.Linear(width, mlp_dim), nn.GELU(approximate="tanh"), nn.Linear(mlp_dim, width)
        )
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        x = x + self.drop(self.attention(self.norm1(x)))
        return x + self.drop(self.mlp(self.norm2(x)))


class CausalTransformer(nn.Module):
    def __init__(self, width=64, heads=8, layers=3, mlp_dim=256, dropout=0.0, positional_base=30.0):
        super().__init__()
        if width % heads or width % 2:
            raise ValueError("Width must be even and divisible by heads")
        angles = torch.arange(17).float()[:, None] * torch.exp(
            -math.log(positional_base) * torch.arange(0, width, 2) / width
        )
        self.register_buffer("positions", torch.cat([angles.sin(), angles.cos()], dim=-1))
        self.blocks = nn.ModuleList([Block(width, heads, mlp_dim, dropout) for _ in range(layers)])
        self.final_norm = nn.LayerNorm(width)

    def forward(self, tokens, query_only=False):
        # No-context queries retain their original positional encoding.
        positions = self.positions[-1:] if query_only else self.positions[: tokens.shape[1]]
        x = tokens + positions.to(tokens.dtype)
        for block in self.blocks:
            x = block(x)
        return self.final_norm(x)
