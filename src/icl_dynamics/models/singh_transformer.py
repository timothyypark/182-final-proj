"""2-layer attention-only Transformer matching Singh et al. (2025).

Separate q, k, v Linear modules per head-group (not fused) so each can be
individually assigned to the treatment optimizer group for Muon.
"""

import math

import torch
from torch import nn
from torch.nn import functional as F


def _lecun_normal_(tensor):
    fan_in = tensor.shape[1] if tensor.ndim >= 2 else tensor.shape[0]
    std = math.sqrt(1.0 / fan_in)
    with torch.no_grad():
        nn.init.trunc_normal_(tensor, mean=0.0, std=std, a=-2 * std, b=2 * std)


class SinghAttention(nn.Module):
    def __init__(self, width, heads):
        super().__init__()
        self.heads = heads
        self.head_dim = width // heads
        self.q = nn.Linear(width, width, bias=False)
        self.k = nn.Linear(width, width, bias=False)
        self.v = nn.Linear(width, width, bias=False)
        self.o = nn.Linear(width, width, bias=False)

    def forward(self, x):
        b, t, d = x.shape
        h, hd = self.heads, self.head_dim
        q = self.q(x).reshape(b, t, h, hd).transpose(1, 2)
        k = self.k(x).reshape(b, t, h, hd).transpose(1, 2)
        v = self.v(x).reshape(b, t, h, hd).transpose(1, 2)
        out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return self.o(out.transpose(1, 2).reshape(b, t, d))


class SinghBlock(nn.Module):
    def __init__(self, width, heads):
        super().__init__()
        self.norm = nn.LayerNorm(width, eps=1e-5)
        self.attention = SinghAttention(width, heads)

    def forward(self, x):
        return x + self.attention(self.norm(x))


class SinghTransformer(nn.Module):
    def __init__(self, width=64, heads=8, layers=2, max_positions=32):
        super().__init__()
        if width % heads or width % 2:
            raise ValueError("Width must be even and divisible by heads")
        self.position_embedding = nn.Linear(max_positions, width, bias=False)
        self.blocks = nn.ModuleList([SinghBlock(width, heads) for _ in range(layers)])
        self.final_norm = nn.LayerNorm(width, eps=1e-5)

    def forward(self, tokens):
        b, t, d = tokens.shape
        pos_onehot = torch.eye(self.position_embedding.in_features, device=tokens.device, dtype=tokens.dtype)[:t]
        x = tokens + self.position_embedding(pos_onehot).unsqueeze(0)
        for block in self.blocks:
            x = block(x)
        return self.final_norm(x)


class SinghClassifier(nn.Module):
    def __init__(self, config, n_labels):
        super().__init__()
        width = config["width"]
        self.feature_proj = nn.Linear(512, width)
        self.label_embedding = nn.Embedding(n_labels, width)
        self.transformer = SinghTransformer(
            width=width,
            heads=config["heads"],
            layers=config["layers"],
            max_positions=config.get("max_positions", 32),
        )
        self.head = nn.Linear(width, n_labels)
        self._init_weights()

    def _init_weights(self):
        _lecun_normal_(self.feature_proj.weight)
        nn.init.zeros_(self.feature_proj.bias)
        nn.init.trunc_normal_(self.label_embedding.weight, std=0.02)
        nn.init.uniform_(
            self.transformer.position_embedding.weight,
            -1.0 / math.sqrt(self.transformer.position_embedding.in_features),
            1.0 / math.sqrt(self.transformer.position_embedding.in_features),
        )
        for block in self.transformer.blocks:
            for m in (block.attention.q, block.attention.k, block.attention.v, block.attention.o):
                _lecun_normal_(m.weight)
            nn.init.ones_(block.norm.weight)
            nn.init.zeros_(block.norm.bias)
        nn.init.ones_(self.transformer.final_norm.weight)
        nn.init.zeros_(self.transformer.final_norm.bias)
        _lecun_normal_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, features, context_labels):
        ctx_feat = self.feature_proj(features[:, :2])
        ctx_lab = self.label_embedding(context_labels)
        query_feat = self.feature_proj(features[:, 2:3])
        tokens = torch.cat([
            ctx_feat[:, 0:1], ctx_lab[:, 0:1],
            ctx_feat[:, 1:2], ctx_lab[:, 1:2],
            query_feat,
        ], dim=1)
        out = self.transformer(tokens)
        return self.head(out[:, -1])
