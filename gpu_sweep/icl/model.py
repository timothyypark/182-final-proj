"""ResNet image encoder + causal Transformer, ported from
google-deepmind/emergent_in_context_learning (Chan et al. 2022), the model
used by Singh et al. (2023).

Tokens: [img_1, label_1, ..., img_8, label_8, img_query]  (17 tokens)
The prediction is read from the last position.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------- ResNet ----
class Bottleneck(nn.Module):
    """ResNet-v1 bottleneck block (haiku BlockV1, bottleneck=True)."""

    def __init__(self, c_in, c_out, stride, use_projection):
        super().__init__()
        mid = c_out // 4
        self.proj = None
        if use_projection:
            self.proj = nn.Sequential(
                nn.Conv2d(c_in, c_out, 1, stride=stride, bias=False), nn.BatchNorm2d(c_out))
        self.conv0 = nn.Conv2d(c_in, mid, 1, bias=False)
        self.bn0 = nn.BatchNorm2d(mid)
        self.conv1 = nn.Conv2d(mid, mid, 3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(mid)
        self.conv2 = nn.Conv2d(mid, c_out, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(c_out)
        nn.init.zeros_(self.bn2.weight)

    def forward(self, x):
        shortcut = x if self.proj is None else self.proj(x)
        out = F.relu(self.bn0(self.conv0(x)))
        out = F.relu(self.bn1(self.conv1(out)))
        out = self.bn2(self.conv2(out))
        return F.relu(out + shortcut)


class SimpleResNet(nn.Module):
    """blocks (2,2,2,2), channels (16,32,32,emb_dim), strides (1,2,2,2)."""

    def __init__(self, emb_dim=64, blocks=(2, 2, 2, 2), channels=(16, 32, 32, None),
                 strides=(1, 2, 2, 2)):
        super().__init__()
        channels = tuple(c if c is not None else emb_dim for c in channels)
        self.stem = nn.Sequential(
            nn.Conv2d(1, 64, 7, stride=2, padding=3, bias=False), nn.BatchNorm2d(64),
            nn.ReLU(), nn.MaxPool2d(3, stride=2, padding=1))
        layers, c_in = [], 64
        for n, c, s in zip(blocks, channels, strides):
            for i in range(n):
                layers.append(Bottleneck(c_in, c, s if i == 0 else 1, use_projection=(i == 0)))
                c_in = c
        self.blocks = nn.Sequential(*layers)

    def forward(self, x):
        return self.blocks(self.stem(x)).mean(dim=(2, 3))


# ----------------------------------------------------------- Transformer ----
def lecun_trunc_normal_(w):
    std = 1.0 / math.sqrt(w.shape[1])
    nn.init.trunc_normal_(w, std=std, a=-2 * std, b=2 * std)


class Block(nn.Module):
    """Pre-LN causal block. Weight matrices are stored as separate bias-free-
    shaped nn.Linear modules so each is its own 2D matrix for the optimizer."""

    def __init__(self, d, n_heads, widening=4):
        super().__init__()
        self.n_heads = n_heads
        self.ln1 = nn.LayerNorm(d)
        self.q = nn.Linear(d, d)
        self.k = nn.Linear(d, d)
        self.v = nn.Linear(d, d)
        self.o = nn.Linear(d, d)
        self.ln2 = nn.LayerNorm(d)
        self.fc1 = nn.Linear(d, widening * d)
        self.fc2 = nn.Linear(widening * d, d)
        for m in (self.q, self.k, self.v, self.o, self.fc1, self.fc2):
            lecun_trunc_normal_(m.weight)
            nn.init.zeros_(m.bias)

    def forward(self, x):
        b, s, d = x.shape
        h = self.ln1(x)
        split = lambda t: t.view(b, s, self.n_heads, d // self.n_heads).transpose(1, 2)
        a = F.scaled_dot_product_attention(split(self.q(h)), split(self.k(h)), split(self.v(h)),
                                           is_causal=True)
        x = x + self.o(a.transpose(1, 2).reshape(b, s, d))
        return x + self.fc2(F.gelu(self.fc1(self.ln2(x))))


def positional_encodings(seq_len, d, max_time=30.0):
    pos = torch.arange(seq_len, dtype=torch.float32)
    inv = 1.0 / (max_time ** (torch.arange(0, d, 2, dtype=torch.float32) / d))
    ang = pos[:, None] * inv[None]
    return torch.cat([ang.sin(), ang.cos()], dim=-1)


class ICLTransformer(nn.Module):
    def __init__(self, n_labels=1600, d=64, n_layers=3, n_heads=8, context_len=8):
        super().__init__()
        self.encoder = SimpleResNet(d)
        self.label_emb = nn.Parameter(torch.empty(n_labels, d))
        nn.init.trunc_normal_(self.label_emb, std=0.02)
        self.blocks = nn.ModuleList([Block(d, n_heads) for _ in range(n_layers)])
        self.ln_f = nn.LayerNorm(d)
        self.head = nn.Linear(d, n_labels)
        lecun_trunc_normal_(self.head.weight)
        nn.init.zeros_(self.head.bias)
        self.register_buffer("pos", positional_encodings(2 * context_len + 1, d), persistent=False)

    def forward(self, images, labels):
        """images [B, S, 1, H, W]; labels [B, S] (the last label is never read)."""
        b, s = labels.shape
        h_img = self.encoder(images.flatten(0, 1).contiguous(memory_format=torch.channels_last)).view(b, s, -1)
        h_lab = self.label_emb[labels[:, :-1]]
        x = torch.empty(b, 2 * s - 1, h_img.shape[-1], device=h_img.device, dtype=h_img.dtype)
        x[:, 0::2] = h_img
        x[:, 1::2] = h_lab
        x = x + self.pos
        for blk in self.blocks:
            x = blk(x)
        return self.head(self.ln_f(x[:, -1]))

    def param_groups(self):
        """Split parameters into the group under study and everything else.

        'matrices': the 2D weight matrices inside the Transformer blocks
                    (q, k, v, o, fc1, fc2) -- the optimizer being compared.
        'rest':     ResNet encoder, label embeddings, LayerNorms, biases and
                    the output head -- always trained with the same Adam setup.
        """
        matrices = [p for n, p in self.blocks.named_parameters() if p.ndim == 2]
        ids = {id(p) for p in matrices}
        rest = [p for p in self.parameters() if id(p) not in ids]
        return matrices, rest
