"""Reference-style bottleneck ResNet V1 with TensorFlow SAME padding."""

import math

import torch
from torch import nn
from torch.nn import functional as F


class SameConv(nn.Conv2d):
    def forward(self, x):
        pads = []
        for size, kernel, stride in reversed(list(zip(x.shape[-2:], self.kernel_size, self.stride))):
            total = max((math.ceil(size / stride) - 1) * stride + kernel - size, 0)
            pads.extend([total // 2, total - total // 2])
        return super().forward(F.pad(x, pads))


def conv(cin, cout, kernel, stride=1):
    return SameConv(cin, cout, kernel, stride=stride, bias=False)


def norm(channels):
    return nn.BatchNorm2d(channels, eps=1e-5, momentum=0.1)


class ResidualBlock(nn.Module):
    def __init__(self, cin, cout, stride, projection):
        super().__init__()
        mid = cout // 4
        self.body = nn.Sequential(
            conv(cin, mid, 1),
            norm(mid),
            nn.ReLU(),
            conv(mid, mid, 3, stride),
            norm(mid),
            nn.ReLU(),
            conv(mid, cout, 1),
            norm(cout),
        )
        self.shortcut = nn.Sequential(conv(cin, cout, 1, stride), norm(cout)) if projection else nn.Identity()
        nn.init.zeros_(self.body[-1].weight)

    def forward(self, x):
        return F.relu(self.body(x) + self.shortcut(x))


class SmallResNet(nn.Module):
    def __init__(self, width=64):
        super().__init__()
        self.stem = nn.Sequential(conv(1, 64, 7, 2), norm(64), nn.ReLU())
        stages = []
        cin = 64
        for cout, stride in zip((16, 32, 32, 64), (1, 2, 2, 2)):
            stages.extend([ResidualBlock(cin, cout, stride, True), ResidualBlock(cout, cout, 1, False)])
            cin = cout
        self.stages = nn.Sequential(*stages)
        self.projection = nn.Identity() if width == 64 else nn.Linear(64, width)

    def forward(self, x):
        x = self.stem(x)
        # SAME pooling: after the stem 105 -> 53, so symmetric padding is exact.
        h, w = x.shape[-2:]
        ph, pw = (math.ceil(h / 2) - 1) * 2 + 3 - h, (math.ceil(w / 2) - 1) * 2 + 3 - w
        x = F.max_pool2d(F.pad(x, (pw // 2, pw - pw // 2, ph // 2, ph - ph // 2), value=-torch.inf), 3, 2)
        return self.projection(self.stages(x).mean((-2, -1)))
