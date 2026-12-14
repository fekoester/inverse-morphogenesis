"""Small ResNet encoder for 1-channel images (no torchvision dependency)."""
from __future__ import annotations

import torch
import torch.nn as nn


class BasicBlock(nn.Module):
    def __init__(self, cin, cout, stride=1):
        super().__init__()
        self.c1 = nn.Conv2d(cin, cout, 3, stride, 1, bias=False)
        self.b1 = nn.BatchNorm2d(cout)
        self.c2 = nn.Conv2d(cout, cout, 3, 1, 1, bias=False)
        self.b2 = nn.BatchNorm2d(cout)
        self.act = nn.ReLU(inplace=True)
        self.short = None
        if stride != 1 or cin != cout:
            self.short = nn.Sequential(nn.Conv2d(cin, cout, 1, stride, bias=False), nn.BatchNorm2d(cout))

    def forward(self, x):
        y = self.act(self.b1(self.c1(x)))
        y = self.b2(self.c2(y))
        s = x if self.short is None else self.short(x)
        return self.act(y + s)


class ResNetEncoder(nn.Module):
    """ResNet-18 layout ([2,2,2,2] blocks). width=64 gives ~11M parameters."""

    def __init__(self, out_dim=128, width=64, blocks=(2, 2, 2, 2), in_ch=1):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(in_ch, width, 5, 2, 2, bias=False), nn.BatchNorm2d(width), nn.ReLU(inplace=True))
        layers = []
        c = width
        for i, n in enumerate(blocks):
            cout = width * 2 ** i
            for j in range(n):
                layers.append(BasicBlock(c, cout, stride=2 if (j == 0 and i > 0) else 1))
                c = cout
        self.layers = nn.Sequential(*layers)
        self.head = nn.Sequential(nn.Flatten(), nn.Linear(c, 256), nn.GELU(), nn.Linear(256, out_dim))
        self.pool = nn.AdaptiveAvgPool2d(1)

    def forward(self, x):
        return self.head(self.pool(self.layers(self.stem(x))))


class NPE(nn.Module):
    def __init__(self, dim, ctx_dim=128, enc_width=64, flow_layers=8, bins=8, flow_hidden=256):
        super().__init__()
        from .flows import ConditionalNSF
        self.encoder = ResNetEncoder(out_dim=ctx_dim, width=enc_width)
        self.flow = ConditionalNSF(dim, ctx_dim, flow_layers, bins, flow_hidden)

    def log_prob(self, z, x):
        return self.flow.log_prob_z(z, self.encoder(x))

    @torch.no_grad()
    def sample(self, n, x):
        return self.flow.sample_z(n, self.encoder(x))
