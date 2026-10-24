"""Time-independent transport map T: R^{L x D} -> prod of scaled simplices, a small pre-norm transformer.

Every code uses the same trunk; codes differ only in the input layer R^D -> R^d and the output layer R^d -> R^D,
with one softmax per block (scaled by the vertex scale c of the code).
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn


class Block(nn.Module):
    """Pre-norm transformer block with explicit attention (supports forward-mode AD for the JVP)."""

    def __init__(self, d: int, heads: int):
        super().__init__()
        self.h = heads
        self.n1, self.n2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv, self.proj = nn.Linear(d, 3 * d), nn.Linear(d, d)
        self.ff = nn.Sequential(nn.Linear(d, 2 * d), nn.GELU(), nn.Linear(2 * d, d))

    def forward(self, x):
        B, T, d = x.shape
        q, k, v = self.qkv(self.n1(x)).view(B, T, 3, self.h, d // self.h).permute(2, 0, 3, 1, 4)
        att = torch.softmax(q @ k.transpose(-1, -2) / math.sqrt(d // self.h), -1)
        x = x + self.proj((att @ v).transpose(1, 2).reshape(B, T, d))
        return x + self.ff(self.n2(x))


class MapNet(nn.Module):
    def __init__(self, sizes, c: float, L: int, d: int = 128, layers: int = 3, heads: int = 4):
        super().__init__()
        self.sizes, self.c = list(sizes), c
        D = sum(sizes)
        self.inp = nn.Linear(D, d)
        self.pos = nn.Parameter(torch.randn(L, d) * 0.02)
        self.trunk = nn.Sequential(*[Block(d, heads) for _ in range(layers)])
        self.norm = nn.LayerNorm(d)
        self.out = nn.Linear(d, D)

    def logits(self, x):
        h = self.trunk(self.inp(x) + self.pos)
        return torch.split(self.out(self.norm(h)), self.sizes, dim=-1)

    def forward(self, x):
        return torch.cat([self.c * torch.softmax(z, -1) for z in self.logits(x)], -1)


def default_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")
