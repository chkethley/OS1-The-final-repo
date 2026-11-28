"""The Lint character Transformer. The defaults are the original nursery model."""

from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

C, D, H, L = 96, 320, 5, 4


@dataclass(frozen=True)
class ModelConfig:
    context: int = C
    width: int = D
    heads: int = H
    layers: int = L

    def __post_init__(self):
        for name, value in vars(self).items():
            if type(value) is not int or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if self.width % self.heads:
            raise ValueError("width must be divisible by heads")


class Block(nn.Module):
    def __init__(self, config=ModelConfig()):
        super().__init__()
        width = config.width
        self.heads = config.heads
        self.n1 = nn.LayerNorm(width)
        self.n2 = nn.LayerNorm(width)
        self.qkv = nn.Linear(width, 3 * width, bias=False)
        self.proj = nn.Linear(width, width, bias=False)
        self.ff = nn.Sequential(
            nn.Linear(width, 4 * width), nn.GELU(), nn.Linear(4 * width, width)
        )

    def forward(self, x):
        batch, length, width = x.shape
        qkv = self.qkv(self.n1(x)).reshape(
            batch, length, 3, self.heads, width // self.heads
        )
        q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(0)
        attended = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.proj(attended.transpose(1, 2).reshape(batch, length, width))
        return x + self.ff(self.n2(x))


class GPT(nn.Module):
    def __init__(self, v, config=ModelConfig()):
        super().__init__()
        self.config = config
        self.emb = nn.Embedding(v, config.width)
        self.pos = nn.Embedding(config.context, config.width)
        self.blocks = nn.ModuleList(Block(config) for _ in range(config.layers))
        self.norm = nn.LayerNorm(config.width)
        self.out = nn.Linear(config.width, v, bias=False)
        self.apply(self.init)
        self.out.weight = self.emb.weight

    @staticmethod
    def init(m):
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, std=0.02)
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.zeros_(m.bias)

    def forward(self, x):
        positions = torch.arange(x.shape[1], device=x.device)
        x = self.emb(x) + self.pos(positions)
        for block in self.blocks:
            x = block(x)
        return self.out(self.norm(x))
