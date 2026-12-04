"""Compact Ho-style residual U-Net with time conditioning and bottleneck attention."""
from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F


def norm(channels):
    return nn.GroupNorm(math.gcd(channels, 32), channels)


def zero(module):
    for parameter in module.parameters():
        nn.init.zeros_(parameter)
    return module


class TimeEmbedding(nn.Module):
    def __init__(self, width, output):
        super().__init__()
        self.width = width
        self.mlp = nn.Sequential(nn.Linear(width, output), nn.SiLU(), nn.Linear(output, output))

    def forward(self, timesteps):
        half = self.width // 2
        frequencies = torch.exp(-math.log(10000) * torch.arange(
            half, device=timesteps.device, dtype=torch.float32) / max(half-1, 1))
        angles = timesteps.float()[:, None] * frequencies[None]
        return self.mlp(torch.cat([angles.sin(), angles.cos()], dim=1))


class ResidualBlock(nn.Module):
    def __init__(self, incoming, outgoing, time_dim, dropout):
        super().__init__()
        self.first = nn.Sequential(norm(incoming), nn.SiLU(), nn.Conv2d(incoming, outgoing, 3, padding=1))
        self.time = nn.Sequential(nn.SiLU(), nn.Linear(time_dim, outgoing))
        self.second = nn.Sequential(norm(outgoing), nn.SiLU(), nn.Dropout(dropout),
                                    zero(nn.Conv2d(outgoing, outgoing, 3, padding=1)))
        self.skip = nn.Conv2d(incoming, outgoing, 1) if incoming != outgoing else nn.Identity()

    def forward(self, x, time):
        hidden = self.first(x) + self.time(time)[:, :, None, None]
        return self.skip(x) + self.second(hidden)


class Attention(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.norm = norm(channels)
        self.qkv = nn.Conv1d(channels, 3*channels, 1)
        self.output = zero(nn.Conv1d(channels, channels, 1))

    def forward(self, x):
        batch, channels, height, width = x.shape
        q, k, v = self.qkv(self.norm(x).flatten(2)).chunk(3, dim=1)
        q, k, v = [value.transpose(1, 2).unsqueeze(1) for value in (q, k, v)]
        attended = F.scaled_dot_product_attention(q, k, v).squeeze(1).transpose(1, 2)
        return x + self.output(attended).reshape(batch, channels, height, width)


class UNet(nn.Module):
    def __init__(self, channels=(64, 128, 128, 256), res_blocks=2, time_dim=256, dropout=0.1,
                 time_embedding_width=None):
        super().__init__()
        if not channels or any(c <= 0 for c in channels) or channels[0] % 2 or res_blocks < 1:
            raise ValueError("Channels must be positive, base width even, and at least one block is required")
        self.factor = 2 ** (len(channels)-1)
        # Keep legacy shapes by default; capacity studies pin this independently of base channels.
        embedding_width = channels[0] if time_embedding_width is None else time_embedding_width
        if embedding_width < 2 or embedding_width % 2:
            raise ValueError("Time embedding input width must be positive and even")
        self.time = TimeEmbedding(embedding_width, time_dim)
        self.input = nn.Conv2d(3, channels[0], 3, padding=1)
        self.encoder, self.down = nn.ModuleList(), nn.ModuleList()
        current = channels[0]
        for i, width in enumerate(channels):
            blocks = nn.ModuleList([ResidualBlock(current, width, time_dim, dropout)])
            blocks.extend(ResidualBlock(width, width, time_dim, dropout) for _ in range(res_blocks-1))
            self.encoder.append(blocks)
            self.down.append(nn.Conv2d(width, width, 3, stride=2, padding=1)
                             if i < len(channels)-1 else nn.Identity())
            current = width
        self.middle1 = ResidualBlock(current, current, time_dim, dropout)
        self.attention = Attention(current)
        self.middle2 = ResidualBlock(current, current, time_dim, dropout)
        self.decoder, self.up = nn.ModuleList(), nn.ModuleList()
        for i, width in enumerate(reversed(channels)):
            blocks = nn.ModuleList([ResidualBlock(current+width, width, time_dim, dropout)])
            blocks.extend(ResidualBlock(width, width, time_dim, dropout) for _ in range(res_blocks-1))
            self.decoder.append(blocks)
            self.up.append(nn.Conv2d(width, width, 3, padding=1)
                           if i < len(channels)-1 else nn.Identity())
            current = width
        self.output = nn.Sequential(norm(current), nn.SiLU(), zero(nn.Conv2d(current, 3, 3, padding=1)))

    def forward(self, x, timesteps):
        if x.ndim != 4 or x.shape[1] != 3 or any(s % self.factor for s in x.shape[-2:]):
            raise ValueError("Expected Bx3xHxW with spatial dimensions divisible by downsampling factor")
        if timesteps.shape != (x.shape[0],):
            raise ValueError("Expected one timestep per image")
        time, hidden, skips = self.time(timesteps), self.input(x), []
        for blocks, down in zip(self.encoder, self.down):
            for block in blocks:
                hidden = block(hidden, time)
            skips.append(hidden)
            hidden = down(hidden)
        hidden = self.middle2(self.attention(self.middle1(hidden, time)), time)
        for i, (blocks, up) in enumerate(zip(self.decoder, self.up)):
            hidden = torch.cat([hidden, skips.pop()], dim=1)
            for block in blocks:
                hidden = block(hidden, time)
            if i < len(self.decoder)-1:
                hidden = up(F.interpolate(hidden, scale_factor=2, mode="nearest"))
        return self.output(hidden)
