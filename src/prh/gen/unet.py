"""Conditional U-Net denoiser for 64×W handwritten line images.

Conditioning:
  * glyph image  — concatenated to the noisy input (content skeleton)
  * style vector — injected per residual block via FiLM (scale + shift)

Pixel-space diffusion at line height 64 (cf. IAM64-style methods). The
backbone can later be swapped for the SD-VAE U-Net of DiffBrush when GPU
training resources are available (see docs/research-fa.md roadmap).
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class SinusoidalTimeEmb(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.dim = dim

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        half = self.dim // 2
        freqs = torch.exp(
            -math.log(10000) * torch.arange(half, device=t.device, dtype=torch.float32) / half
        )
        args = t.float()[:, None] * freqs[None, :]
        return torch.cat([args.sin(), args.cos()], dim=-1)


class FiLM(nn.Module):
    """Feature-wise linear modulation from a conditioning vector."""

    def __init__(self, cond_dim: int, channels: int) -> None:
        super().__init__()
        self.proj = nn.Linear(cond_dim, channels * 2)

    def forward(self, h: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        scale, shift = self.proj(cond).chunk(2, dim=-1)
        return h * (1 + scale[:, :, None, None]) + shift[:, :, None, None]


class ResBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, cond_dim: int) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, padding=1)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, padding=1)
        self.norm1 = nn.GroupNorm(8, out_ch)
        self.norm2 = nn.GroupNorm(8, out_ch)
        self.film1 = FiLM(cond_dim, out_ch)
        self.film2 = FiLM(cond_dim, out_ch)
        self.skip = nn.Conv2d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity()
        self.act = nn.SiLU()

    def forward(self, h: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        x = self.act(self.film1(self.norm1(self.conv1(h)), cond))
        x = self.film2(self.norm2(self.conv2(x)), cond)
        return self.act(x + self.skip(h))


class ConditionalUNet(nn.Module):
    def __init__(
        self,
        base_ch: int = 32,
        style_dim: int = 128,
        time_dim: int = 128,
    ) -> None:
        super().__init__()
        c = base_ch
        self.time_mlp = nn.Sequential(
            SinusoidalTimeEmb(time_dim), nn.Linear(time_dim, time_dim), nn.SiLU()
        )
        cond_dim = time_dim + style_dim

        # noisy line (1) + glyph condition (1)
        self.in_conv = nn.Conv2d(2, c, 3, padding=1)

        self.down1 = ResBlock(c, c, cond_dim)
        self.down2 = ResBlock(c, c * 2, cond_dim)
        self.down3 = ResBlock(c * 2, c * 4, cond_dim)
        self.pool = nn.AvgPool2d(2)

        self.mid1 = ResBlock(c * 4, c * 4, cond_dim)
        self.mid2 = ResBlock(c * 4, c * 4, cond_dim)

        self.up3 = ResBlock(c * 8, c * 2, cond_dim)  # + skip
        self.up2 = ResBlock(c * 4, c, cond_dim)      # + skip
        self.up1 = ResBlock(c * 2, c, cond_dim)      # + skip

        self.out_conv = nn.Sequential(
            nn.GroupNorm(8, c), nn.SiLU(), nn.Conv2d(c, 1, 3, padding=1)
        )

    def forward(
        self,
        x_t: torch.Tensor,
        t: torch.Tensor,
        glyph: torch.Tensor,
        style: torch.Tensor,
    ) -> torch.Tensor:
        cond = torch.cat([self.time_mlp(t), style], dim=-1)
        h = self.in_conv(torch.cat([x_t, glyph], dim=1))

        h1 = self.down1(h, cond)
        h2 = self.down2(self.pool(h1), cond)
        h3 = self.down3(self.pool(h2), cond)

        m = self.mid2(self.mid1(self.pool(h3), cond), cond)

        u3 = F.interpolate(m, size=h3.shape[-2:], mode="nearest")
        u3 = self.up3(torch.cat([u3, h3], dim=1), cond)
        u2 = F.interpolate(u3, size=h2.shape[-2:], mode="nearest")
        u2 = self.up2(torch.cat([u2, h2], dim=1), cond)
        u1 = F.interpolate(u2, size=h1.shape[-2:], mode="nearest")
        u1 = self.up1(torch.cat([u1, h1], dim=1), cond)
        return self.out_conv(u1)
