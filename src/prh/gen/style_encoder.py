"""Style encoder: maps a handwritten line image to a style embedding.

Follows the One-DM idea of feeding high-frequency components alongside the
raw image: fine stroke edges carry slant/width/joining patterns that a
low-pass view hides.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def high_frequency(x: torch.Tensor, k: int = 5) -> torch.Tensor:
    """x - blur(x): fixed Gaussian-ish low-pass via average pooling."""
    pad = k // 2
    blurred = F.avg_pool2d(F.pad(x, (pad, pad, pad, pad), mode="reflect"), k, stride=1)
    return x - blurred


class StyleEncoder(nn.Module):
    def __init__(self, style_dim: int = 128, base: int = 32) -> None:
        super().__init__()
        self.style_dim = style_dim
        c = base
        self.backbone = nn.Sequential(
            # input: 2 channels (image + high-frequency)
            nn.Conv2d(2, c, 3, padding=1), nn.GroupNorm(4, c), nn.SiLU(),
            nn.Conv2d(c, c, 3, stride=2, padding=1), nn.GroupNorm(4, c), nn.SiLU(),  # /2
            nn.Conv2d(c, c * 2, 3, stride=2, padding=1), nn.GroupNorm(8, c * 2), nn.SiLU(),  # /4
            nn.Conv2d(c * 2, c * 2, 3, padding=1), nn.GroupNorm(8, c * 2), nn.SiLU(),
            nn.Conv2d(c * 2, c * 4, 3, stride=2, padding=1), nn.GroupNorm(8, c * 4), nn.SiLU(),  # /8
            nn.Conv2d(c * 4, c * 4, 3, padding=1), nn.GroupNorm(8, c * 4), nn.SiLU(),
            nn.AdaptiveAvgPool2d((1, 1)),
        )
        self.head = nn.Sequential(nn.Flatten(), nn.Linear(c * 4, style_dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B, 1, H, W) in [0, 1] with ink=1 -> (B, style_dim)."""
        feats = torch.cat([x, high_frequency(x)], dim=1)
        return self.head(self.backbone(feats))
