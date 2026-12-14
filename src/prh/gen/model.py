"""LineGenerator: style encoder + conditional U-Net + diffusion process."""

from __future__ import annotations

import torch
import torch.nn as nn

from .diffusion import GaussianDiffusion
from .style_encoder import StyleEncoder
from .unet import ConditionalUNet


class LineGenerator(nn.Module):
    """Trains with epsilon-prediction loss; samples lines via DDIM."""

    def __init__(
        self,
        style_dim: int = 128,
        base_ch: int = 32,
        timesteps: int = 1000,
        schedule: str = "cosine",
    ) -> None:
        super().__init__()
        self.style_encoder = StyleEncoder(style_dim=style_dim, base=base_ch)
        self.unet = ConditionalUNet(base_ch=base_ch, style_dim=style_dim)
        self.diffusion = GaussianDiffusion(timesteps=timesteps, schedule=schedule)
        self.style_dim = style_dim

    def encode_style(self, style_images: torch.Tensor) -> torch.Tensor:
        """(B, 1, H, W) or (B, k, H, W) -> (B, style_dim); multi-sample averaged."""
        if style_images.dim() == 5:  # (B, k, 1, H, W)
            b, k = style_images.shape[:2]
            flat = style_images.reshape(b * k, *style_images.shape[2:])
            emb = self.style_encoder(flat).reshape(b, k, -1)
            return emb.mean(dim=1)
        return self.style_encoder(style_images)

    def loss(self, x0: torch.Tensor, glyph: torch.Tensor, style_images: torch.Tensor) -> torch.Tensor:
        """x0/glyph: (B, 1, H, W); style_images: (B, 1, H, W) or (B, k, 1, H, W)."""
        b = x0.shape[0]
        t = self.diffusion.sample_timesteps(b, self.diffusion.timesteps, torch, x0.device)
        style = self.encode_style(style_images)
        return self.diffusion.p_losses(
            self.unet, x0, t, {"glyph": glyph, "style": style}, torch
        )

    @torch.no_grad()
    def generate(
        self,
        glyph: torch.Tensor,
        style_images: torch.Tensor,
        steps: int = 50,
        eta: float = 0.0,
    ) -> torch.Tensor:
        """glyph: (B, 1, H, W); returns sampled line image (B, 1, H, W) in approx [-1, 1]-ish."""
        style = self.encode_style(style_images)
        shape = (glyph.shape[0], 1, glyph.shape[2], glyph.shape[3])
        return self.diffusion.ddim_sample(
            self.unet,
            shape,
            {"glyph": glyph, "style": style},
            torch,
            steps=steps,
            eta=eta,
            device=glyph.device,
        )
