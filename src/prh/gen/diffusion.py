"""Gaussian diffusion (DDPM training / DDIM sampling) for line images."""

from __future__ import annotations

import math

import numpy as np


def cosine_beta_schedule(timesteps: int, s: float = 0.008) -> np.ndarray:
    """Cosine schedule (Nichol & Dhariwal 2021)."""
    steps = timesteps + 1
    x = np.linspace(0, timesteps, steps, dtype=np.float64)
    alphas_cumprod = np.cos(((x / timesteps) + s) / (1 + s) * math.pi * 0.5) ** 2
    alphas_cumprod = alphas_cumprod / alphas_cumprod[0]
    betas = 1 - (alphas_cumprod[1:] / alphas_cumprod[:-1])
    return np.clip(betas, 0, 0.999)


def linear_beta_schedule(timesteps: int, beta_start: float = 1e-4, beta_end: float = 0.02) -> np.ndarray:
    return np.linspace(beta_start, beta_end, timesteps, dtype=np.float64)


class GaussianDiffusion:
    """Holds the schedule as numpy; tensor ops are done with torch on demand."""

    def __init__(self, timesteps: int = 1000, schedule: str = "cosine") -> None:
        self.timesteps = timesteps
        if schedule == "cosine":
            betas = cosine_beta_schedule(timesteps)
        elif schedule == "linear":
            betas = linear_beta_schedule(timesteps)
        else:
            raise ValueError(f"unknown schedule: {schedule}")
        alphas = 1.0 - betas
        self.betas = betas
        self.alphas_cumprod = np.cumprod(alphas)
        self.sqrt_alphas_cumprod = np.sqrt(self.alphas_cumprod)
        self.sqrt_one_minus_alphas_cumprod = np.sqrt(1.0 - self.alphas_cumprod)

    # ----- torch helpers -------------------------------------------------
    def _gather(self, arr: np.ndarray, t, torch, device):
        out = torch.tensor(arr, dtype=torch.float32, device=device)[t]
        return out.reshape(-1, 1, 1, 1)

    def q_sample(self, x0, t, torch, noise=None):
        """Diffuse clean x0 to timestep t."""
        if noise is None:
            noise = torch.randn_like(x0)
        s1 = self._gather(self.sqrt_alphas_cumprod, t, torch, x0.device)
        s2 = self._gather(self.sqrt_one_minus_alphas_cumprod, t, torch, x0.device)
        return s1 * x0 + s2 * noise, noise

    def p_losses(self, model, x0, t, cond: dict, torch):
        """Epsilon-prediction MSE loss."""
        x_t, noise = self.q_sample(x0, t, torch)
        pred = model(x_t, t, **cond)
        return torch.nn.functional.mse_loss(pred, noise)

    @staticmethod
    def sample_timesteps(batch: int, timesteps: int, torch, device):
        return torch.randint(0, timesteps, (batch,), device=device, dtype=torch.long)

    def ddim_sample(self, model, shape, cond: dict, torch, steps: int = 50, eta: float = 0.0, device="cpu"):
        """DDIM sampling loop; `model(x_t, t, **cond)` predicts noise."""
        step_size = max(1, self.timesteps // steps)
        times = list(range(0, self.timesteps, step_size))[::-1]
        x = torch.randn(shape, device=device)
        for i, t_val in enumerate(times):
            t = torch.full((shape[0],), t_val, device=device, dtype=torch.long)
            eps = model(x, t, **cond)
            a_t = float(self.alphas_cumprod[t_val])
            a_prev = (
                float(self.alphas_cumprod[times[i + 1]]) if i + 1 < len(times) else 1.0
            )
            x0_pred = (x - math.sqrt(1 - a_t) * eps) / math.sqrt(a_t)
            x0_pred = x0_pred.clamp(-1.5, 1.5)
            sigma = (
                eta
                * math.sqrt((1 - a_prev) / (1 - a_t))
                * math.sqrt(1 - a_t / a_prev)
            )
            dir_xt = math.sqrt(max(0.0, 1 - a_prev - sigma**2)) * eps
            x = math.sqrt(a_prev) * x0_pred + dir_xt
            if eta > 0 and i + 1 < len(times):
                x = x + sigma * torch.randn_like(x)
        return x
