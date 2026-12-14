import numpy as np
import pytest

from prh.gen.diffusion import GaussianDiffusion, cosine_beta_schedule, linear_beta_schedule


def test_cosine_schedule_properties():
    betas = cosine_beta_schedule(100)
    assert betas.shape == (100,)
    assert np.all(betas > 0) and np.all(betas < 1)


def test_linear_schedule_monotonic():
    betas = linear_beta_schedule(50)
    assert np.all(np.diff(betas) > 0)


def test_alphas_cumprod_decreasing():
    d = GaussianDiffusion(timesteps=64, schedule="cosine")
    assert np.all(np.diff(d.alphas_cumprod) <= 1e-12)


def test_unknown_schedule():
    with pytest.raises(ValueError):
        GaussianDiffusion(timesteps=10, schedule="sigmoid")


torch = pytest.importorskip("torch")


def test_q_sample_shape_and_noise():
    d = GaussianDiffusion(timesteps=32, schedule="linear")
    x0 = torch.zeros(2, 1, 16, 24)
    t = torch.tensor([0, 31])
    x_t, noise = d.q_sample(x0, t, torch)
    assert x_t.shape == x0.shape
    assert torch.isfinite(x_t).all()
    # at t=31 (last step) the sample is nearly pure noise
    assert x_t[1].abs().mean() > 0.1


def test_ddim_sample_with_dummy_model():
    d = GaussianDiffusion(timesteps=32, schedule="cosine")

    def dummy(x, t, **cond):
        return torch.zeros_like(x)

    out = d.ddim_sample(dummy, (2, 1, 16, 24), {}, torch, steps=4, device="cpu")
    assert out.shape == (2, 1, 16, 24)
    assert torch.isfinite(out).all()
