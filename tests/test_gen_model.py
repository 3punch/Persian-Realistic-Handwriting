import pytest

torch = pytest.importorskip("torch")

from prh.gen.model import LineGenerator


def test_forward_loss_and_generate_shapes():
    model = LineGenerator(style_dim=16, base_ch=8, timesteps=16)
    x0 = torch.randn(2, 1, 64, 96)
    glyph = torch.rand(2, 1, 64, 96)
    style = torch.rand(2, 1, 64, 96)

    loss = model.loss(x0, glyph, style)
    assert torch.isfinite(loss)
    loss.backward()  # gradients flow

    model.eval()
    out = model.generate(glyph, style, steps=2)
    assert out.shape == (2, 1, 64, 96)
    assert torch.isfinite(out).all()


def test_multi_style_embedding():
    model = LineGenerator(style_dim=16, base_ch=8, timesteps=16)
    styles = torch.rand(2, 3, 1, 64, 96)  # batch 2, 3 samples each
    emb = model.encode_style(styles)
    assert emb.shape == (2, 16)
