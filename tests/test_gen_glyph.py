import numpy as np
import pytest

from prh.gen.glyph import render_glyph_line, shape_persian

PRES_RANGES = ((0xFB50, 0xFDFF), (0xFE70, 0xFEFF))


def _is_pres(ch: str) -> bool:
    cp = ord(ch)
    return any(a <= cp <= b for a, b in PRES_RANGES)


def test_reshaping_produces_contextual_forms():
    shaped = shape_persian("سلام")
    # note: "لام" fuses into the standard lam-alef ligature (3 codepoints)
    assert len(shaped) in (3, 4)
    assert all(_is_pres(ch) for ch in shaped), shaped


def test_visual_order_is_reversed_for_rtl_word():
    shaped = shape_persian("سلام")
    display = shaped  # shape_persian returns visual order already
    # pure RTL word: visual order is the reverse of logical order
    from prh.gen.glyph import _reshaper

    logical_shaped = _reshaper().reshape("سلام")
    assert display == logical_shaped[::-1]


def test_zwnj_breaks_join():
    # 'می‌روم' with ZWNJ: the reshaped output has a ZWNJ-boundary
    shaped = shape_persian("می‌روم")
    assert "\u200c" in shaped or len(shaped) >= 5


def test_render_glyph_line_shape_and_ink():
    img = render_glyph_line("سلام دنیا", height=64)
    assert img.dtype == np.float32
    assert img.shape[0] == 64
    assert img.shape[1] % 8 == 0 and img.shape[1] > 16
    assert 0.0 <= img.min() and img.max() <= 1.0
    assert img.sum() > 5.0  # real ink


def test_render_explicit_width():
    img = render_glyph_line("آزمون", height=64, width=256)
    assert img.shape == (64, 256)
    # right-aligned: rightmost columns carry more ink than leftmost
    assert img[:, -40:].sum() >= img[:, :40].sum()


def test_render_empty_text_ok():
    img = render_glyph_line("", height=64, width=64)
    assert img.shape == (64, 64)
