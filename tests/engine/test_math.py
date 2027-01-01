from __future__ import annotations

import pytest

from handwriting_engine.math import (
    MathRenderError,
    MathRenderWarning,
    normalize_expr,
    render_math,
    supported_examples,
)


@pytest.mark.parametrize("expr", list(supported_examples()))
def test_supported_operators_render_transparent_rgba(expr: str):
    image = render_math(expr, fontsize=30, color=(37, 55, 83))
    assert image.mode == "RGBA"
    assert image.width > 20 and image.height > 10
    alpha = image.getchannel("A")
    assert alpha.getextrema()[1] > 0  # contains visible glyphs


def test_aliases_are_normalized():
    assert normalize_expr(r"\frac{1}{") == r"\frac{1}{"
    assert normalize_expr(r"w \ge 0") == r"w \geq 0"
    assert normalize_expr(r"\bigl(x\bigr)") == r"\left(x\right)"
    image = render_math(r"w \ge 0", fontsize=28)
    assert image.getchannel("A").getextrema()[1] > 0


def test_invalid_expression_falls_back_with_warning():
    with pytest.warns(MathRenderWarning):
        image = render_math(r"\frac{1}{", fontsize=28)
    assert image.mode == "RGBA"
    assert image.width > 20 and image.height > 20


def test_invalid_expression_strict_mode_raises():
    with pytest.raises(MathRenderError):
        render_math(r"\frac{1}{", fontsize=28, strict=True)


def test_rtl_text_inside_math_falls_back_gracefully():
    with pytest.warns(MathRenderWarning):
        image = render_math(r"\text{سلام}", fontsize=28)
    assert image.width > 20


def test_empty_expression_handled():
    with pytest.warns(MathRenderWarning):
        image = render_math("   ", fontsize=28)
    assert image.width > 20
    with pytest.raises(MathRenderError):
        render_math("", fontsize=28, strict=True)


def test_render_cache_returns_independent_copies():
    a = render_math(r"x^2 + y_1", fontsize=30)
    b = render_math(r"x^2 + y_1", fontsize=30)
    assert a.tobytes() == b.tobytes()
    assert a is not b
