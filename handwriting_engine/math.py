"""Mathematical formula rendering using Matplotlib MathText (CPU-only).

Supports fractions, powers, subscripts, roots, sums, integrals and Greek
letters without LaTeX or external services. Invalid or unsupported expressions
are reported clearly and rendered as a readable fallback box rather than
crashing the document.
"""

from __future__ import annotations

import re
import warnings
from functools import lru_cache
from typing import Iterable

import matplotlib

matplotlib.use("Agg", force=True)

import numpy as np
from matplotlib.font_manager import FontProperties
from matplotlib.mathtext import MathTextParser
from PIL import Image, ImageDraw, ImageFont

from .bidi import has_rtl

_PARSER: MathTextParser | None = None
_DPI = 72  # 1 point == 1 pixel, matching Pillow font sizes.


class MathRenderError(ValueError):
    """Raised in strict mode when a formula cannot be rendered."""


class MathRenderWarning(UserWarning):
    """Warning emitted when an unsupported formula falls back to plain text."""


def _parser() -> MathTextParser:
    global _PARSER
    if _PARSER is None:
        matplotlib.rcParams["mathtext.fontset"] = "dejavusans"
        matplotlib.rcParams["mathtext.default"] = "it"
        _PARSER = MathTextParser("agg")
    return _PARSER


_ALIASES: tuple[tuple[str, str], ...] = (
    (r"\\ge\b", r"\\geq"),
    (r"\\le\b", r"\\leq"),
    (r"\\ne\b", r"\\neq"),
    (r"\\(?:bigl|Bigl|biggl)\b", r"\\left"),
    (r"\\(?:bigr|Bigr|biggr)\b", r"\\right"),
)


def normalize_expr(expr: str) -> str:
    """Translate a few common LaTeX aliases into MathText equivalents."""
    cleaned = expr.strip()
    for pattern, replacement in _ALIASES:
        cleaned = re.sub(pattern, replacement, cleaned)
    cleaned = re.sub(r"\\text\{([^{}]*)\}", r"\\mathrm{\1}", cleaned)
    return cleaned


def _font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    from .renderer import resolve_font

    return resolve_font(None, max(14, size - 4), "regular")


def _fallback_image(expr: str, fontsize: int, color: tuple[int, int, int], reason: str) -> Image.Image:
    """Render a clearly marked, readable fallback for an unsupported formula."""
    font = _font(fontsize)
    warn_color = (168, 74, 62)
    bg = (252, 240, 236)
    pad = 8
    raw = expr.strip() or "(empty formula)"
    probe = Image.new("RGB", (1, 1))
    draw_probe = ImageDraw.Draw(probe)
    width = int(draw_probe.textlength(raw, font=font)) + 2 * pad + 4
    height = max(fontsize + 2 * pad, 26)
    image = Image.new("RGBA", (max(width, 60), height), (*bg, 255))
    draw = ImageDraw.Draw(image)
    # Dashed border makes the fallback visually distinct from valid math.
    for x in range(0, image.width, 10):
        draw.line((x, 0, min(x + 5, image.width - 1), 0), fill=(*warn_color, 255), width=1)
        draw.line((x, image.height - 1, min(x + 5, image.width - 1), image.height - 1), fill=(*warn_color, 255), width=1)
    for y in range(0, image.height, 10):
        draw.line((0, y, 0, min(y + 5, image.height - 1)), fill=(*warn_color, 255), width=1)
        draw.line((image.width - 1, y, image.width - 1, min(y + 5, image.height - 1)), fill=(*warn_color, 255), width=1)
    draw.text((pad, max(0, (height - fontsize) // 2 - 2)), raw, font=font, fill=(*warn_color, 255))
    warnings.warn(f"Unsupported math expression {expr!r}: {reason}", MathRenderWarning, stacklevel=3)
    return image


@lru_cache(maxsize=256)
def _render_cached(
    expr: str,
    fontsize: int,
    color: tuple[int, int, int],
    strict: bool,
) -> Image.Image:
    """Render and cache a single RGBA math image."""
    cleaned = expr.strip()
    if not cleaned:
        if strict:
            raise MathRenderError("Empty mathematical expression")
        return _fallback_image(expr, fontsize, color, "empty expression")

    # Matplotlib's mathtext has no Persian shaping; show a readable fallback
    # instead of tofu boxes.
    if has_rtl(cleaned):
        if strict:
            raise MathRenderError("RTL text inside math expression is not supported by MathText")
        return _fallback_image(expr, fontsize, color, "Persian/RTL text inside a formula")

    try:
        cleaned = normalize_expr(cleaned)
        parsed = _parser().parse(f"${cleaned}$", dpi=_DPI, prop=FontProperties(size=fontsize))
    except Exception as exc:  # ParseFatalException, ValueError, IndexError, ...
        if strict:
            raise MathRenderError(f"Invalid math expression {expr!r}: {exc}") from exc
        return _fallback_image(expr, fontsize, color, str(exc).splitlines()[0] or "parse error")

    mask = np.asarray(parsed.image, dtype=np.uint8)
    pad = 3
    depth_pad = max(0, int(round(parsed.depth)))
    rgba = np.zeros(
        (mask.shape[0] + pad * 2 + depth_pad, mask.shape[1] + pad * 2, 4),
        dtype=np.uint8,
    )
    inner_h, inner_w = mask.shape
    rgba[pad : pad + inner_h, pad : pad + inner_w, :3] = np.array(color, dtype=np.uint8)
    rgba[pad : pad + inner_h, pad : pad + inner_w, 3] = mask
    image = Image.fromarray(rgba, mode="RGBA")
    image.info["math_baseline"] = int(round(parsed.height)) + pad
    return image


def render_math(
    expr: str,
    fontsize: int = 30,
    color: tuple[int, int, int] = (37, 55, 83),
    strict: bool = False,
) -> Image.Image:
    """Render a MathText expression to a cropped RGBA image.

    Returns a copy so callers cannot mutate the cached image.
    """
    return _render_cached(expr.strip(), int(fontsize), tuple(color), bool(strict)).copy()


def make_fallback_math_image(expr: str, fontsize: int, color: tuple[int, int, int]) -> Image.Image:
    """Explicitly build a fallback image (used in tests)."""
    return _fallback_image(expr, fontsize, color, "unsupported")


def supported_examples() -> Iterable[str]:
    """Return a small set of representative supported MathText expressions."""
    return (
        r"\frac{a}{b} + \frac{1}{x^2}",
        r"x_{i+1} = x_i - \eta \nabla f(x_i)",
        r"\sqrt{a^2 + b^2}",
        r"\sum_{i=1}^{n} i = \frac{n(n+1)}{2}",
        r"\int_{0}^{\infty} e^{-\alpha x} dx",
        r"\alpha + \beta + \gamma + \pi + \theta",
    )
