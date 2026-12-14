"""Glyph-condition image rendering for Persian text lines.

The glyph image is the *content skeleton* handed to the diffusion model:
it encodes WHAT to write (with correct Arabic-script shaping, RTL order and
ZWNJ joins) — the network then paints the user's handwriting style on top.
A printed font is used here strictly as a shaping device; it is never part
of the visual output style.

Shaping stack: `arabic_reshaper` (contextual forms) + `python-bidi` (visual
RTL ordering) — PIL in this environment has no libraqm.
"""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_FONT_PATH = _REPO_ROOT / "assets" / "fonts" / "Vazirmatn-Regular.ttf"


def _font_path() -> Path:
    env = os.environ.get("PRH_FONT")
    if env:
        return Path(env)
    return DEFAULT_FONT_PATH


@lru_cache(maxsize=1)
def _reshaper():
    import arabic_reshaper

    return arabic_reshaper


@lru_cache(maxsize=1)
def _get_display():
    from bidi.algorithm import get_display

    return get_display


def shape_persian(text: str) -> str:
    """Apply contextual joining + visual RTL reordering.

    Input is logical order (as typed); output is the visual-order string of
    Arabic presentation forms, ready for left-to-right drawing.
    """
    reshaped = _reshaper().reshape(text)
    return _get_display()(reshaped)


@lru_cache(maxsize=8)
def _load_font(size: int):
    from PIL import ImageFont

    path = _font_path()
    if not path.exists():
        raise FileNotFoundError(
            f"Persian font not found at {path}. Set PRH_FONT or place a TTF there "
            "(assets/fonts/, see scripts in docs)."
        )
    return ImageFont.truetype(str(path), size=size)


def render_glyph_line(
    text: str,
    height: int = 64,
    width: int | None = None,
    font_px: int | None = None,
    margin: int = 8,
) -> np.ndarray:
    """Render `text` to a float32 glyph image, ink=1.0 on background 0.0.

    Returns shape (height, width). If `width` is None it is derived from the
    text and rounded up to a multiple of 8.
    """
    from PIL import Image, ImageDraw

    if font_px is None:
        font_px = int(height * 0.62)
    font = _load_font(font_px)
    visual = shape_persian(text)

    # measure
    probe = Image.new("L", (8, 8), 0)
    bbox = ImageDraw.Draw(probe).textbbox((0, 0), visual, font=font)
    text_w = max(1, bbox[2] - bbox[0])
    if width is None:
        width = int(np.ceil((text_w + 2 * margin) / 8.0) * 8)
    width = max(width, 8)

    canvas = Image.new("L", (width, height), 0)
    draw = ImageDraw.Draw(canvas)
    x = width - margin - text_w  # right-aligned (RTL)
    y = (height - (bbox[3] - bbox[1])) // 2 - bbox[1]
    draw.text((x, y), visual, fill=255, font=font)

    arr = np.asarray(canvas, dtype=np.float32) / 255.0
    return arr
