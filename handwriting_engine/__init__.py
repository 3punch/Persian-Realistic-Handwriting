"""Clearly labeled, CPU-friendly study-note renderer for Persian, English and math."""

__version__ = "0.4.0"

from .renderer import RenderOptions, render_pages
from .styles import STYLES, Style

__all__ = ["__version__", "STYLES", "Style", "RenderOptions", "render_pages"]
