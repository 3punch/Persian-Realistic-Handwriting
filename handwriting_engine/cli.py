"""Command-line interface for the study-note renderer."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from . import __version__
from .renderer import RenderOptions, render_pages
from .styles import STYLES


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Render clearly labeled study-note PNG pages (Persian, English and math)."
    )
    p.add_argument("--input", required=True, help="Input text file, or '-' to read from stdin")
    p.add_argument("--output", default="output/notes.png", help="Output PNG path")
    p.add_argument("--style", choices=sorted(STYLES), default="classic")
    p.add_argument("--font", default=None, help="Optional path to a TTF font")
    p.add_argument("--margin-left", type=int, default=None)
    p.add_argument("--margin-right", type=int, default=None)
    p.add_argument("--margin-top", type=int, default=None)
    p.add_argument("--margin-bottom", type=int, default=None)
    p.add_argument("--line-spacing", type=float, default=1.0, help="Line spacing multiplier")
    p.add_argument("--no-page-numbers", action="store_true")
    p.add_argument("--show-total-pages", action="store_true")
    p.add_argument("--strict-math", action="store_true", help="Raise on invalid formula syntax")
    p.add_argument("--list-styles", action="store_true", help="List available styles and exit")
    p.add_argument("--version", action="version", version=f"handwriting_engine {__version__}")
    return p


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.list_styles:
        for name, style in STYLES.items():
            print(f"{name}: {style.font_size}px, gap {style.line_gap}, heading {style.heading_style}")
        return

    content = sys.stdin.read() if args.input == "-" else Path(args.input).read_text(encoding="utf-8")
    options = RenderOptions(
        margin_left=args.margin_left,
        margin_right=args.margin_right,
        margin_top=args.margin_top,
        margin_bottom=args.margin_bottom,
        line_spacing=args.line_spacing,
        page_numbers=not args.no_page_numbers,
        total_pages=args.show_total_pages,
        strict_math=args.strict_math,
    )
    for result in render_pages(content, args.output, args.style, args.font, options=options):
        print(f"Created: {result}")


if __name__ == "__main__":
    main()
