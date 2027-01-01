"""Page themes for the study-note renderer.

These are five *page themes*, not five learned writer identities or authentic
handwriting styles. Each theme changes typography, spacing, margins and heading
treatment while keeping the digital-rendering disclosure visible.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Style:
    # Stage 3 fields (kept in the same order for positional compatibility).
    paper: tuple[int, int, int]
    ink: tuple[int, int, int]
    rule: tuple[int, int, int]
    margin: tuple[int, int, int]
    font_size: int
    line_gap: int
    left: int
    right: int
    top: int
    ruled: bool = True
    rule_width: int = 2

    # Stage 4 refinements.
    bottom: int = 95
    heading_color: tuple[int, int, int] | None = None
    heading_scale: float = 1.35
    heading_style: str = "underline"  # underline | bar | centered | boxed | plain
    heading_gap: int = 10
    paragraph_gap: int = 14
    list_indent: int = 34
    code_bg: tuple[int, int, int] = (242, 243, 240)
    code_ink: tuple[int, int, int] | None = None
    math_bg: tuple[int, int, int] | None = None
    header_band: tuple[int, int, int] | None = None
    header_ink: tuple[int, int, int] | None = None
    font_weight: str = "regular"  # regular | light | bold
    disclosure_text: str = "DIGITALLY RENDERED STUDY NOTES"
    page_number_bottom: bool = False


STYLES: dict[str, Style] = {
    "classic": Style(
        paper=(250, 249, 242),
        ink=(37, 55, 83),
        rule=(205, 218, 231),
        margin=(190, 105, 105),
        font_size=30,
        line_gap=18,
        left=112,
        right=82,
        top=125,
        ruled=True,
        rule_width=2,
        heading_color=(28, 52, 92),
        heading_scale=1.38,
        heading_style="underline",
        paragraph_gap=16,
        font_weight="regular",
    ),
    "compact": Style(
        paper=(253, 252, 248),
        ink=(43, 51, 65),
        rule=(224, 228, 232),
        margin=(192, 112, 112),
        font_size=25,
        line_gap=8,
        left=74,
        right=60,
        top=86,
        ruled=True,
        rule_width=1,
        bottom=72,
        heading_color=(35, 78, 110),
        heading_scale=1.22,
        heading_style="bar",
        heading_gap=7,
        paragraph_gap=7,
        list_indent=26,
        code_bg=(238, 241, 243),
        font_weight="regular",
    ),
    "wide": Style(
        paper=(250, 249, 244),
        ink=(38, 57, 83),
        rule=(205, 218, 230),
        margin=(190, 105, 105),
        font_size=33,
        line_gap=28,
        left=145,
        right=110,
        top=155,
        ruled=True,
        rule_width=2,
        bottom=115,
        heading_color=(30, 48, 78),
        heading_scale=1.48,
        heading_style="centered",
        heading_gap=20,
        paragraph_gap=24,
        list_indent=44,
        code_bg=(240, 243, 246),
        font_weight="regular",
    ),
    "soft": Style(
        paper=(248, 245, 235),
        ink=(75, 76, 82),
        rule=(220, 216, 203),
        margin=(190, 125, 125),
        font_size=29,
        line_gap=21,
        left=118,
        right=88,
        top=125,
        ruled=True,
        rule_width=1,
        heading_color=(119, 82, 62),
        heading_scale=1.30,
        heading_style="plain",
        heading_gap=12,
        paragraph_gap=15,
        list_indent=36,
        code_bg=(240, 236, 224),
        code_ink=(82, 74, 66),
        math_bg=(243, 239, 229),
        font_weight="light",
    ),
    "exam-paper": Style(
        paper=(255, 255, 252),
        ink=(35, 45, 60),
        rule=(225, 228, 231),
        margin=(185, 90, 90),
        font_size=28,
        line_gap=16,
        left=130,
        right=95,
        top=145,
        ruled=False,
        rule_width=1,
        bottom=95,
        heading_color=(25, 40, 65),
        heading_scale=1.25,
        heading_style="boxed",
        heading_gap=14,
        paragraph_gap=18,
        list_indent=38,
        code_bg=(241, 243, 246),
        math_bg=(246, 248, 250),
        header_band=(236, 240, 246),
        header_ink=(60, 78, 105),
        font_weight="regular",
        page_number_bottom=True,
    ),
}


def get_style(name: str) -> Style:
    """Return a theme by name or raise a descriptive ValueError."""
    if name not in STYLES:
        raise ValueError(f"Unknown style: {name!r}. Available: {', '.join(STYLES)}")
    return STYLES[name]
