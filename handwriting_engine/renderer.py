"""Pagination and PNG rendering for the Stage 4 study-note engine.

Preserves the Stage 3 ``render_pages(text, output, style_name, font_path)`` API
while adding MathText formulas, robust Persian/English bidi layout, intelligent
pagination, configurable margins/spacing/page numbers and distinct page themes.

Output is explicitly labelled as digitally rendered study notes; no attempt is
made to simulate human handwriting.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from functools import lru_cache
from itertools import chain
from pathlib import Path
from typing import Iterable, Iterator, Sequence

from PIL import Image, ImageDraw, ImageFont, features

from . import bidi, document
from .math import render_math
from .styles import STYLES, Style, get_style

PAGE_W, PAGE_H = 1654, 2339

_ASSETS = Path(__file__).resolve().parents[2] / "assets" / "fonts"
_BUNDLED = {
    "regular": ("Vazirmatn-Regular.ttf",),
    "bold": ("Vazirmatn-Bold.ttf",),
    "light": ("Vazirmatn-Light.ttf",),
}
_SYSTEM = (
    "/usr/share/fonts/truetype/noto/NotoSansArabic-Regular.ttf",
    "/usr/share/fonts/truetype/noto/NotoNaskhArabic-Regular.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/usr/share/fonts/truetype/liberation2/LiberationSans-Regular.ttf",
    "C:/Windows/Fonts/arial.ttf",
)
_MONO = (
    "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
    "/usr/share/fonts/truetype/liberation2/LiberationMono-Regular.ttf",
    "/usr/share/fonts/truetype/noto/NotoSansMonoCJK-Regular.ttf",
    "C:/Windows/Fonts/consola.ttf",
)


@dataclass(frozen=True)
class RenderOptions:
    """Layout and render configuration (all fields optional)."""

    margin_left: int | None = None
    margin_right: int | None = None
    margin_top: int | None = None
    margin_bottom: int | None = None
    line_spacing: float = 1.0  # multiplier on style.font_size
    page_numbers: bool = True
    total_pages: bool = False
    strict_math: bool = False
    keep_heading_with_next: bool = True
    avoid_splitting_paragraphs: bool = True
    show_disclosure: bool = True
    font_path: str | None = None
    page_width: int = PAGE_W
    page_height: int = PAGE_H
    max_pages: int = 500


@dataclass(frozen=True)
class DrawItem:
    """A pre-rendered run or math image positioned on a line."""

    x: float
    image: Image.Image


@dataclass
class LayoutLine:
    """One laid-out line, ready to be composited onto a page."""

    height: int
    kind: str = "body"  # body | heading | math | code | rule | spacing
    items: list[DrawItem] = field(default_factory=list)
    width: float = 0.0
    align: str = "ltr"  # ltr | rtl | center
    indent: int = 0
    decoration: str = ""
    block_id: int = -1
    text_height: int = 0


@dataclass
class BlockLayout:
    """All layout lines produced from a single document block."""

    block_id: int
    kind: str
    lines: list[LayoutLine]
    keep_together: bool = False
    keep_with_next: bool = False
    gap_after: int = 0


# ---------------------------------------------------------------------------
# Stage 3 compatible helper API
# ---------------------------------------------------------------------------

def _has_rtl(s: str) -> bool:
    return bidi.has_rtl(s)


@lru_cache(maxsize=128)
def _cached_font(path: str | None, size: int, weight: str) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates: list[str] = []
    if path:
        candidates.append(path)
    for name in _BUNDLED.get(weight, _BUNDLED["regular"]):
        candidates.append(str(_ASSETS / name))
    if weight != "regular":
        candidates.append(str(_ASSETS / "Vazirmatn-Regular.ttf"))
    candidates.extend(_SYSTEM)
    for candidate in candidates:
        if Path(candidate).exists():
            try:
                return ImageFont.truetype(candidate, size)
            except OSError:
                continue
    try:
        return ImageFont.load_default(size=size)
    except TypeError:  # older Pillow
        return ImageFont.load_default()


def resolve_font(
    path: str | None, size: int, weight: str = "regular"
) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    """Resolve a font with Persian+Latin coverage, preferring bundled Vazirmatn."""
    return _cached_font(path, max(8, int(size)), weight)


def resolve_mono_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for candidate in _MONO:
        if Path(candidate).exists():
            try:
                return ImageFont.truetype(candidate, max(8, int(size)))
            except OSError:
                continue
    return resolve_font(None, size, "regular")


def _font(path: str | None, size: int, rtl: bool = False, weight: str = "regular"):
    """Stage 3 compatible font helper (``rtl`` kept for signature compatibility)."""
    return resolve_font(path, size, weight)


def _text_width(draw: ImageDraw.ImageDraw, text: str, font) -> float:
    try:
        return float(draw.textlength(text, font=font))
    except Exception:
        return len(text) * (getattr(font, "size", 12) or 12) * 0.55


def _wrap(draw, paragraph: str, font, max_width: float) -> list[str]:
    """Stage 3 compatible simple word wrapper (used for plain helper calls)."""
    words = paragraph.split()
    if not words:
        return [""]
    result, current = [], words[0]
    for word in words[1:]:
        candidate = current + " " + word
        if _text_width(draw, candidate, font) <= max_width:
            current = candidate
        else:
            result.append(current)
            current = word
    result.append(current)
    return result


def _draw(draw, xy, text: str, font, fill, direction: str | None = None):
    """Stage 3 compatible text drawing helper with optional explicit direction."""
    use_raqm = bidi.raqm_available()
    direction = direction or ("rtl" if _has_rtl(text) else "ltr")
    if use_raqm:
        draw.text(
            xy,
            text,
            font=font,
            fill=fill,
            direction=direction,
            language="fa" if direction == "rtl" else "en",
            anchor="la",
        )
    else:
        draw.text(xy, bidi.shape_text(text, direction, False), font=font, fill=fill)


def _new_page(style: Style, options: RenderOptions, page_no: int, total: int | None = None):
    """Create a page with rules, margins, disclosure label and page number."""
    im = Image.new("RGB", (options.page_width, options.page_height), style.paper)
    d = ImageDraw.Draw(im)
    left = options.margin_left if options.margin_left is not None else style.left
    right = options.margin_right if options.margin_right is not None else style.right
    top = options.margin_top if options.margin_top is not None else style.top
    bottom = options.margin_bottom if options.margin_bottom is not None else style.bottom

    d.line((left, 55, left, options.page_height - 55), fill=style.margin, width=3)

    if style.header_band is not None:
        d.rectangle((0, 0, options.page_width, 44), fill=style.header_band)
        label = f"ANSWER SHEET  ·  {style.disclosure_text}"
        small = resolve_font(None, 15)
        d.text((options.page_width - 600, 13), label, fill=style.header_ink or style.ink, font=small)

    small = resolve_font(None, 15)
    if options.show_disclosure:
        d.text((options.page_width - 450, options.page_height - 48), style.disclosure_text, fill=(125, 125, 125), font=small)

    if options.page_numbers:
        number = str(page_no)
        if total is not None:
            number = f"{page_no} / {total}"
        if style.page_number_bottom:
            width = _text_width(d, number, small)
            d.text(((options.page_width - width) / 2, options.page_height - 48), number, fill=(120, 120, 120), font=small)
        else:
            d.text((options.page_width - 100, 45), number, fill=(120, 120, 120), font=small)
    return im, d


# ---------------------------------------------------------------------------
# Layout
# ---------------------------------------------------------------------------

def _line_height(style: Style, options: RenderOptions) -> int:
    return int(style.font_size * options.line_spacing) + style.line_gap + 12


def _effective_margins(style: Style, options: RenderOptions) -> tuple[int, int, int, int]:
    return (
        options.margin_left if options.margin_left is not None else style.left,
        options.margin_right if options.margin_right is not None else style.right,
        options.margin_top if options.margin_top is not None else style.top,
        options.margin_bottom if options.margin_bottom is not None else style.bottom,
    )


def _tokens_to_atoms(
    tokens: Sequence[document.InlineToken],
    font,
    mono_font,
    options: RenderOptions,
    style: Style,
    content_width: float,
    usable_height: int,
    use_raqm: bool,
    ink: tuple[int, int, int],
) -> list[bidi.Atom]:
    atoms: list[bidi.Atom] = []
    for token in tokens:
        if token.kind == "math":
            image = render_math(token.value, fontsize=getattr(font, "size", style.font_size), color=ink, strict=options.strict_math)
            atoms.append(bidi.make_math_atom(token.value, image, content_width, min(usable_height, 420)))
        elif token.kind == "code":
            w = bidi.measure_text(token.value, mono_font, "ltr", use_raqm)
            atoms.append(bidi.Atom(kind="code", text=token.value, direction="ltr", width=w))
        else:
            for part in token.value.split("\n"):
                if part:
                    atoms.extend(bidi.char_atoms(part, font, use_raqm))
                atoms.append(bidi.Atom(kind="space", text=" ", direction="ltr", width=bidi.measure_text(" ", font, "ltr", use_raqm)))
    # Drop the trailing synthetic space added after each token/line.
    while atoms and atoms[-1].kind == "space":
        atoms.pop()
    return atoms


def _atoms_to_lines(
    atoms: Sequence[bidi.Atom],
    font,
    fill: tuple[int, int, int],
    max_width: float,
    base: bidi.Direction,
    kind: str,
    use_raqm: bool,
    block_id: int,
    indent: int = 0,
    decoration: str = "",
    extra_gap: int = 0,
) -> list[LayoutLine]:
    visual_lines = bidi.wrap_atoms(atoms, font, max_width, base, use_raqm)
    run_height = font.size + 10
    try:
        text_ascent = font.getmetrics()[0]
    except (AttributeError, NotImplementedError):
        text_ascent = int(font.size * 0.8)
    result: list[LayoutLine] = []
    for vline in visual_lines:
        items: list[DrawItem] = []
        line_h = max(run_height, vline.height + 8) + extra_gap
        for piece in vline.pieces:
            atom = piece.atom
            if atom.kind == "math" and atom.image is not None:
                image = atom.image
                y = max(0, 3 + text_ascent - atom.baseline) if atom.baseline else max(0, (line_h - image.height) // 2)
            elif atom.kind == "space":
                continue
            else:
                image = bidi.render_text_run(atom.text, font, atom.direction, fill, use_raqm, line_h)
                y = max(0, (line_h - image.height) // 2)
            items.append(DrawItem(x=piece.x, image=image))
        result.append(
            LayoutLine(
                height=line_h,
                kind=kind,
                items=items,
                width=vline.width,
                align=base,
                indent=indent,
                decoration=decoration,
                block_id=block_id,
                text_height=run_height,
            )
        )
    return result


def iter_block_layouts(
    blocks: Sequence[document.Block], style: Style, options: RenderOptions
) -> Iterator[BlockLayout]:
    """Lazily lay out document blocks, yielding one BlockLayout at a time."""
    left, right, top, bottom = _effective_margins(style, options)
    content_width = max(80.0, float(options.page_width - left - right))
    usable_height = max(80, options.page_height - top - bottom)
    use_raqm = bidi.raqm_available()
    extra_gap = max(0, style.line_gap + int(style.font_size * (options.line_spacing - 1.0)))
    body_font = resolve_font(options.font_path, style.font_size, style.font_weight)
    mono_font = resolve_mono_font(max(15, style.font_size - 5))
    heading_color = style.heading_color or style.ink

    for block_id, block in enumerate(blocks):
        if block.kind == "blank":
            yield BlockLayout(
                block_id, "blank", [LayoutLine(height=max(10, style.paragraph_gap // 2), kind="spacing", block_id=block_id)], gap_after=0
            )
            continue

        if block.kind == "rule":
            line = LayoutLine(height=14, kind="rule", width=content_width, block_id=block_id)
            yield BlockLayout(block_id, "rule", [line], gap_after=style.paragraph_gap)
            continue

        if block.kind == "display_math":
            image = render_math(
                block.text,
                fontsize=int(style.font_size * 1.25),
                color=style.ink,
                strict=options.strict_math,
            )
            atom = bidi.make_math_atom(block.text, image, content_width, min(usable_height - 20, 520))
            line = LayoutLine(
                height=atom.height + 18,
                kind="math",
                items=[DrawItem(x=0, image=atom.image)],  # type: ignore[arg-type]
                width=atom.width,
                align="center",
                decoration="math_bg" if style.math_bg else "",
                block_id=block_id,
            )
            yield BlockLayout(block_id, "display_math", [line], keep_together=True, gap_after=style.paragraph_gap)
            continue

        if block.kind == "code":
            lines: list[LayoutLine] = []
            for raw in block.lines or ("",):
                atoms = bidi.char_atoms(raw or " ", mono_font, use_raqm)
                vlines = bidi.wrap_atoms(atoms, mono_font, content_width - 24, "ltr", use_raqm)
                for vline in vlines:
                    img_w = max(1, int(vline.width) + 6)
                    h = mono_font.size + 12
                    items = []
                    for piece in vline.pieces:
                        if piece.atom.kind == "space":
                            continue
                        run = bidi.render_text_run(
                            piece.atom.text, mono_font, "ltr", style.code_ink or style.ink, use_raqm, h
                        )
                        items.append(DrawItem(x=piece.x, image=run))
                    lines.append(
                        LayoutLine(
                            height=h,
                            kind="code",
                            items=items,
                            width=vline.width + 24,
                            align="ltr",
                            indent=12,
                            decoration="code_bg",
                            block_id=block_id,
                        )
                    )
            keep = sum(l.height for l in lines) <= usable_height // 2
            yield BlockLayout(block_id, "code", lines, keep_together=keep, gap_after=style.paragraph_gap)
            continue

        if block.kind == "heading":
            scale = {1: 1.0, 2: 0.9, 3: 0.82}.get(block.level, 1.0)
            size = max(18, int(style.font_size * style.heading_scale * scale))
            font = resolve_font(options.font_path, size, "bold")
            direction = bidi.base_direction(block.text)
            atoms = _tokens_to_atoms(
                block.tokens, font, mono_font, options, style, content_width, usable_height, use_raqm, heading_color
            )
            lines = _atoms_to_lines(
                atoms, font, heading_color, content_width, direction, "heading", use_raqm, block_id,
                decoration=style.heading_style,
            )
            for line in lines:
                line.height += style.heading_gap
            yield BlockLayout(
                block_id,
                "heading",
                lines,
                keep_with_next=options.keep_heading_with_next,
                gap_after=style.heading_gap,
            )
            continue

        # Paragraph or list item.
        direction = bidi.base_direction(block.text)
        indent = style.list_indent * (1 + block.level) if block.kind == "list_item" else 0
        max_width = max(80.0, content_width - indent)
        tokens = block.tokens
        if block.kind == "list_item" and block.marker:
            tokens = (document.InlineToken("text", block.marker + " "),) + tokens
        atoms = _tokens_to_atoms(
            tokens, body_font, mono_font, options, style, max_width, usable_height, use_raqm, style.ink
        )
        lines = _atoms_to_lines(
            atoms, body_font, style.ink, max_width, direction, "body", use_raqm, block_id,
            indent=indent, extra_gap=extra_gap,
        )
        gap = 2 if block.kind == "list_item" else style.paragraph_gap
        yield BlockLayout(
            block_id,
            block.kind,
            lines,
            keep_together=options.avoid_splitting_paragraphs,
            gap_after=gap,
        )


# ---------------------------------------------------------------------------
# Pagination
# ---------------------------------------------------------------------------

def paginate_blocks(
    block_layouts: Iterable[BlockLayout], style: Style, options: RenderOptions
) -> Iterator[list[LayoutLine]]:
    """Flow block layouts into pages with keep-with-next and keep-together rules."""
    _, _, top, bottom = _effective_margins(style, options)
    usable = max(80, options.page_height - top - bottom)
    page: list[LayoutLine] = []
    y = 0

    def block_height(block: BlockLayout) -> int:
        return sum(l.height for l in block.lines) + block.gap_after

    def emit() -> list[LayoutLine]:
        nonlocal page, y
        done = page
        page, y = [], 0
        return done

    def place(block: BlockLayout) -> None:
        nonlocal y
        for line in block.lines:
            page.append(line)
            y += line.height
        y += block.gap_after

    stream = iter(block_layouts)
    current = next(stream, None)
    while current is not None:
        following = next(stream, None)
        needed = block_height(current)
        gap_before = style.paragraph_gap if page and current.kind not in ("blank", "list_item") else 0

        if following is not None and current.keep_with_next:
            # Keep a heading with at least two lines (or the whole following
            # short block) so no heading is stranded at the bottom of a page.
            follow_count = min(2, len(following.lines))
            follow_height = sum(l.height for l in following.lines[:follow_count])
            needed += follow_height + following.gap_after

        if y + needed + gap_before > usable and page:
            yield emit()

        if needed <= usable:
            place(current)
            current = following
            continue

        # The block is larger than the space remaining on this page.
        lines = current.lines
        total_h = sum(l.height for l in lines)
        if current.keep_together and total_h <= usable:
            if page:
                yield emit()
            place(current)
            current = following
            continue

        avail = usable - y
        fit, used = 0, 0
        for line in lines:
            if used + line.height > avail:
                break
            used += line.height
            fit += 1
        # Avoid a single-line orphan or a single-line widow.
        if len(lines) >= 4 and fit > 0 and (fit < 2 or len(lines) - fit < 2):
            yield emit()
            fit = 0
        if fit == 0 and page:
            yield emit()

        for line in lines[:fit]:
            page.append(line)
            y += line.height
        rest = lines[fit:]
        if rest:
            # Continue the remainder of this block before the following blocks.
            stream = chain((following,) if following is not None else (), stream)
            current = BlockLayout(
                current.block_id,
                current.kind,
                rest,
                keep_together=False,
                keep_with_next=False,
                gap_after=current.gap_after,
            )
        else:
            y += current.gap_after
            current = following

    if page:
        yield page
    else:
        yield []  # empty input still produces one labelled page


# ---------------------------------------------------------------------------
# Drawing
# ---------------------------------------------------------------------------

def _composite_line(page: Image.Image, line: LayoutLine, y: int, style: Style, options: RenderOptions) -> None:
    """Draw decorations on ``page`` and alpha-composite all line images."""
    draw = ImageDraw.Draw(page)
    left, right, top, bottom = _effective_margins(style, options)
    content_right = float(options.page_width - right)
    content_width = max(1.0, content_right - left)

    if line.kind == "rule":
        mid = y + line.height // 2
        draw.line((left, mid, content_right, mid), fill=style.rule, width=2)
        return
    if line.kind == "spacing":
        return

    if line.align == "rtl":
        x0 = content_right - line.width
    elif line.align == "center":
        x0 = left + (content_width - line.width) / 2
    else:
        x0 = float(left)
    x0 += line.indent

    if line.decoration == "code_bg" and style.code_bg:
        draw.rectangle((left, y, content_right, y + line.height), fill=style.code_bg)
    elif line.decoration == "math_bg" and style.math_bg:
        draw.rectangle((left + 20, y, content_right - 20, y + line.height), fill=style.math_bg, outline=style.rule, width=1)
    elif line.kind == "heading":
        color = style.heading_color or style.ink
        if line.decoration == "underline":
            draw.line((left, y + line.height - 5, content_right, y + line.height - 5), fill=style.rule, width=2)
        elif line.decoration == "bar":
            bar_x = content_right + 9 if line.align == "rtl" else left - 10
            draw.line((bar_x, y + 3, bar_x, y + line.height - 8), fill=color, width=5)
        elif line.decoration == "boxed":
            draw.rounded_rectangle(
                (x0 - 12, y + 2, x0 + line.width + 12, y + line.height - 6),
                radius=6,
                outline=color,
                width=2,
            )
        elif line.decoration == "centered":
            cx = left + content_width / 2
            draw.line((cx - content_width * 0.25, y + line.height - 5, cx + content_width * 0.25, y + line.height - 5), fill=style.rule, width=1)
    elif style.ruled and line.kind == "body" and line.text_height:
        rule_y = y + line.text_height + 2
        draw.line((55, rule_y, content_right + right - 55, rule_y), fill=style.rule, width=style.rule_width)

    for item in line.items:
        page.paste(item.image, (int(round(x0 + item.x)), int(round(y))), item.image)


def _compose_page(
    lines: Sequence[LayoutLine], style: Style, options: RenderOptions, page_no: int, total: int | None = None
) -> Image.Image:
    _, _, top, _ = _effective_margins(style, options)
    page, _ = _new_page(style, options, page_no, total)
    y = top
    for line in lines:
        _composite_line(page, line, y, style, options)
        y += line.height
    return page


def _output_path(output: Path, page_no: int, total: int) -> Path:
    if total == 1:
        return output
    return output.with_name(f"{output.stem}-{page_no:02d}{output.suffix}")


def render_pages(
    text: str,
    output: str,
    style_name: str = "classic",
    font_path: str | None = None,
    *,
    options: RenderOptions | None = None,
    **option_overrides,
) -> list[str]:
    """Render ``text`` into one or more PNG pages and return their paths.

    Compatible with Stage 3's positional signature; keyword arguments override
    fields of :class:`RenderOptions`.
    """
    overrides = dict(option_overrides)
    style_name = overrides.pop("style", style_name)
    font_alias = overrides.pop("font", None)
    if font_path is None:
        font_path = font_alias
    style = get_style(style_name)
    opts = replace(options) if options is not None else RenderOptions()
    if font_path is not None:
        opts = replace(opts, font_path=font_path)
    unknown = set(overrides) - {f.name for f in RenderOptions.__dataclass_fields__.values()}
    if unknown:
        raise TypeError(f"Unknown render option(s): {', '.join(sorted(unknown))}")
    if overrides:
        opts = replace(opts, **overrides)

    if opts.line_spacing <= 0:
        raise ValueError("line_spacing must be positive")
    if opts.max_pages < 1:
        raise ValueError("max_pages must be at least 1")

    if _has_rtl(text) and not bidi.raqm_available() and (bidi.arabic_reshaper is None or bidi.get_display is None):
        raise RuntimeError(
            "Pillow RAQM is unavailable; cannot safely render Persian RTL text. "
            "Install libraqm0 or arabic-reshaper + python-bidi."
        )

    out = Path(output)
    out.parent.mkdir(parents=True, exist_ok=True)
    blocks = document.parse_document(text)

    # A cheap counting pass lets us print "page N / total" without buffering
    # rendered page images in memory for long documents.
    total: int | None = None
    if opts.total_pages:
        total = sum(1 for _ in paginate_blocks(iter_block_layouts(blocks, style, opts), style, opts))
        if total > opts.max_pages:
            raise RuntimeError(f"Document exceeds max_pages={opts.max_pages}")

    outputs: list[str] = []
    for page_no, lines in enumerate(paginate_blocks(iter_block_layouts(blocks, style, opts), style, opts), 1):
        if page_no > opts.max_pages:
            raise RuntimeError(f"Document exceeds max_pages={opts.max_pages}")
        image = _compose_page(lines, style, opts, page_no, total)
        # Stream each finished page to disk so memory stays O(1 page).
        target = _output_path(out, page_no, total or 2)
        image.save(target, "PNG", optimize=True)
        outputs.append(str(target))

    if len(outputs) == 1 and total is None:
        numbered = Path(outputs[0])
        if numbered != out:
            numbered.replace(out)
            outputs[0] = str(out)

    return outputs
