"""Bidirectional text handling and Persian shaping.

Pillow's RAQM (HarfBuzz + FriBidi) is used when available. When RAQM is not
installed, a lightweight pure-Python fallback using ``arabic-reshaper`` and
``python-bidi`` keeps Persian letters joined and correctly ordered instead of
failing outright.

Text is split into directional atoms, reordered into visual order, and laid out
run by run. This keeps embedded Latin words, numbers, and rendered math images
in the correct position inside Persian (RTL) paragraphs while keeping English
paragraphs and code snippets LTR.
"""

from __future__ import annotations

import unicodedata
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Callable, Literal, Sequence

from PIL import Image, ImageDraw, ImageFont, features

try:
    import arabic_reshaper
except ImportError:  # pragma: no cover - optional fallback
    arabic_reshaper = None  # type: ignore[assignment]

try:
    from bidi.algorithm import get_display
except ImportError:  # pragma: no cover - optional fallback
    get_display = None  # type: ignore[assignment]

Direction = Literal["ltr", "rtl"]
AtomKind = Literal["text", "space", "math", "code"]

_ARABIC_PRESENTATION = (
    ("\u0590", "\u08ff"),
    ("\uFB1D", "\uFDFF"),
    ("\uFE70", "\uFEFF"),
)
_PERSIAN_PUNCTUATION = set("،؛؟«»٫٬٪")
_PAREN_MIRROR = str.maketrans({"(": ")", ")": "("})


def raqm_available() -> bool:
    """Return True if Pillow was built with libraqm."""
    return bool(features.check("raqm"))


def has_rtl(text: str) -> bool:
    """Return True when the text contains RTL (Persian/Arabic/Hebrew) characters."""
    return any(
        lo <= ch <= hi or ch in _PERSIAN_PUNCTUATION
        for ch in text
        for lo, hi in _ARABIC_PRESENTATION
    )


def base_direction(text: str, default: Direction = "ltr") -> Direction:
    """Infer paragraph direction from its first strong character."""
    for ch in text:
        cat = unicodedata.bidirectional(ch)
        if cat in ("R", "AL"):
            return "rtl"
        if cat == "L":
            return "ltr"
    return "rtl" if has_rtl(text) else default


def _char_class(ch: str) -> AtomKind | Direction:
    if ch.isspace():
        return "space"
    if (
        any(lo <= ch <= hi for lo, hi in _ARABIC_PRESENTATION)
        or ch in _PERSIAN_PUNCTUATION
        or unicodedata.bidirectional(ch) in ("R", "AL")
    ):
        return "rtl"
    if (
        ch.isascii() and (ch.isalnum() or ch == "_")
        or "\u06f0" <= ch <= "\u06f9"  # Persian digits stay LTR internally
        or unicodedata.bidirectional(ch) in ("L", "EN", "AN")
    ):
        return "ltr"
    return "neutral"


@lru_cache(maxsize=1024)
def shape_text(text: str, direction: Direction, use_raqm: bool) -> str:
    """Return text ready for plain (non-RAQM) Pillow drawing."""
    if use_raqm or direction != "rtl":
        return text
    if arabic_reshaper is None or get_display is None:
        raise RuntimeError(
            "Pillow RAQM is unavailable and arabic-reshaper/python-bidi are not "
            "installed; cannot safely render Persian RTL text."
        )
    return get_display(arabic_reshaper.reshape(text))


def measure_text(text: str, font: ImageFont.FreeTypeFont, direction: Direction, use_raqm: bool) -> float:
    """Measure a single directional run."""
    if not text:
        return 0.0
    if use_raqm:
        return float(font.getlength(text, direction=direction, language="fa" if direction == "rtl" else "en"))
    return float(font.getlength(shape_text(text, direction, False)))


def render_text_run(
    text: str,
    font: ImageFont.FreeTypeFont,
    direction: Direction,
    fill: tuple[int, int, int],
    use_raqm: bool,
    height: int | None = None,
) -> Image.Image:
    """Render a single directional run into a tightly sized RGBA image."""
    pad = 3
    width = int(measure_text(text, font, direction, use_raqm) + 2 * pad + 2)
    box_h = max(height or (font.size + 10), font.size + 10)
    image = Image.new("RGBA", (max(width, 1), box_h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(image)
    to_draw = shape_text(text, direction, use_raqm)
    if direction == "rtl" and not use_raqm:
        # A neutral run inside an RTL line (e.g. parentheses) must be mirrored
        # manually because there is no FriBidi mirroring without RAQM.
        to_draw = to_draw.translate(_PAREN_MIRROR)
    if use_raqm:
        draw.text(
            (pad, 0),
            text,
            font=font,
            fill=(*fill, 255),
            direction=direction,
            language="fa" if direction == "rtl" else "en",
            anchor="la",
        )
    else:
        draw.text((pad, 0), to_draw, font=font, fill=(*fill, 255))
    return image


@dataclass(frozen=True)
class Atom:
    """One directional, measurable unit of a logical line."""

    kind: AtomKind
    text: str
    direction: Direction
    width: float
    height: int = 0
    image: Image.Image | None = None
    neutral: bool = False
    baseline: int = 0


@dataclass(frozen=True)
class Piece:
    """An atom positioned within a laid-out visual line."""

    atom: Atom
    x: float


@dataclass(frozen=True)
class VisualLine:
    """A wrapped line in visual (left-to-right canvas) order."""

    pieces: tuple[Piece, ...]
    width: float
    height: int
    direction: Direction


def char_atoms(text: str, font: ImageFont.FreeTypeFont, use_raqm: bool) -> list[Atom]:
    """Split plain text into directional atoms."""
    atoms: list[Atom] = []
    i = 0
    n = len(text)
    while i < n:
        cls = _char_class(text[i])
        j = i + 1
        while j < n and _char_class(text[j]) == cls:
            j += 1
        chunk = text[i:j]
        direction: Direction = "ltr" if cls in ("ltr", "neutral") else "rtl"
        width = measure_text(chunk, font, direction, use_raqm)
        atoms.append(
            Atom(
                kind="space" if cls == "space" else "text",
                text=chunk,
                direction=direction,
                width=width,
                neutral=cls == "neutral",
            )
        )
        i = j
    return atoms


def resolve_directions(atoms: list[Atom], base: Direction) -> list[Atom]:
    """Resolve neutral/space atoms using surrounding strong directions."""
    strong: list[Direction | None] = []
    for atom in atoms:
        if atom.kind in ("text", "math", "code") and not atom.neutral:
            strong.append(atom.direction)
        else:
            strong.append(None)

    result: list[Atom] = []
    for idx, atom in enumerate(atoms):
        if strong[idx] is not None:
            result.append(atom)
            continue
        prev_dir = next((strong[k] for k in range(idx - 1, -1, -1) if strong[k]), None)
        next_dir = next((strong[k] for k in range(idx + 1, len(strong)) if strong[k]), None)
        resolved = prev_dir if prev_dir == next_dir else base
        result.append(
            Atom(
                kind=atom.kind,
                text=atom.text,
                direction=resolved or base,
                width=atom.width,
                height=atom.height,
                image=atom.image,
                neutral=atom.neutral,
                baseline=atom.baseline,
            )
        )
    return result


def merge_runs(atoms: list[Atom]) -> list[Atom]:
    """Merge adjacent text/space atoms sharing a resolved direction.

    Spaces are included so embedded LTR phrases keep their internal word order
    inside an RTL paragraph; ``_split_chunks`` restores wrap opportunities.
    """
    merged: list[Atom] = []
    for atom in atoms:
        if (
            merged
            and atom.kind in ("text", "space")
            and merged[-1].kind in ("text", "space")
            and merged[-1].direction == atom.direction
        ):
            prev = merged[-1]
            merged[-1] = Atom(
                kind="text",
                text=prev.text + atom.text,
                direction=prev.direction,
                width=prev.width + atom.width,
                neutral=prev.neutral and atom.neutral,
            )
        else:
            merged.append(atom)
    return merged


def _split_chunks(run: Atom, font: ImageFont.FreeTypeFont, use_raqm: bool) -> list[Atom]:
    """Split a directional run into word chunks while keeping its direction."""
    import re

    parts = re.findall(r"\S+\s*|\s+", run.text)
    chunks: list[Atom] = []
    for part in parts:
        chunks.append(
            Atom(
                kind="space" if part.isspace() else "text",
                text=part,
                direction=run.direction,
                width=measure_text(part, font, run.direction, use_raqm),
                neutral=run.neutral,
            )
        )
    return chunks


def _split_long_atom(atom: Atom, font: ImageFont.FreeTypeFont, max_width: float, use_raqm: bool) -> list[Atom]:
    """Split an unbreakable text/code atom that exceeds the line width."""
    if atom.kind == "math" or len(atom.text) <= 1:
        return [atom]
    chunks: list[Atom] = []
    current = ""
    current_width = 0.0
    for ch in atom.text:
        trial = current + ch
        w = measure_text(trial, font, atom.direction, use_raqm)
        if current and w > max_width:
            chunks.append(
                Atom(
                    kind=atom.kind,
                    text=current,
                    direction=atom.direction,
                    width=current_width,
                )
            )
            current, current_width = ch, measure_text(ch, font, atom.direction, use_raqm)
        else:
            current, current_width = trial, w
    if current:
        chunks.append(Atom(kind=atom.kind, text=current, direction=atom.direction, width=current_width))
    return chunks


def wrap_atoms(
    atoms: Sequence[Atom],
    font: ImageFont.FreeTypeFont,
    max_width: float,
    base: Direction,
    use_raqm: bool,
) -> list[VisualLine]:
    """Wrap logical atoms into visual lines aligned to the paragraph direction."""
    # Resolve neutral runs first, then merge same-direction runs so that
    # punctuation/hyphens inside an embedded LTR phrase stay with that phrase.
    resolved = merge_runs(resolve_directions(list(atoms), base))
    chunks: list[Atom] = []
    for run in resolved:
        if run.kind in ("math", "code") or " " not in run.text:
            chunks.append(run)
        else:
            chunks.extend(_split_chunks(run, font, use_raqm))

    expanded: list[Atom] = []
    for atom in chunks:
        if atom.width <= max_width:
            expanded.append(atom)
        else:
            expanded.extend(_split_long_atom(atom, font, max_width, use_raqm))

    raw_lines: list[list[Atom]] = []
    current: list[Atom] = []
    current_width = 0.0
    for atom in expanded:
        if atom.kind == "space" and not current:
            continue  # no leading spaces
        if current and current_width + atom.width > max_width:
            # Drop trailing whitespace at a line break.
            while current and current[-1].kind == "space":
                current_width -= current.pop().width
            if current:
                raw_lines.append(current)
            current, current_width = [], 0.0
            if atom.kind == "space":
                continue
        current.append(atom)
        current_width += atom.width
    if current:
        while current and current[-1].kind == "space":
            current.pop()
        if current:
            raw_lines.append(current)
    if not raw_lines:
        raw_lines.append([])

    lines: list[VisualLine] = []
    for raw in raw_lines:
        # Reverse whole directional runs (not individual words) for RTL lines.
        logical_runs = merge_runs(raw)
        line_atoms = list(reversed(logical_runs)) if base == "rtl" else logical_runs
        visual_runs = merge_runs(line_atoms)
        x = 0.0
        pieces: list[Piece] = []
        for atom in visual_runs:
            if atom.kind == "space" and atom.width == 0:
                continue
            pieces.append(Piece(atom=atom, x=x))
            x += atom.width
        line_height = max((a.height for a in raw if a.image is not None), default=0)
        lines.append(VisualLine(pieces=tuple(pieces), width=x, height=line_height, direction=base))
    return lines


def make_math_atom(
    expr: str,
    image: Image.Image,
    max_width: float,
    max_height: float,
) -> Atom:
    """Build a math atom, scaling down if necessary to fit the content area."""
    scale = 1.0
    if image.width > max_width:
        scale = max_width / image.width
    if image.height * scale > max_height:
        scale = min(scale, max_height / image.height)
    if scale < 1.0:
        image = image.resize(
            (max(1, int(image.width * scale)), max(1, int(image.height * scale))),
            Image.Resampling.LANCZOS,
        )
    baseline = int(image.info.get("math_baseline", 0) * scale)
    return Atom(
        kind="math",
        text=expr,
        direction="ltr",
        width=float(image.width),
        height=image.height,
        image=image,
        baseline=baseline,
    )
