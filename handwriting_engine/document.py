"""Parse study-note text into structured blocks.

Recognises Markdown-style headings, inline/display math, fenced code blocks,
list items and horizontal rules. Plain paragraphs are preserved as written.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Literal

TokenKind = Literal["text", "math", "code"]
BlockKind = Literal["heading", "paragraph", "display_math", "code", "list_item", "rule", "blank"]


@dataclass(frozen=True)
class InlineToken:
    kind: TokenKind
    value: str


@dataclass(frozen=True)
class Block:
    kind: BlockKind
    tokens: tuple[InlineToken, ...] = ()
    text: str = ""
    lines: tuple[str, ...] = ()
    level: int = 0
    ordered: bool = False
    list_index: int = 0
    marker: str = ""


_HEADING_RE = re.compile(r"^(#{1,3})\s+(.+?)\s*#*\s*$")
_RULE_RE = re.compile(r"^\s*(?:-{3,}|\*{3,}|_{3,})\s*$")
_BULLET_RE = re.compile(r"^(\s*)([-*•])\s+(.+)$")
_ORDERED_RE = re.compile(r"^(\s*)(\d+)[.)]\s+(.+)$")
_FENCE_RE = re.compile(r"^\s*```")


def parse_inline(text: str) -> tuple[InlineToken, ...]:
    """Split a line into text, inline ``$math$`` and inline `` `code` `` tokens.

    Only well-formed ``$...$`` pairs without surrounding whitespace are treated
    as math, so prices like ``$5 and $10`` remain ordinary text. Unmatched
    delimiters are kept literally.
    """
    tokens: list[InlineToken] = []
    buf: list[str] = []

    def flush() -> None:
        if buf:
            tokens.append(InlineToken("text", "".join(buf)))
            buf.clear()

    i = 0
    n = len(text)
    while i < n:
        ch = text[i]
        if ch == "\\" and i + 1 < n and text[i + 1] in "$`":
            buf.append(text[i + 1])
            i += 2
            continue
        if ch == "$" and not text.startswith("$$", i):
            end = text.find("$", i + 1)
            if (
                end > i + 1
                and not text[i + 1].isspace()
                and not text[end - 1].isspace()
                and "\n" not in text[i + 1 : end]
            ):
                flush()
                tokens.append(InlineToken("math", text[i + 1 : end].strip()))
                i = end + 1
                continue
        if ch == "`":
            end = text.find("`", i + 1)
            if end > i + 1:
                flush()
                tokens.append(InlineToken("code", text[i + 1 : end]))
                i = end + 1
                continue
        buf.append(ch)
        i += 1
    flush()
    return tuple(tokens) or (InlineToken("text", ""),)


def parse_document(text: str) -> list[Block]:
    """Parse input text into a sequence of layout blocks."""
    normalized = text.replace("\r\n", "\n").replace("\r", "\n")
    lines = normalized.split("\n")
    blocks: list[Block] = []
    paragraph: list[str] = []
    list_index = 0

    def flush_paragraph() -> None:
        nonlocal paragraph
        if paragraph:
            content = "\n".join(paragraph)
            tokens: list[InlineToken] = []
            for idx, part in enumerate(paragraph):
                if idx:
                    tokens.append(InlineToken("text", "\n"))
                tokens.extend(parse_inline(part))
            blocks.append(Block("paragraph", tokens=tuple(tokens), text=content))
            paragraph = []

    i = 0
    n = len(lines)
    while i < n:
        line = lines[i]
        stripped = line.strip()

        if not stripped:
            flush_paragraph()
            list_index = 0
            if blocks and blocks[-1].kind != "blank":
                blocks.append(Block("blank"))
            i += 1
            continue

        if _FENCE_RE.match(line):
            flush_paragraph()
            list_index = 0
            i += 1
            code: list[str] = []
            while i < n and not _FENCE_RE.match(lines[i]):
                code.append(lines[i])
                i += 1
            if i < n:
                i += 1  # consume closing fence
            blocks.append(Block("code", lines=tuple(code), text="\n".join(code)))
            continue

        if stripped.startswith("$$"):
            flush_paragraph()
            list_index = 0
            body = stripped[2:].strip()
            if body.endswith("$$") and len(body) >= 2:
                blocks.append(Block("display_math", text=body[:-2].strip()))
                i += 1
                continue
            math_lines: list[str] = []
            if body:
                math_lines.append(body)
            i += 1
            while i < n and "$$" not in lines[i]:
                math_lines.append(lines[i])
                i += 1
            if i < n:
                tail = lines[i].split("$$", 1)[0].strip()
                if tail:
                    math_lines.append(tail)
                i += 1
            blocks.append(Block("display_math", text=" ".join(x.strip() for x in math_lines if x.strip())))
            continue

        heading = _HEADING_RE.match(stripped)
        if heading:
            flush_paragraph()
            list_index = 0
            level = len(heading.group(1))
            content = heading.group(2)
            blocks.append(Block("heading", tokens=parse_inline(content), text=content, level=level))
            i += 1
            continue

        if _RULE_RE.match(line):
            flush_paragraph()
            list_index = 0
            blocks.append(Block("rule"))
            i += 1
            continue

        bullet = _BULLET_RE.match(line)
        ordered = _ORDERED_RE.match(line)
        if bullet or ordered:
            flush_paragraph()
            indent = len((bullet or ordered).group(1))
            content = (bullet or ordered).group(3)
            if bullet:
                list_index = 0
                marker = "•"
            else:
                list_index = int(ordered.group(2))
                marker = f"{list_index}."
            blocks.append(
                Block(
                    "list_item",
                    tokens=parse_inline(content),
                    text=content,
                    level=min(indent // 2, 3),
                    ordered=bool(ordered),
                    list_index=list_index,
                    marker=marker,
                )
            )
            i += 1
            continue

        list_index = 0
        paragraph.append(line)
        i += 1

    flush_paragraph()
    while blocks and blocks[-1].kind == "blank":
        blocks.pop()
    return blocks


def plain_text(tokens: tuple[InlineToken, ...]) -> str:
    """Return the logical text of a token sequence."""
    return "".join(token.value for token in tokens)
