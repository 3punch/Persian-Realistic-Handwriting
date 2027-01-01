from __future__ import annotations

from handwriting_engine.renderer import BlockLayout, LayoutLine, RenderOptions, paginate_blocks
from handwriting_engine.styles import STYLES


def _block(bid: int, count: int, height: int = 30, kind: str = "body", **kwargs) -> BlockLayout:
    return BlockLayout(
        block_id=bid,
        kind=kind,
        lines=[LayoutLine(height=height, kind=kind, block_id=bid) for _ in range(count)],
        **kwargs,
    )


def test_heading_kept_with_following_content():
    style = STYLES["classic"]
    options = RenderOptions(page_height=300, margin_top=50, margin_bottom=50, margin_left=100, margin_right=100)
    # Usable height = 200. Heading (40) + 3 body lines (3*40) + gaps > 200,
    # so the heading must start a fresh page with its following content.
    blocks = [
        _block(0, 3, height=40, kind="body", gap_after=10),
        _block(1, 1, height=40, kind="heading", keep_with_next=True, gap_after=10),
        _block(2, 3, height=40, kind="body", gap_after=10),
    ]
    pages = list(paginate_blocks(blocks, style, options))
    assert len(pages) >= 2
    for page in pages:
        if any(l.kind == "heading" for l in page):
            assert sum(1 for l in page if l.kind == "body") >= 2


def test_paragraph_not_split_when_it_fits_on_fresh_page():
    style = STYLES["compact"]
    options = RenderOptions(
        page_height=300, margin_top=40, margin_bottom=40, margin_left=80, margin_right=80,
        avoid_splitting_paragraphs=True,
    )
    blocks = [
        _block(0, 2, height=50, kind="body", gap_after=0),
        _block(1, 3, height=50, kind="body", keep_together=True, gap_after=0),
    ]
    pages = list(paginate_blocks(blocks, style, options))
    assert len(pages) == 2
    assert {l.block_id for l in pages[0]} == {0}
    assert {l.block_id for l in pages[1]} == {1}


def test_display_math_is_atomic():
    style = STYLES["wide"]
    options = RenderOptions(page_height=300, margin_top=40, margin_bottom=40, margin_left=80, margin_right=80)
    blocks = [
        _block(0, 2, height=70, kind="body", gap_after=10),
        _block(1, 1, height=90, kind="math", keep_together=True, gap_after=10),
    ]
    pages = list(paginate_blocks(blocks, style, options))
    math_pages = [p for p in pages if any(l.kind == "math" for l in p)]
    assert len(math_pages) == 1
    assert sum(1 for l in math_pages[0] if l.kind == "math") == 1


def test_very_long_paragraph_is_split_safely():
    style = STYLES["classic"]
    options = RenderOptions(page_height=300, margin_top=40, margin_bottom=40, margin_left=80, margin_right=80)
    blocks = [_block(0, 30, height=30, kind="body", keep_together=True, gap_after=0)]
    pages = list(paginate_blocks(blocks, style, options))
    assert len(pages) >= 4
    all_lines = [l for p in pages for l in p]
    assert len(all_lines) == 30
