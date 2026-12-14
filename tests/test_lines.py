import numpy as np

from prh.lines import find_text_lines
from prh.preprocess import binarize_ink, remove_rules


def _make_page(h=600, w=800, bands=((50, 120), (200, 270), (350, 430))):
    """White page with black ink blobs in the given y-bands."""
    page = np.full((h, w), 255, np.uint8)
    rng = np.random.default_rng(7)
    for y0, y1 in bands:
        for y in range(y0, y1):
            x_start = rng.integers(60, 120)
            x_end = x_start + rng.integers(400, 600)
            page[y, x_start:x_end] = rng.integers(0, 90)
    return page


def test_find_three_lines():
    ink = binarize_ink(_make_page())
    boxes = find_text_lines(ink)
    assert len(boxes) == 3
    # top-to-bottom order
    assert boxes[0].y0 < boxes[1].y0 < boxes[2].y0


def test_lines_have_tight_x_bounds():
    ink = binarize_ink(_make_page())
    for box in find_text_lines(ink):
        assert box.width < 800 * 0.95  # not full page width
        assert box.height > 10


def test_rules_removed_not_lines():
    page = _make_page()
    # add a ruled line across the page (exam paper)
    page[290, :] = 0
    page[291, :] = 0
    ink = binarize_ink(page)
    cleaned = remove_rules(ink)
    # the rule rows should now be empty
    assert cleaned[290:292, :].sum() == 0
    boxes = find_text_lines(cleaned)
    assert len(boxes) == 3


def test_empty_page():
    ink = binarize_ink(np.full((200, 200), 255, np.uint8))
    assert find_text_lines(ink) == []


def test_merged_lines_split_at_valleys():
    # five text lines, the middle pair bridged into one band -> exactly 5 boxes
    page = np.full((600, 600), 255, np.uint8)
    rng = np.random.default_rng(3)
    for y0, y1 in ((60, 110), (150, 200), (240, 290), (330, 380), (470, 520)):
        for y in range(y0, y1):
            page[y, 80:500] = rng.integers(0, 90)
    # bridge between the 3rd and 4th bands (rows 290-330) to merge them
    for y in range(290, 330):
        page[y, 280:300] = rng.integers(0, 90)
    ink = binarize_ink(page)
    boxes = find_text_lines(ink)
    assert len(boxes) == 5


def test_single_line_not_shredded():
    # a single text line with dots and descenders must stay ONE box
    page = np.full((300, 600), 255, np.uint8)
    rng = np.random.default_rng(5)
    for y in range(100, 160):  # core
        page[y, 80:500] = rng.integers(0, 90)
    for y in range(80, 100, 3):  # sparse dots above
        page[y, rng.integers(100, 450): rng.integers(460, 500)] = 40
    for y in range(160, 185, 3):  # sparse descenders below
        page[y, 200:230] = 60
    ink = binarize_ink(page)
    boxes = find_text_lines(ink)
    assert len(boxes) == 1
