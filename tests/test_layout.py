"""Tests for prh.layout (RTL page assembly)."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np

from prh.layout import assemble_page


def white(w, h):
    return np.full((h, w), 255, dtype=np.uint8)


def test_assemble_page_default_a4():
    page = assemble_page([white(500, 60)])
    assert page.shape == (3508, 2480)
    assert page.dtype == np.uint8
    assert (page == 255).all()  # only one short line -> mostly blank


def test_assemble_page_right_alignment():
    line = np.zeros((30, 100), dtype=np.uint8)  # black ink
    page = assemble_page([line], width=1000, height=200, margin=50,
                         right_align=True)
    ink_cols = np.where((page == 0).any(axis=0))[0]
    # right edge of ink should be at width - margin - 1 = 949
    assert ink_cols.max() == 949
    assert ink_cols.min() > 700  # clustered on the right


def test_assemble_page_ink_merge():
    a = np.full((20, 50), 255, dtype=np.uint8)
    a[5:15, 10:20] = 0
    b = np.full((20, 50), 255, dtype=np.uint8)
    b[5:15, 30:40] = 0
    page = assemble_page([a, b], width=200, height=200, margin=10, line_gap=5)
    assert (page == 0).sum() == 100 + 100  # no overlap, min-ink merge


def test_assemble_page_stops_when_full():
    lines = [white(50, 20) for _ in range(100)]
    page = assemble_page(lines, width=100, height=100, margin=5,
                         line_gap=2)
    # overflow lines are dropped, page not crashed
    assert page.shape == (100, 100)


def test_assemble_page_resizes_wide_line():
    wide = np.zeros((30, 400), dtype=np.uint8)
    page = assemble_page([wide], width=200, height=100, margin=10)
    ink_cols = np.where((page == 0).any(axis=0))[0]
    assert ink_cols.max() - ink_cols.min() + 1 <= 200 - 2 * 10 + 1


def test_assemble_page_seed_reproducible():
    line = np.zeros((30, 60), dtype=np.uint8)
    p1 = assemble_page([line, line], width=300, height=120, margin=10,
                       line_gap=10, baseline_jitter=3, seed=7)
    p2 = assemble_page([line, line], width=300, height=120, margin=10,
                       line_gap=10, baseline_jitter=3, seed=7)
    assert (p1 == p2).all()
