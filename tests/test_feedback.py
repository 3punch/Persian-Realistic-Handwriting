"""Tests for prh.feedback (OCR cycle-consistency ranking)."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np

from prh.feedback import CandidateScore, best_of_n, score_candidate
from prh.ocr.base import MockOCR


class StubOCR:
    """Deterministic recognizer: returns preset text per call."""

    def __init__(self, outputs):
        self.outputs = list(outputs)
        self.calls = 0

    def recognize(self, image: np.ndarray) -> str:
        out = self.outputs[min(self.calls, len(self.outputs) - 1)]
        self.calls += 1
        return out


def test_score_candidate_exact_match_is_zero():
    img = np.zeros((20, 40), dtype=np.uint8)
    rec = StubOCR(["سلام"])
    s = score_candidate(rec, img, "سلام")
    assert isinstance(s, CandidateScore)
    assert s.cer == 0.0
    assert s.pred == "سلام"


def test_score_candidate_normalizes_digits():
    img = np.zeros((20, 40), dtype=np.uint8)
    rec = StubOCR(["سال ۱۴"])
    s = score_candidate(rec, img, "سال 14", normalize_text=True)
    assert s.cer == 0.0  # arabic/ascii digits normalized


def test_best_of_n_picks_lowest_cer():
    img = np.zeros((20, 40), dtype=np.uint8)
    rec = StubOCR(["xyz", "سلام", "sal!"])
    best, scores = best_of_n(rec, [img, img, img], "سلام")
    assert best == 1
    assert scores[1].cer == 0.0
    assert scores[0].cer > 0.3


def test_best_of_n_empty_raises():
    import pytest

    with pytest.raises(ValueError):
        best_of_n(MockOCR(), [], "x")
