"""Recognizer protocol — pluggable OCR backend."""

from __future__ import annotations

from typing import Protocol

import numpy as np


class Recognizer(Protocol):
    def recognize(self, image: np.ndarray) -> str:
        """Recognize a single line image (grayscale or BGR) -> raw text."""
        ...

    def recognize_batch(self, images: list[np.ndarray]) -> list[str]:
        ...


class MockOCR:
    """Deterministic stub recognizer — tests and dry runs without model weights.

    Returns ``preset`` text for every call (or a per-call list), letting
    feedback/ranking logic be exercised offline.
    """

    def __init__(self, preset: str | list[str] = ""):
        self.preset = preset
        self.calls = 0

    def recognize(self, image: np.ndarray) -> str:
        if isinstance(self.preset, list):
            out = self.preset[min(self.calls, len(self.preset) - 1)]
        else:
            out = self.preset
        self.calls += 1
        return out

    def recognize_batch(self, images: list[np.ndarray]) -> list[str]:
        return [self.recognize(im) for im in images]
