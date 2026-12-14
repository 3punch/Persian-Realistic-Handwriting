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
