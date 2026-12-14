"""OCR backends."""

from .base import Recognizer
from .trocr_backend import TrOCRRecognizer, load_recognizer

__all__ = ["Recognizer", "TrOCRRecognizer", "load_recognizer"]
