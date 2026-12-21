from __future__ import annotations

import pytest

from prh import ocr
from scripts.rank_candidates import _build_recognizer


def test_trOCR_backend_uses_public_recognizer_factory(monkeypatch):
    sentinel = object()
    calls = []

    def fake_load_recognizer(model_dir):
        calls.append(model_dir)
        return sentinel

    monkeypatch.setattr(ocr, "load_recognizer", fake_load_recognizer)
    assert _build_recognizer("trocr", "local/model") is sentinel
    assert calls == ["local/model"]


def test_trocr_requires_model_path():
    with pytest.raises(ValueError, match="--trocr-model is required"):
        _build_recognizer("trocr")


def test_mock_backend_is_available_without_trocr_dependencies():
    from prh.ocr.base import MockOCR

    assert isinstance(_build_recognizer("mock"), MockOCR)
