from __future__ import annotations

from PIL import ImageFont

from handwriting_engine import bidi, document
from handwriting_engine.renderer import resolve_font


def _atoms(text: str):
    font = resolve_font(None, 30, "regular")
    return bidi.char_atoms(text, font, bidi.raqm_available())


def test_direction_detection():
    assert bidi.has_rtl("سلام دنیا")
    assert not bidi.has_rtl("Hello world")
    assert bidi.base_direction("الگوریتم Dijkstra") == "rtl"
    assert bidi.base_direction("Dijkstra الگوریتم") == "ltr"  # first strong char wins
    assert bidi.base_direction("Dijkstra algorithm") == "ltr"
    assert bidi.base_direction("123 ...") == "ltr"


def test_mixed_rtl_ltr_order_keeps_english_phrase_intact():
    text = "وزن‌های نامنفی (non-negative weights) کوتاه‌ترین"
    font = resolve_font(None, 30, "regular")
    use_raqm = bidi.raqm_available()
    lines = bidi.wrap_atoms(_atoms(text), font, 2000, "rtl", use_raqm)
    assert len(lines) == 1
    rendered = "".join(p.atom.text for p in lines[0].pieces)
    # Visual left-to-right order: Persian tail, mirrored parens, intact LTR
    # phrase, then the Persian head on the right.
    assert "non-negative weights" in rendered
    assert rendered.index("کوتاه‌ترین") < rendered.index("non-negative weights") < rendered.index("نامنفی")
    assert "non-negative" in rendered and "weights" in rendered
    assert "weights non-negative" not in rendered


def test_persian_digits_and_punctuation():
    text = "عدد ۱۲۳ و ۴۵٫۶، نتیجه: ۷؟"
    font = resolve_font(None, 30, "regular")
    lines = bidi.wrap_atoms(_atoms(text), font, 2000, "rtl", bidi.raqm_available())
    assert len(lines) == 1
    rendered = "".join(p.atom.text for p in lines[0].pieces)
    assert "۱۲۳" in rendered
    assert "۴۵٫۶" in rendered
    assert "،" in rendered and "؟" in rendered


def test_english_paragraph_stays_ltr():
    text = "Dijkstra (1959) finds shortest paths in O((V + E) log V)."
    font = resolve_font(None, 30, "regular")
    lines = bidi.wrap_atoms(_atoms(text), font, 2000, "ltr", bidi.raqm_available())
    assert len(lines) == 1
    assert "Dijkstra (1959)" in "".join(p.atom.text for p in lines[0].pieces)
    assert lines[0].direction == "ltr"


def test_wrapping_long_mixed_paragraph():
    text = "الگوریتم دایکسترا در گرافی با وزن‌های نامنفی (non-negative weights) مسیر کوتاه‌ترین را پیدا می‌کند و سپس نتیجه را چاپ می‌کند."
    font = resolve_font(None, 30, "regular")
    lines = bidi.wrap_atoms(_atoms(text), font, 360, "rtl", bidi.raqm_available())
    assert len(lines) > 1
    assert all(line.width <= 360 + 1 for line in lines)
