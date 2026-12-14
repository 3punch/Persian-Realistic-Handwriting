import pytest

from prh.persian import normalize, unknown_charset_chars


def test_arabic_to_persian_letters():
    assert normalize("يكي") == "یکی"
    assert normalize("كتاب") == "کتاب"


def test_tashkeel_and_tatweel_removed():
    assert normalize("مَدْرَسـه") == "مدرسه"


def test_directional_marks_and_zwj_removed():
    assert normalize("\u200eسلام\u200d \ufeff") == "سلام"


def test_zwnj_preserved():
    assert normalize("می‌روم") == "می‌روم"  # ZWNJ kept


def test_whitespace_collapsed():
    assert normalize("  سلام   دنیا \n") == "سلام دنیا"


def test_digit_modes():
    assert normalize("سال 1402", digit_mode="fa") == "سال ۱۴۰۲"
    assert normalize("سال ۱۴۰۲", digit_mode="ascii") == "سال 1402"
    assert normalize("٢٠٢٤", digit_mode="fa") == "۲۰۲۴"


def test_invalid_digit_mode():
    with pytest.raises(ValueError):
        normalize("x", digit_mode="binary")


def test_unknown_charset():
    assert unknown_charset_chars("سلام") == []
    assert unknown_charset_chars("سلامΩ") == ["Ω"]
