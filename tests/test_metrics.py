import pytest

from prh.metrics import char_error_rate, corpus_error_rates, word_error_rate


def test_cer_exact_match():
    assert char_error_rate("سلام دنیا", "سلام دنیا") == 0.0


def test_cer_normalization_makes_equal():
    assert char_error_rate("كتاب", "کتاب") == 0.0  # Arabic kaf vs Persian kaf


def test_cer_one_substitution():
    # 5 chars, 1 edit -> 0.2
    assert char_error_rate("سلامت", "سلامم", normalize_text=False) == pytest.approx(0.2)


def test_cer_empty_ref_raises():
    with pytest.raises(ValueError):
        char_error_rate("x", "")


def test_wer():
    assert word_error_rate("این یک آزمون است", "این یک آزمون است") == 0.0
    # one substitution + one deletion over 4 words -> 0.5
    assert word_error_rate("این آزمون", "این یک آزمون است", normalize_text=False) == pytest.approx(0.5)


def test_corpus_rates():
    out = corpus_error_rates(["abc", "xyz"], ["abc", "xyZ"])
    assert out["micro_cer"] == pytest.approx(1 / 6)
    assert out["macro_cer"] == pytest.approx((0.0 + 1 / 3) / 2)
