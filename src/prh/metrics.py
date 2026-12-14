"""Recognition metrics: Character/Word Error Rate with Persian normalization."""

from __future__ import annotations

from editdistance import eval as _levenshtein

from .persian import normalize


def char_error_rate(pred: str, ref: str, normalize_text: bool = True) -> float:
    """CER = edit-distance(pred, ref) / len(ref)."""
    if normalize_text:
        pred, ref = normalize(pred), normalize(ref)
    if not ref:
        raise ValueError("reference text is empty")
    return _levenshtein(pred, ref) / len(ref)


def word_error_rate(pred: str, ref: str, normalize_text: bool = True) -> float:
    """WER = word-level edit distance / number of reference words."""
    if normalize_text:
        pred, ref = normalize(pred), normalize(ref)
    ref_words, pred_words = ref.split(), pred.split()
    if not ref_words:
        raise ValueError("reference text has no words")
    return _levenshtein(pred_words, ref_words) / len(ref_words)


def corpus_error_rates(preds: list[str], refs: list[str]) -> dict[str, float]:
    """Micro (pooled) and macro (mean per sample) CER/WER over a corpus."""
    if len(preds) != len(refs) or not preds:
        raise ValueError("preds/refs must be non-empty and of equal length")
    total_cer, total_wer = 0, 0
    n_chars, n_words = 0, 0
    macro_cer, macro_wer = 0.0, 0.0
    for pred, ref in zip(preds, refs):
        p, r = normalize(pred), normalize(ref)
        if not r:
            continue
        total_cer += _levenshtein(p, r)
        n_chars += len(r)
        rw, pw = r.split(), p.split()
        if rw:
            total_wer += _levenshtein(pw, rw)
            n_words += len(rw)
            macro_wer += _levenshtein(pw, rw) / len(rw)
        macro_cer += _levenshtein(p, r) / len(r)
    n = len(preds)
    return {
        "micro_cer": total_cer / max(n_chars, 1),
        "micro_wer": total_wer / max(n_words, 1),
        "macro_cer": macro_cer / n,
        "macro_wer": macro_wer / n,
    }
