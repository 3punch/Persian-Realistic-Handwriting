"""Persian / Arabic text utilities: normalization and charset handling.

All OCR evaluation and model conditioning must go through :func:`normalize`
so that visually identical variants (ي/ی, ك/ک, tashkeel, directional marks)
are compared consistently.
"""

from __future__ import annotations

import re

# --- canonical alphabet -------------------------------------------------
# 32 Persian letters + common Arabic-letter variants that appear in Persian
# text (آ ء ئ ة ى هـ forms), ZWNJ, Persian/Arabic-Indic/Latin digits,
# whitespace and common punctuation.
PERSIAN_LETTERS = "ابپتثجچحخدذرزژسشصضطظعغفقکگلمنوهی"
EXTRA_LETTERS = "آأإؤئءۀةىـ"  # hamza forms, heh-yeh, alif maqsura, tatweel
DIGITS = "۰۱۲۳۴۵۶۷۸۹" + "٠١٢٣٤٥٦٧٨٩" + "0123456789"
PUNCTUATION = "،؛؟!.,:؛«»()[]{}؟…-–—_/\\\"'%+=<>*&@#$~^|`" + "‌"  # ZWNJ kept
WHITESPACE = " \t\n\r\u00a0"

CHARSET = (
    PERSIAN_LETTERS
    + EXTRA_LETTERS
    + DIGITS
    + PUNCTUATION
    + WHITESPACE
)

# --- translation tables -------------------------------------------------

_ARABIC_TO_PERSIAN = str.maketrans(
    {
        "ي": "ی",  # Arabic Yeh -> Persian Yeh
        "ى": "ی",  # Alif Maqsura -> Persian Yeh
        "ك": "ک",  # Arabic Kaf -> Persian Kaf
        "ة": "ه",  # Teh Marbuta -> Heh
    }
)

_PERSIAN_DIGITS = "۰۱۲۳۴۵۶۷۸۹"
_ARABIC_DIGITS = "٠١٢٣٤٥٦٧٨٩"

_TO_PERSIAN_DIGITS = str.maketrans(
    {**{d: _PERSIAN_DIGITS[i] for i, d in enumerate("0123456789")},
     **{d: _PERSIAN_DIGITS[i] for i, d in enumerate(_ARABIC_DIGITS)}}
)
_TO_ASCII_DIGITS = str.maketrans(
    {**{d: str(i) for i, d in enumerate(_PERSIAN_DIGITS)},
     **{d: str(i) for i, d in enumerate(_ARABIC_DIGITS)}}
)

# tashkeel / harakat, superscript alef, tatweel, zero-width joiner,
# directional marks, BOM, zero-width space — all removed.
_REMOVE_RE = re.compile(
    "["
    "\u064b-\u065f"  # fathatan .. sukun, marks
    "\u0670"        # superscript alef
    "\u0640"        # tatweel
    "\u200b"        # zero-width space
    "\u200d"        # zero-width joiner
    "\u200e\u200f"  # LRM / RLM
    "\u061c"        # Arabic letter mark
    "\ufeff"        # BOM
    "]"
)

_WHITESPACE_RE = re.compile(r"\s+")


def normalize(text: str, digit_mode: str = "keep") -> str:
    """Normalize Persian/Arabic text for evaluation and model targets.

    - Arabic Yeh/Kaf/Alif-Maqsura/Teh-Marbuta -> Persian canonical forms
    - remove tashkeel, tatweel, zero-width and directional marks
    - collapse whitespace
    - digits: ``keep`` | ``fa`` (۰-۹) | ``ascii`` (0-9)

    ZWNJ (U+200C) is preserved: it is orthographically meaningful in Persian.
    """
    if digit_mode not in ("keep", "fa", "ascii"):
        raise ValueError(f"invalid digit_mode: {digit_mode!r}")

    text = text.translate(_ARABIC_TO_PERSIAN)
    text = _REMOVE_RE.sub("", text)
    if digit_mode == "fa":
        text = text.translate(_TO_PERSIAN_DIGITS)
    elif digit_mode == "ascii":
        text = text.translate(_TO_ASCII_DIGITS)
    text = _WHITESPACE_RE.sub(" ", text).strip()
    return text


def unknown_charset_chars(text: str) -> list[str]:
    """Return unique characters of `text` outside :data:`CHARSET`."""
    seen: set[str] = set()
    out: list[str] = []
    for ch in text:
        if ch not in CHARSET and ch not in seen:
            seen.add(ch)
            out.append(ch)
    return out
