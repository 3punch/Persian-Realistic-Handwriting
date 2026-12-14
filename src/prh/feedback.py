"""OCR feedback loop: rank generated line candidates by CER vs target text.

The generator produces plausible-looking lines; this module uses a recognizer
(TrOCR) as the judge — the "real AI" loop that guarantees the output actually
reads as the requested text. With an untrained/weak generator it still works
mechanically; quality follows recognizer quality.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .metrics import char_error_rate
from .persian import normalize


@dataclass
class CandidateScore:
    index: int
    pred: str
    cer: float


def score_candidate(
    recognizer, image: np.ndarray, target_text: str, normalize_text: bool = True
) -> CandidateScore:
    pred = recognizer.recognize(image)
    if normalize_text:
        # unify Persian/Arabic/Latin digits so ۱۴ == 14 for scoring
        pred_s = char_error_rate(
            normalize(pred, "fa"), normalize(target_text, "fa"), normalize_text=False
        )
        cer = pred_s
    else:
        cer = char_error_rate(pred, target_text, normalize_text=False)
    return CandidateScore(index=-1, pred=pred, cer=cer)


def best_of_n(
    recognizer,
    images: list[np.ndarray],
    target_text: str,
    normalize_text: bool = True,
) -> tuple[int, list[CandidateScore]]:
    """Return (best_index, all scores) — best = lowest CER."""
    if not images:
        raise ValueError("no candidate images")
    scores = [
        score_candidate(recognizer, img, target_text, normalize_text)
        for img in images
    ]
    for i, s in enumerate(scores):
        s.index = i
    best = min(range(len(scores)), key=lambda i: scores[i].cer)
    return best, scores
