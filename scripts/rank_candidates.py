#!/usr/bin/env python3
"""رتبه‌بندی n نمونه‌ی تولیدشده با OCR (حلقه‌ی بازخورد) و انتخاب بهترین.

مثال (با جمع‌آوری خروجی چند بار اجرای generate_line.py):
    python scripts/rank_candidates.py \
        --images outputs/samples/*.png --target "متن هدف"
    python scripts/rank_candidates.py --images out/*.png --target-file row.json \
        --backend trocr --trocr-model model_zoo/trocr-fa

متن هدف: --target "..." یا --target-file (json با کلید text یا khatt_record).
خروجی: جدول CER هر نمونه + index بهترین، و در صورت --json خروجی ماشین‌خوان.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import cv2

from prh.feedback import best_of_n
from prh.ocr.base import MockOCR


def _build_recognizer(backend: str, trocr_model: str | None = None):
    if backend == "mock":
        return MockOCR()
    if backend == "trocr":
        if not trocr_model:
            raise ValueError("--trocr-model is required with --backend trocr")
        from prh.ocr import load_recognizer

        return load_recognizer(trocr_model)
    raise ValueError(f"unsupported OCR backend: {backend}")


def main() -> int:
    ap = argparse.ArgumentParser(description="Best-of-N ranking via OCR feedback")
    ap.add_argument("--images", required=True, nargs="+", help="نمونه‌های تولیدشده")
    ap.add_argument("--target", help="متن هدف")
    ap.add_argument("--target-file", help="JSON حاوی متن هدف")
    ap.add_argument("--backend", default="mock", choices=["mock", "trocr"])
    ap.add_argument("--trocr-model", default=None, help="مسیر/آیدی مدل TrOCR")
    ap.add_argument("--json", dest="json_out", help="ذخیره‌ی نتیجه به JSON")
    args = ap.parse_args()

    target = args.target
    if args.target_file:
        payload = json.loads(Path(args.target_file).read_text(encoding="utf-8"))
        target = payload.get("text") or payload.get("khatt_record") or target
    if not target:
        ap.error("متن هدف لازم است (--target یا --target-file)")

    images = []
    for p in args.images:
        img = cv2.imread(p, cv2.IMREAD_GRAYSCALE)
        if img is None:
            ap.error(f"تصویر خوانده نشد: {p}")
        images.append(img)

    try:
        recognizer = _build_recognizer(args.backend, args.trocr_model)
    except (FileNotFoundError, RuntimeError, ValueError) as exc:
        ap.error(str(exc))

    best, scores = best_of_n(recognizer, images, target)
    print(f"target: {target}")
    for s in scores:
        star = " <-- best" if s.index == best else ""
        print(f"[{s.index}] CER={s.cer:.3f}  pred={s.pred!r}{star}")
    print(f"best index: {best}")

    if args.json_out:
        out = {
            "target": target,
            "best_index": best,
            "scores": [vars(s) for s in scores],
        }
        Path(args.json_out).write_text(
            json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
