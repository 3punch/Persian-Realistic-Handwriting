#!/usr/bin/env python
"""Create a synthetic Persian handwriting-ish line dataset (bootstrapping).

Printed rendering + per-"writer" distortions (slant, ink width, size, noise,
blur) produce style groups. This is TRAINING-DATA bootstrapping only — the
final output style comes from real user samples via the style encoder, not
from fonts. Used to smoke-test and pretrain content control.

Usage:
    python scripts/make_synthetic_lines.py --out data/synthetic --writers 12 --per-writer 40
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

WORDS = [
    "سلام", "دنیا", "کتاب", "مدرسه", "دانشگاه", "ریاضی", "فیزیک", "شیمی",
    "برنامه", "نویسی", "کامپیوتر", "نرم‌افزار", "طراحی", "الگوریتم", "داده",
    "مدل", "زبان", "فارسی", "خط", "دست‌نویس", "آزمون", "پایانترم", "تمرین",
    "جواب", "سوال", "نمره", "استاد", "دانشجو", "کلاس", "درس", "متن", "جمله",
    "کلمه", "عدد", "سال", "ماه", "روز", "شب", "آب", "نان", "گل", "درخت",
    "۱۲۳", "۴۵۶", "۷۸۹", "۱۴۰۲", "۲۵", "۹۸",
    "این یک آزمون است", "خط خوب", "تمرین روزانه", "نمونه متن فارسی",
]


def render_style_line(
    text: str,
    font_path: str,
    font_px: int,
    slant: float,
    thickness: int,
    noise: float,
    blur: float,
    rng: random.Random,
) -> np.ndarray:
    import cv2

    from prh.gen.glyph import shape_persian

    from PIL import Image, ImageDraw, ImageFont

    font = ImageFont.truetype(font_path, size=font_px)
    visual = shape_persian(text)
    probe = Image.new("L", (8, 8), 0)
    bbox = ImageDraw.Draw(probe).textbbox((0, 0), visual, font=font)
    tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
    margin = rng.randint(10, 24)
    w = tw + 2 * margin
    h = int(font_px * 1.8)
    canvas = Image.new("L", (w, h), 255)
    draw = ImageDraw.Draw(canvas)
    draw.text((margin - bbox[0], (h - th) // 2 - bbox[1]), visual, fill=0, font=font)
    arr = np.asarray(canvas)

    # ink thickness
    if thickness > 0:
        k = np.ones((thickness, thickness), np.uint8)
        arr = cv2.dilate(255 - arr, k, iterations=1)
        arr = 255 - cv2.erode(arr, k, iterations=1)
    # slant (shear)
    if abs(slant) > 1e-3:
        M = np.float32([[1, slant, -slant * h / 2], [0, 1, 0]])
        arr = cv2.warpAffine(
            arr, M, (w, h), flags=cv2.INTER_LINEAR, borderValue=255
        )
    if blur > 0.3:
        arr = cv2.GaussianBlur(arr, (0, 0), blur)
    if noise > 0:
        nprng = np.random.default_rng(rng.randrange(2**32))
        arr = arr + nprng.normal(0, noise, arr.shape)
        arr = np.clip(arr, 0, 255)
    return arr.astype(np.uint8)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default="data/synthetic")
    ap.add_argument("--writers", type=int, default=12)
    ap.add_argument("--per-writer", type=int, default=40)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--font", default=None, help="override font path")
    args = ap.parse_args()

    from prh.gen.glyph import DEFAULT_FONT_PATH

    font_path = args.font or str(DEFAULT_FONT_PATH)
    out = Path(args.out)
    (out / "images").mkdir(parents=True, exist_ok=True)
    rng = random.Random(args.seed)

    records = []
    for wid in range(args.writers):
        # one "hand" per writer: fixed style, small per-sample jitter
        base = {
            "font_px": rng.randint(34, 52),
            "slant": rng.uniform(-0.18, 0.18),
            "thickness": rng.randint(0, 3),
            "noise": rng.uniform(2, 14),
            "blur": rng.uniform(0.4, 1.8),
        }
        weight = rng.choice(["Light", "Regular", "Bold"])
        wfont = font_path.replace("Regular", weight)
        if not Path(wfont).exists():
            wfont = font_path
        for s in range(args.per_writer):
            text = rng.choice(WORDS)
            img = render_style_line(
                text,
                wfont,
                max(24, base["font_px"] + rng.randint(-3, 3)),
                base["slant"] + rng.uniform(-0.03, 0.03),
                base["thickness"],
                base["noise"] + rng.uniform(-1, 1),
                max(0.3, base["blur"] + rng.uniform(-0.2, 0.2)),
                rng,
            )
            name = f"w{wid:02d}-{s:04d}.png"
            import cv2

            cv2.imwrite(str(out / "images" / name), img)
            records.append(
                {"image": f"images/{name}", "text": text, "writer": f"w{wid:02d}"}
            )

    with open(out / "manifest.jsonl", "w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print(f"wrote {len(records)} lines for {args.writers} writers -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
