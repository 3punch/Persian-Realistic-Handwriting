#!/usr/bin/env python
r"""Prepare the Khayyam Persian handwriting dataset for generator training.

Khayyam (Harvard Dataverse, doi:10.7910/DVN/WYRTKS, CC BY-NC-SA 4.0):
~48k word images (850 classes), 3.2k sentences (line-level!), 1.5k numbers,
6k digits, 67k letter forms, ~500 arithmetic signs — 400 writers, 300 dpi.

The zip is password-protected (ask the authors). Its exact folder naming is
only known after extraction, so run `--inspect` FIRST and adapt:

    python scripts/prepare_khayyam.py --root /path/to/extracted --inspect

Then build manifests:

    python scripts/prepare_khayyam.py --root /path/to/extracted \
        --out data/khayyam --kinds words,sentences,numbers \
        [--labels-map labels.csv] [--writer-regex 'form(\d+)'] \
        [--split-by class] [--val-frac 0.05]

labels-map CSV (optional): `folder,text` — maps a class directory name (or a
relative directory path) to its Persian text when folder names are indices.

Output: manifest.jsonl / manifest.val.jsonl with records
    {"image": <absolute path>, "text": <str>, "writer": <str>, "kind": <str>}
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from prh.persian import normalize

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}

KIND_KEYWORDS = {
    "words": ("word", "کلمه"),
    "sentences": ("sentence", "جمله", "text"),
    "numbers": ("number", "اعداد", "عدد"),
    "digits": ("digit", "رقم"),
    "letters": ("letter", "حرف"),
    "signs": ("sign", "علامت", "symbol"),
}

# Khayyam paper Table 3: letter index -> Persian letter
LETTER_BY_INDEX = list("آابپتثجچحخدذرزژسشصضطظعغفقکگلمنوهیئ")


def detect_kind(rel_parts: tuple[str, ...]) -> str | None:
    for part in rel_parts:
        low = part.lower()
        for kind, keys in KIND_KEYWORDS.items():
            if any(k in low for k in keys):
                return kind
    return None


def iter_class_dirs(root: Path):
    """Yield (class_dir, kind, [image files]) for every directory holding images."""
    for path in sorted(root.rglob("*")):
        if not path.is_dir():
            continue
        images = sorted(
            p for p in path.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS
        )
        if images:
            rel = path.relative_to(root)
            yield path, detect_kind(rel.parts), images


def inspect(root: Path) -> None:
    print(f"root: {root}")
    tree: dict[str, list] = defaultdict(list)
    totals = Counter()
    for class_dir, kind, images in iter_class_dirs(root):
        rel = class_dir.relative_to(root)
        key = str(rel.parent) if str(rel.parent) != "." else "(root)"
        tree[key].append((rel.name, len(images), images[0].name))
        totals[kind or "unknown"] += len(images)
    for key in sorted(tree)[:40]:
        entries = tree[key]
        print(f"\n[{key}]  ({len(entries)} image dirs)")
        for name, n, sample_name in entries[:6]:
            print(f"    {name}/  -> {n} images  (e.g. {sample_name})")
        if len(entries) > 6:
            print(f"    ... +{len(entries) - 6} more dirs")
    print("\nimage totals by kind:", dict(totals))
    print(f"total dirs with images: {sum(len(v) for v in tree.values())}")


def load_labels_map(path: str | None) -> dict[str, str]:
    if not path:
        return {}
    out = {}
    with open(path, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            out[row["folder"].strip()] = normalize(row["text"])
    return out


def resolve_label(
    class_dir: Path,
    root: Path,
    kind: str | None,
    labels_map: dict[str, str],
) -> str | None:
    rel = class_dir.relative_to(root)
    name = class_dir.name
    # 1. explicit map (by relpath or folder name)
    if str(rel) in labels_map:
        return labels_map[str(rel)]
    if name in labels_map:
        return labels_map[name]
    # 2. folder name is Persian text
    if re.search(r"[\u0600-\u06FF]", name):
        return normalize(name)
    # 3. letters by numeric index
    if kind == "letters" and name.isdigit():
        idx = int(name) - 1
        if 0 <= idx < len(LETTER_BY_INDEX):
            return LETTER_BY_INDEX[idx]
    return None


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", required=True, help="extracted Khayyam directory")
    ap.add_argument("--inspect", action="store_true")
    ap.add_argument("--out", default="data/khayyam")
    ap.add_argument("--kinds", default="words,sentences,numbers,signs",
                    help="comma list from words,sentences,numbers,digits,letters,signs")
    ap.add_argument("--labels-map", default=None, help="CSV: folder,text")
    ap.add_argument("--writer-regex", default=None,
                    help="regex with one capture group extracting writer id from the path")
    ap.add_argument("--split-by", choices=["sample", "class"], default="sample")
    ap.add_argument("--val-frac", type=float, default=0.05)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    root = Path(args.root).expanduser().resolve()
    if not root.is_dir():
        print(f"not a directory: {root}", file=sys.stderr)
        return 1
    if args.inspect:
        inspect(root)
        return 0

    wanted = {k.strip() for k in args.kinds.split(",") if k.strip()}
    labels_map = load_labels_map(args.labels_map)
    writer_re = re.compile(args.writer_regex) if args.writer_regex else None

    records, unlabeled = [], 0
    for class_dir, kind, images in iter_class_dirs(root):
        if kind not in wanted:
            continue
        text = resolve_label(class_dir, root, kind, labels_map)
        if not text:
            unlabeled += len(images)
            continue
        for img in images:
            writer = ""
            if writer_re:
                m = writer_re.search(str(img.relative_to(root)))
                writer = m.group(1) if m else ""
            records.append(
                {"image": str(img), "text": text, "writer": writer, "kind": kind}
            )

    if not records:
        print(
            "no labeled records! run --inspect; if folder names are indices, "
            "provide --labels-map CSV (folder,text).",
            file=sys.stderr,
        )
        if unlabeled:
            print(f"({unlabeled} images were skipped as unlabeled)", file=sys.stderr)
        return 2

    rng = random.Random(args.seed)
    if args.split_by == "class":
        classes = sorted({r["text"] for r in records})
        rng.shuffle(classes)
        n_val = max(1, int(len(classes) * args.val_frac))
        val_classes = set(classes[:n_val])
        val = [r for r in records if r["text"] in val_classes]
        train = [r for r in records if r["text"] not in val_classes]
    else:
        rng.shuffle(records)
        n_val = max(1, int(len(records) * args.val_frac))
        val, train = records[:n_val], records[n_val:]

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for name, recs in (("manifest.jsonl", train), ("manifest.val.jsonl", val)):
        with open(out / name, "w", encoding="utf-8") as f:
            for r in recs:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

    kinds = Counter(r["kind"] for r in records)
    summary = {
        "root": str(root),
        "n_train": len(train),
        "n_val": len(val),
        "n_unlabeled_skipped": unlabeled,
        "kinds": dict(kinds),
        "n_classes": len({r["text"] for r in records}),
        "n_writers": len({r["writer"] for r in records if r["writer"]}),
    }
    (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2))
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"\nmanifests -> {out}/manifest.jsonl, {out}/manifest.val.jsonl")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
