"""Command line interface: `prh <command>` or `python -m prh.cli <command>`."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def _cmd_preprocess(args: argparse.Namespace) -> int:
    from .pipeline import process_dir

    summaries = process_dir(
        args.raw, args.out, dpi=args.dpi, write_debug=not args.no_debug
    )
    total_lines = sum(s["n_lines"] for s in summaries)
    print(f"processed {len(summaries)} document(s), {total_lines} line(s) -> {args.out}")
    for s in summaries:
        print(f"  {s['document']}: {s['n_lines']} lines across {len(s['pages'])} page(s)")
    return 0


def _cmd_ocr(args: argparse.Namespace) -> int:
    import cv2

    from .ocr import load_recognizer

    doc_dir = Path(args.processed) / args.doc
    manifest = doc_dir / "manifest.jsonl"
    if not manifest.exists():
        print(f"manifest not found: {manifest} (run `prh preprocess` first)", file=sys.stderr)
        return 1

    recognizer = load_recognizer(args.model, device=args.device)
    records = [json.loads(line) for line in manifest.read_text(encoding="utf-8").splitlines()]
    if args.max_lines:
        records = records[: args.max_lines]

    out_path = doc_dir / "ocr.jsonl"
    with open(out_path, "w", encoding="utf-8") as f:
        for rec in records:
            image = cv2.imread(str(doc_dir / rec["image"]), cv2.IMREAD_GRAYSCALE)
            text = recognizer.recognize(image)
            rec["ocr_text"] = text
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            print(f"[p{rec['page']} l{rec['line']:03d}] {text}")
    print(f"\n{len(records)} line(s) recognized -> {out_path}")
    return 0


def _cmd_score(args: argparse.Namespace) -> int:
    from .metrics import char_error_rate, word_error_rate

    ref = Path(args.ref).read_text(encoding="utf-8")
    pred = Path(args.pred).read_text(encoding="utf-8")
    cer = char_error_rate(pred, ref)
    wer = word_error_rate(pred, ref)
    print(f"CER: {cer:.4f}")
    print(f"WER: {wer:.4f}")
    return 0


def _cmd_assemble(args: argparse.Namespace) -> int:
    import cv2

    from .layout import assemble_page

    paths: list[Path] = []
    if args.manifest:
        records = [
            json.loads(line)
            for line in Path(args.manifest).read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        root = Path(args.manifest).parent
        paths = [root / r["image"] for r in records]
    else:
        paths = [Path(p) for p in args.images]
    if not paths:
        print("no line images given", file=sys.stderr)
        return 1

    lines = []
    for p in paths:
        img = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
        if img is None:
            print(f"cannot read {p}", file=sys.stderr)
            return 1
        lines.append(img)

    page = assemble_page(
        lines,
        width=args.width,
        height=args.height,
        margin=args.margin,
        line_gap=args.line_gap,
        right_align=not args.left_align,
        baseline_jitter=args.jitter,
        seed=args.seed,
    )
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(out), page):
        print(f"failed to write {out}", file=sys.stderr)
        return 1
    print(f"{len(lines)} line(s) -> {out} ({page.shape[1]}x{page.shape[0]})")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="prh", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("preprocess", help="PDF samples -> cleaned pages + line crops")
    p.add_argument("--raw", default="data/raw", help="directory with input PDFs")
    p.add_argument("--out", default="data/processed", help="output directory")
    p.add_argument("--dpi", type=int, default=200)
    p.add_argument("--no-debug", action="store_true", help="skip debug box overlays")
    p.set_defaults(func=_cmd_preprocess)

    o = sub.add_parser("ocr", help="recognize line crops with a local TrOCR model")
    o.add_argument("--processed", default="data/processed")
    o.add_argument("--doc", required=True, help="document stem, e.g. sample-riazi")
    o.add_argument("--model", default="model_zoo/trocr-fa", help="local model directory")
    o.add_argument("--device", default=None, help="cpu / cuda (default: auto)")
    o.add_argument("--max-lines", type=int, default=None)
    o.set_defaults(func=_cmd_ocr)

    s = sub.add_parser("score", help="CER/WER between two text files")
    s.add_argument("--ref", required=True)
    s.add_argument("--pred", required=True)
    s.set_defaults(func=_cmd_score)

    a = sub.add_parser("assemble", help="compose line images into an RTL page")
    a.add_argument("--images", nargs="*", default=[], help="line images in reading order")
    a.add_argument("--manifest", help="manifest.jsonl alternative (uses its image fields)")
    a.add_argument("--out", required=True, help="output page PNG")
    a.add_argument("--width", type=int, default=2480)
    a.add_argument("--height", type=int, default=3508)
    a.add_argument("--margin", type=int, default=160)
    a.add_argument("--line-gap", type=int, default=40)
    a.add_argument("--left-align", action="store_true", help="LTR alignment")
    a.add_argument("--jitter", type=int, default=0, help="baseline jitter px")
    a.add_argument("--seed", type=int, default=0)
    a.set_defaults(func=_cmd_assemble)

    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
