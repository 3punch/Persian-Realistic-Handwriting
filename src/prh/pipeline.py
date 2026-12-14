"""End-to-end Phase-0 pipeline: PDF pages -> cleaned images -> text-line crops.

Output layout (under `out_dir/<document-stem>/`):

    page-001.png                 cleaned full page (deskewed, rules removed)
    debug/page-001-boxes.png     page with detected line boxes (red)
    lines/page-001-line-001.png  individual line crops
    manifest.jsonl               one record per line
    meta.json                    per-page info (skew, size, #lines)
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import cv2

from .io_pdf import pdf_page_images
from .lines import find_text_lines, overlay_boxes
from .preprocess import clean_page, rotate_bound


@dataclass
class LineRecord:
    doc: str
    page: int
    line: int
    bbox: tuple[int, int, int, int]
    image: str
    width: int
    height: int


def process_pdf(
    pdf_path: str | Path,
    out_dir: str | Path,
    dpi: int = 200,
    write_debug: bool = True,
) -> dict:
    """Process one PDF; returns a summary dict; writes files under out_dir."""
    pdf_path = Path(pdf_path)
    doc_dir = Path(out_dir) / pdf_path.stem
    lines_dir = doc_dir / "lines"
    debug_dir = doc_dir / "debug"
    # wipe previous outputs of this document (stale crops must not linger)
    if doc_dir.exists():
        import shutil

        shutil.rmtree(doc_dir)
    lines_dir.mkdir(parents=True, exist_ok=True)
    if write_debug:
        debug_dir.mkdir(parents=True, exist_ok=True)

    records: list[LineRecord] = []
    pages_meta: list[dict] = []

    for page_index, page_bgr in pdf_page_images(pdf_path, dpi=dpi):
        gray, ink, skew = clean_page(page_bgr)
        boxes = find_text_lines(ink)

        page_name = f"page-{page_index + 1:03d}"
        # canonical cleaned page: white background, dark ink
        clean_page_img = 255 - ink
        cv2.imwrite(str(doc_dir / f"{page_name}.png"), clean_page_img)

        if write_debug:
            page_bgr_rot = rotate_bound(page_bgr, skew, border_value=255)
            debug = overlay_boxes(page_bgr_rot, boxes)
            cv2.imwrite(str(debug_dir / f"{page_name}-boxes.png"), debug)

        for line_i, box in enumerate(boxes, start=1):
            crop = box.crop(clean_page_img)  # ink dark on light
            crop_name = f"{page_name}-line-{line_i:03d}.png"
            cv2.imwrite(str(lines_dir / crop_name), crop)
            records.append(
                LineRecord(
                    doc=pdf_path.stem,
                    page=page_index + 1,
                    line=line_i,
                    bbox=box.as_tuple(),
                    image=f"lines/{crop_name}",
                    width=crop.shape[1],
                    height=crop.shape[0],
                )
            )

        pages_meta.append(
            {
                "page": page_index + 1,
                "skew_deg": round(skew, 3),
                "width": int(gray.shape[1]),
                "height": int(gray.shape[0]),
                "n_lines": len(boxes),
            }
        )

    with open(doc_dir / "manifest.jsonl", "w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(asdict(rec), ensure_ascii=False) + "\n")
    meta = {"document": pdf_path.name, "dpi": dpi, "pages": pages_meta, "n_lines": len(records)}
    with open(doc_dir / "meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    return meta


def process_dir(
    raw_dir: str | Path,
    out_dir: str | Path,
    dpi: int = 200,
    write_debug: bool = True,
) -> list[dict]:
    """Process every PDF in raw_dir."""
    raw_dir, out_dir = Path(raw_dir), Path(out_dir)
    pdfs = sorted(raw_dir.glob("*.pdf"))
    if not pdfs:
        raise FileNotFoundError(f"no PDF files in {raw_dir}")
    return [process_pdf(p, out_dir, dpi=dpi, write_debug=write_debug) for p in pdfs]
