"""PDF -> page images via PyMuPDF."""

from __future__ import annotations

from pathlib import Path

import numpy as np


def pdf_page_images(pdf_path: str | Path, dpi: int = 200):
    """Yield (page_index, BGR uint8 array) for each page of a PDF."""
    import pymupdf  # lazy: heavy-ish import

    doc = pymupdf.open(str(pdf_path))
    try:
        zoom = dpi / 72.0
        matrix = pymupdf.Matrix(zoom, zoom)
        for page_index in range(len(doc)):
            pix = doc[page_index].get_pixmap(matrix=matrix, alpha=False)
            img = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, 3)
            # PyMuPDF returns RGB; convert to BGR (OpenCV convention)
            yield page_index, img[:, :, ::-1].copy()
    finally:
        doc.close()
