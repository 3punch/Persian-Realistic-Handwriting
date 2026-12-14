"""Compose generated line images into an RTL handwritten page."""

from __future__ import annotations

import numpy as np


def assemble_page(
    lines: list[np.ndarray],
    width: int = 2480,   # A4 @ 300dpi
    height: int = 3508,
    margin: int = 160,
    line_gap: int = 40,
    right_align: bool = True,
    baseline_jitter: int = 0,
    seed: int = 0,
) -> np.ndarray:
    """Paste grayscale line images (dark ink on white) into a white page.

    `lines` are in reading order (first item = top line). With right_align
    (Persian RTL), each line is placed against the right margin. A small
    baseline jitter (px) makes the page look less mechanical.
    """
    page = np.full((height, width), 255, np.uint8)
    rng = np.random.default_rng(seed)
    if width - 2 * margin <= 0 or height - 2 * margin <= 0:
        raise ValueError(f"margin {margin} too large for page {width}x{height}")
    y = margin
    for line in lines:
        if line.ndim == 3:
            line = line[:, :, 0]
        h, w = line.shape
        if w > width - 2 * margin:
            scale = (width - 2 * margin) / w
            import cv2

            line = cv2.resize(
                line, (max(1, int(w * scale)), max(1, int(h * scale)))
            )
            h, w = line.shape
        if y + h > height - margin:
            break
        dy = int(rng.integers(-baseline_jitter, baseline_jitter + 1)) if baseline_jitter else 0
        x = width - margin - w if right_align else margin
        yy = max(0, y + dy)
        region = page[yy : yy + h, x : x + w]
        # dark ink wins over white background
        np.minimum(region, line, out=region)
        y += h + line_gap
    return page
