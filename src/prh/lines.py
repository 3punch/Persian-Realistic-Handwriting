"""Text-line segmentation via horizontal projection profiles."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass(frozen=True)
class LineBox:
    x0: int
    y0: int
    x1: int
    y1: int

    @property
    def width(self) -> int:
        return self.x1 - self.x0

    @property
    def height(self) -> int:
        return self.y1 - self.y0

    def crop(self, image: np.ndarray) -> np.ndarray:
        return image[self.y0 : self.y1, self.x0 : self.x1]

    def as_tuple(self) -> tuple[int, int, int, int]:
        return (self.x0, self.y0, self.x1, self.y1)


def _try_split(
    profile: np.ndarray,
    y0: int,
    y1: int,
    valley_frac: float,
    plateau: int = 3,
    central: float = 0.25,
) -> tuple[int, int] | None:
    """Find one strong valley in the central zone of [y0, y1).

    A valley is a run of >= `plateau` consecutive rows below
    valley_frac * (band peak); the deepest such run wins. Restricting to the
    central zone prevents splitting off dot/descender plateaus at the edges.
    Returns the split point or None.
    """
    seg = profile[y0:y1]
    n = len(seg)
    if n < 8:
        return None
    peak = float(seg.max())
    if peak <= 0:
        return None
    thr = max(2.0, valley_frac * peak)
    lo, hi = int(central * n), int((1 - central) * n)

    best_center, best_val = None, float("inf")
    i = lo
    while i < hi:
        if seg[i] < thr:
            j = i
            while j < hi and seg[j] < thr:
                j += 1
            if j - i >= plateau:
                center = (i + j) // 2
                mean_val = float(seg[i:j].mean())
                if mean_val < best_val:
                    best_center, best_val = center, mean_val
            i = j
        else:
            i += 1
    return (y0 + best_center) if best_center is not None else None


def find_text_lines(
    ink_binary: np.ndarray,
    min_height: int = 12,
    min_ink: int = 40,
    gap_merge: int = 6,
    pad: int = 6,
    active_fraction: float = 0.015,
    valley_frac: float = 0.2,
    tall_factor: float = 1.7,
    max_split_rounds: int = 6,
) -> list[LineBox]:
    """Detect text line bands in an ink=255 binary page image.

    Parameters
    ----------
    min_height, min_ink:
        bands smaller than this are discarded as noise.
    gap_merge:
        runs of inactive rows separated by <= gap_merge px are merged
        (splits within a handwritten line: disconnected words, dots).
    pad:
        padding added around the tight bounding box of each line.
    active_fraction:
        a row is "active" when its ink count exceeds
        active_fraction * (max row ink), floor 2 px.
    valley_frac:
        a band much taller than typical lines (tall_factor x the 25th
        percentile of band heights) is split at profile valleys below
        valley_frac x (band peak) — separates merged text lines without
        shredding single lines.
    """
    if ink_binary.ndim != 2:
        raise ValueError("expected a 2-D binary image")
    h, w = ink_binary.shape
    profile = (ink_binary > 0).sum(axis=1).astype(np.float64)
    if profile.max() == 0:
        return []

    # light smoothing
    kernel = np.ones(5) / 5
    smooth = np.convolve(profile, kernel, mode="same")

    thr = max(2.0, active_fraction * smooth.max())
    active = smooth > thr

    # find runs of active rows
    runs: list[tuple[int, int]] = []
    start = None
    for y, is_active in enumerate(active):
        if is_active and start is None:
            start = y
        elif not is_active and start is not None:
            runs.append((start, y))
            start = None
    if start is not None:
        runs.append((start, h))

    if not runs:
        return []

    # merge runs separated by small gaps
    merged: list[tuple[int, int]] = [runs[0]]
    for y0, y1 in runs[1:]:
        prev_y0, prev_y1 = merged[-1]
        if y0 - prev_y1 <= gap_merge:
            merged[-1] = (prev_y0, y1)
        else:
            merged.append((y0, y1))

    # --- split over-tall bands (merged text lines) at strong valleys -----
    bands = merged
    for _ in range(max_split_rounds):
        if not bands:
            break
        heights = sorted(y1 - y0 for y0, y1 in bands)
        ref_h = heights[len(heights) // 2]  # median band height
        changed = False
        new_bands: list[tuple[int, int]] = []
        for y0, y1 in bands:
            h_band = y1 - y0
            if (
                h_band >= 2 * min_height
                and h_band > tall_factor * max(ref_h, min_height)
            ):
                split_at = _try_split(profile, y0, y1, valley_frac)
                if split_at is not None and min_height <= split_at - y0 <= (y1 - y0) - min_height:
                    new_bands.append((y0, split_at))
                    new_bands.append((split_at, y1))
                    changed = True
                    continue
            new_bands.append((y0, y1))
        bands = new_bands
        if not changed:
            break

    boxes: list[LineBox] = []
    for y0, y1 in bands:
        if y1 - y0 < min_height:
            continue
        band = ink_binary[y0:y1, :]
        ink_count = int((band > 0).sum())
        if ink_count < min_ink:
            continue
        # tight horizontal bounds from the column profile of this band
        cols = (band > 0).sum(axis=0)
        nz = np.nonzero(cols)[0]
        if nz.size == 0:
            continue
        x0 = max(0, int(nz[0]) - pad)
        x1 = min(w, int(nz[-1]) + 1 + pad)
        y0p = max(0, y0 - pad // 2)
        y1p = min(h, y1 + pad // 2)
        boxes.append(LineBox(x0, y0p, x1, y1p))

    boxes.sort(key=lambda b: b.y0)
    return boxes


def overlay_boxes(image: np.ndarray, boxes: list[LineBox], color=(0, 0, 255)) -> np.ndarray:
    """Debug visualization: draw line boxes on a copy of the page."""
    vis = image.copy()
    if vis.ndim == 2:
        vis = cv2.cvtColor(vis, cv2.COLOR_GRAY2BGR)
    for box in boxes:
        cv2.rectangle(vis, (box.x0, box.y0), (box.x1, box.y1), color, 2)
    return vis
