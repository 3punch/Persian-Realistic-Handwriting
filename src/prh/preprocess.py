"""Page image preprocessing: binarization, skew correction, rule removal.

Conventions: images are BGR `numpy.uint8` arrays (OpenCV convention).
Binarized images use **ink = 255 (white), background = 0 (black)** which is
convenient for morphological rule removal and projection profiles.
"""

from __future__ import annotations

import cv2
import numpy as np


def to_gray(image: np.ndarray) -> np.ndarray:
    if image.ndim == 2:
        return image
    return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)


def binarize_ink(gray: np.ndarray) -> np.ndarray:
    """Otsu binarization returning ink=255 / background=0."""
    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    return binary


def remove_border_artifacts(
    ink_binary: np.ndarray,
    lr_ring: float = 0.08,
    tb_ring: float = 0.04,
) -> np.ndarray:
    """Remove scanner artifacts living in the page border rings.

    Targets spiral-binding blobs (side margins), scanner watermarks
    (bottom), and other edge junk: any connected component whose
    **centroid** falls inside a border ring is dropped. Content strokes
    crossing a ring are kept (their centroid is inside the content area).
    """
    h, w = ink_binary.shape
    num, labels, stats, centroids = cv2.connectedComponentsWithStats(
        ink_binary, connectivity=8
    )
    out = np.zeros_like(ink_binary)
    for i in range(1, num):
        cx, cy = centroids[i]
        if cx < lr_ring * w or cx > (1 - lr_ring) * w:
            continue
        if cy < tb_ring * h or cy > (1 - tb_ring) * h:
            continue
        out[labels == i] = 255
    return out


def remove_rules(
    binary: np.ndarray,
    min_width_frac: float = 0.12,
    max_thickness: int = 6,
    vertical_height_frac: float = 0.25,
) -> np.ndarray:
    """Remove ruled/paper lines (exam paper, boxes) — including broken fragments.

    A connected component is a rule when it is **thin** (<= max_thickness px
    in its minor dimension) and **long**: width >= min_width_frac * page width
    (horizontal rules) or height >= vertical_height_frac * page height
    (vertical rules). Component geometry catches broken/fragmented rules that
    straight-run morphology would miss, while wavy hand-drawn strokes (tall
    bboxes) and text strokes (thick components) are preserved.
    """
    h, w = binary.shape
    num, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    rules = np.zeros_like(binary)
    for i in range(1, num):
        _, _, cw, ch, _ = stats[i]
        horizontal = ch <= max_thickness and cw >= min_width_frac * w
        vertical = cw <= max_thickness and ch >= vertical_height_frac * h
        if horizontal or vertical:
            rules[labels == i] = 255
    # dilate rules slightly so residual anti-aliased edges are covered
    rules = cv2.dilate(rules, np.ones((3, 3), np.uint8), iterations=1)
    return cv2.bitwise_and(binary, cv2.bitwise_not(rules))


def remove_noise(binary: np.ndarray, min_area: int = 12) -> np.ndarray:
    """Drop small connected components (speckle noise)."""
    num, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    out = np.zeros_like(binary)
    for i in range(1, num):
        if stats[i, cv2.CC_STAT_AREA] >= min_area:
            out[labels == i] = 255
    return out


def estimate_skew(binary: np.ndarray, max_angle: float = 15.0) -> float:
    """Estimate page skew in degrees (positive = counter-clockwise).

    Uses the median angle of near-horizontal Hough lines. Returns 0.0 when
    there is not enough evidence.
    """
    h, w = binary.shape
    edges = cv2.Canny(binary, 50, 150)
    lines = cv2.HoughLinesP(
        edges,
        rho=1,
        theta=np.pi / 180,
        threshold=100,
        minLineLength=max(50, w // 4),
        maxLineGap=25,
    )
    if lines is None:
        return 0.0
    angles = []
    for x1, y1, x2, y2 in lines.reshape(-1, 4):
        dx, dy = int(x2) - int(x1), int(y2) - int(y1)
        if dx == 0:
            continue
        angle = np.degrees(np.arctan2(dy, dx))
        if abs(angle) <= max_angle:
            angles.append(angle)
    if not angles:
        return 0.0
    skew = float(np.median(angles))
    return float(np.clip(-skew, -max_angle, max_angle))


def rotate_bound(image: np.ndarray, angle: float, border_value: int = 255) -> np.ndarray:
    """Rotate around center without clipping; pad with `border_value`."""
    if abs(angle) < 0.05:
        return image
    h, w = image.shape[:2]
    center = (w / 2, h / 2)
    matrix = cv2.getRotationMatrix2D(center, angle, 1.0)
    cos, sin = abs(matrix[0, 0]), abs(matrix[0, 1])
    new_w = int(h * sin + w * cos)
    new_h = int(h * cos + w * sin)
    matrix[0, 2] += (new_w / 2) - center[0]
    matrix[1, 2] += (new_h / 2) - center[1]
    return cv2.warpAffine(
        image,
        matrix,
        (new_w, new_h),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=border_value,
    )


def clean_page(image_bgr: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    """Full cleaning pipeline.

    Returns
    -------
    gray_deskewed:
        grayscale page after skew correction (white background, dark ink)
    ink_binary:
        ink=255 binary after rule and noise removal (same geometry)
    skew:
        the skew angle (deg) that was applied
    """
    gray = to_gray(image_bgr)
    binary = binarize_ink(gray)
    skew = estimate_skew(binary)
    gray = rotate_bound(gray, skew, border_value=255)
    binary = binarize_ink(gray)
    binary = remove_border_artifacts(binary)
    binary = remove_rules(binary)
    binary = remove_noise(binary)
    return gray, binary, skew
