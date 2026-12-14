"""Dataset utilities for line-generation training.

Manifest (JSONL) records: {"image": <path>, "text": <str>, "writer": <id?>}
Images are loaded as ink=1.0 grayscale at line height 64; diffusion targets
are mapped to [-1, 1] (DDPM convention) while style/glyph stay in [0, 1].
"""

from __future__ import annotations

import json
import random
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .glyph import render_glyph_line


@dataclass
class LineItem:
    image: str
    text: str
    writer: str = ""


def load_manifest(path: str | Path) -> list[LineItem]:
    items = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            items.append(
                LineItem(
                    image=rec["image"],
                    text=rec["text"],
                    writer=str(rec.get("writer", "")),
                )
            )
    return items


def load_line_image(path: str | Path, height: int = 64, max_width: int = 1024) -> np.ndarray:
    """Grayscale crop -> float32 (H, W') ink=1.0, width multiple of 8."""
    import cv2

    img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(path)
    # dark ink on light paper -> ink = 1.0
    img = 255 - img
    scale = height / img.shape[0]
    new_w = max(8, int(round(img.shape[1] * scale)))
    new_w = min(new_w, max_width)
    new_w = int(np.ceil(new_w / 8.0) * 8)
    resized = cv2.resize(img, (new_w, height), interpolation=cv2.INTER_AREA)
    return resized.astype(np.float32) / 255.0


class LineDataset:
    """Torch-free dataset core; wrapped by TorchLineDataset in the train script.

    style_mode:
      * "self"    — style reference is the target line itself (debug only:
                    leaks content; not for real training).
      * "writer"  — style reference is another line by the same writer (best).
      * "occlude" — style reference is the target with a wide vertical band
                    zeroed out: carries stroke style but hides most content.
                    Fallback when writer ids are unavailable.
    """

    def __init__(
        self,
        items: list[LineItem],
        base_dir: str | Path = ".",
        height: int = 64,
        max_width: int = 1024,
        style_mode: str = "self",
        seed: int = 0,
    ) -> None:
        self.items = items
        self.base_dir = Path(base_dir)
        self.height = height
        self.max_width = max_width
        self.style_mode = style_mode
        self.rng = random.Random(seed)
        self.by_writer: dict[str, list[int]] = {}
        for i, it in enumerate(items):
            if it.writer:
                self.by_writer.setdefault(it.writer, []).append(i)

    def __len__(self) -> int:
        return len(self.items)

    def _style_index(self, index: int) -> int:
        if self.style_mode != "writer":
            return index
        writer = self.items[index].writer
        group = self.by_writer.get(writer, [])
        if len(group) < 2:
            return index
        choices = [i for i in group if i != index]
        return self.rng.choice(choices)

    def _occlude(self, arr: np.ndarray) -> np.ndarray:
        style = arr.copy()
        w = style.shape[1]
        band = max(8, int(w * self.rng.uniform(0.35, 0.65)))
        x0 = self.rng.randint(0, max(0, w - band))
        style[:, x0 : x0 + band] = 0.0
        return style

    def get(self, index: int) -> dict:
        item = self.items[index]
        target = load_line_image(self.base_dir / item.image, self.height, self.max_width)
        w = target.shape[1]
        glyph = render_glyph_line(item.text, height=self.height, width=w)
        s_idx = self._style_index(index)
        if self.style_mode == "occlude":
            style = self._occlude(target)
        elif s_idx == index:
            style = target
        else:
            style_item = self.items[s_idx]
            style = load_line_image(
                self.base_dir / style_item.image, self.height, self.max_width
            )
            # pad/crop style to target width for batching simplicity
            if style.shape[1] < w:
                pad = np.zeros((self.height, w - style.shape[1]), np.float32)
                style = np.concatenate([style, pad], axis=1)
            else:
                style = style[:, :w]
        return {
            "target_pm1": target * 2.0 - 1.0,
            "glyph01": glyph,
            "style01": style,
            "text": item.text,
        }


def collate_lines(batch: list[dict]) -> dict:
    """Pad variable-width samples to the max width in the batch (per key)."""
    import torch

    max_w = max(b["target_pm1"].shape[1] for b in batch)

    def pad(arr: np.ndarray) -> "torch.Tensor":
        h, w = arr.shape
        out = np.zeros((h, max_w), np.float32)
        out[:, :w] = arr
        return torch.tensor(out)[None, :, :]  # (1, H, W)

    return {
        "target": torch.stack([pad(b["target_pm1"]) for b in batch]),
        "glyph": torch.stack([pad(b["glyph01"]) for b in batch]),
        "style": torch.stack([pad(b["style01"]) for b in batch]),
        "texts": [b["text"] for b in batch],
    }
