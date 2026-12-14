import json

import numpy as np
import pytest

pytest.importorskip("torch")

from prh.gen.data import LineDataset, collate_lines, load_manifest, load_line_image


@pytest.fixture()
def tiny_manifest(tmp_path):
    import cv2

    img_dir = tmp_path / "images"
    img_dir.mkdir()
    recs = []
    for i in range(4):
        w = 70 + 20 * i
        img = np.full((40, w), 255, np.uint8)
        img[10:30, 10 : w - 10] = 40  # dark "text"
        cv2.imwrite(str(img_dir / f"l{i}.png"), img)
        recs.append({"image": f"images/l{i}.png", "text": "سلام", "writer": f"w{i % 2}"})
    manifest = tmp_path / "manifest.jsonl"
    manifest.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in recs), encoding="utf-8"
    )
    return manifest


def test_load_manifest(tiny_manifest):
    items = load_manifest(tiny_manifest)
    assert len(items) == 4
    assert items[0].writer == "w0"


def test_dataset_get_shapes(tiny_manifest):
    items = load_manifest(tiny_manifest)
    base = tiny_manifest.parent
    for it in items:
        it.image = str(base / it.image)
    ds = LineDataset(items, base_dir=".", style_mode="writer")
    s = ds.get(0)
    assert s["target_pm1"].shape[0] == 64
    assert s["target_pm1"].shape[1] % 8 == 0
    assert s["glyph01"].shape == s["target_pm1"].shape
    assert s["style01"].shape == s["target_pm1"].shape
    assert -1.0 <= s["target_pm1"].min() and s["target_pm1"].max() <= 1.0


def test_collate_pads_to_max(tiny_manifest):
    items = load_manifest(tiny_manifest)
    base = tiny_manifest.parent
    for it in items:
        it.image = str(base / it.image)
    ds = LineDataset(items, base_dir=".", style_mode="self")
    batch = collate_lines([ds.get(0), ds.get(2)])
    max_w = max(ds.get(0)["target_pm1"].shape[1], ds.get(2)["target_pm1"].shape[1])
    assert batch["target"].shape == (2, 1, 64, max_w)
    assert batch["glyph"].shape == (2, 1, 64, max_w)
    assert batch["style"].shape == (2, 1, 64, max_w)
