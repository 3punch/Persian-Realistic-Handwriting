import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

SCRIPT = Path(__file__).resolve().parent.parent / "scripts" / "prepare_khayyam.py"


def _make_fake_khayyam(root: Path) -> None:
    import cv2

    def img(p: Path):
        p.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(p), np.full((30, 80), 200, np.uint8))

    # words: Persian folder names = labels
    for i in range(3):
        img(root / "words" / "کتاب" / f"s{i}.png")
    for i in range(2):
        img(root / "words" / "مدرسه" / f"s{i}.png")
    img(root / "sentences" / "این یک آزمون است" / "s0.png")
    # letters: numeric index dirs (1 = آ)
    img(root / "letters" / "1" / "s0.png")
    # words with numeric dirs + writer-encoded filenames
    for i in range(2):
        img(root / "numbers" / "001" / f"form7_s{i}.png")
    (root / "labels.csv").write_text("folder,text\n001,۱۲۳\n", encoding="utf-8")


def _run(args, cwd):
    return subprocess.run(
        [sys.executable, str(SCRIPT), *args],
        capture_output=True, text=True, cwd=cwd,
    )


def test_inspect_runs(tmp_path):
    _make_fake_khayyam(tmp_path / "kh")
    r = _run(["--root", str(tmp_path / "kh"), "--inspect"], cwd=tmp_path)
    assert r.returncode == 0
    assert "words" in r.stdout
    assert "image totals by kind" in r.stdout


def test_build_with_persian_folder_labels(tmp_path):
    _make_fake_khayyam(tmp_path / "kh")
    r = _run(
        ["--root", str(tmp_path / "kh"), "--out", str(tmp_path / "out"),
         "--kinds", "words,sentences", "--val-frac", "0.2"],
        cwd=tmp_path,
    )
    assert r.returncode == 0, r.stderr
    train = [json.loads(x) for x in (tmp_path / "out" / "manifest.jsonl").read_text(encoding="utf-8").splitlines()]
    val = [json.loads(x) for x in (tmp_path / "out" / "manifest.val.jsonl").read_text(encoding="utf-8").splitlines()]
    assert len(train) + len(val) == 6  # 3+2 words + 1 sentence
    texts = {r["text"] for r in train + val}
    assert "کتاب" in texts and "مدرسه" in texts


def test_labels_map_for_numeric_dirs(tmp_path):
    _make_fake_khayyam(tmp_path / "kh")
    r = _run(
        ["--root", str(tmp_path / "kh"), "--out", str(tmp_path / "out"),
         "--kinds", "numbers", "--labels-map", str(tmp_path / "kh" / "labels.csv"),
         "--writer-regex", r"form(\d+)", "--val-frac", "0.01"],
        cwd=tmp_path,
    )
    assert r.returncode == 0, r.stderr
    recs = [json.loads(x) for x in (tmp_path / "out" / "manifest.jsonl").read_text(encoding="utf-8").splitlines()]
    recs += [json.loads(x) for x in (tmp_path / "out" / "manifest.val.jsonl").read_text(encoding="utf-8").splitlines()]
    assert len(recs) == 2
    assert all(r["text"] == "۱۲۳" for r in recs)  # normalized digits
    assert all(r["writer"] == "7" for r in recs)


def test_letters_by_index(tmp_path):
    _make_fake_khayyam(tmp_path / "kh")
    r = _run(
        ["--root", str(tmp_path / "kh"), "--out", str(tmp_path / "out"),
         "--kinds", "letters", "--val-frac", "0.01"],
        cwd=tmp_path,
    )
    assert r.returncode == 0, r.stderr
    recs = [json.loads(x) for x in (tmp_path / "out" / "manifest.jsonl").read_text(encoding="utf-8").splitlines()]
    recs += [json.loads(x) for x in (tmp_path / "out" / "manifest.val.jsonl").read_text(encoding="utf-8").splitlines()]
    assert recs[0]["text"] == "آ"


def test_unlabeled_gives_helpful_error(tmp_path):
    _make_fake_khayyam(tmp_path / "kh")
    r = _run(
        ["--root", str(tmp_path / "kh"), "--out", str(tmp_path / "out"),
         "--kinds", "numbers"],  # numeric dir without labels-map
        cwd=tmp_path,
    )
    assert r.returncode == 2
    assert "--inspect" in r.stderr
