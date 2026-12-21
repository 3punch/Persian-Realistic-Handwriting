# Local-Agent Execution Plan — Persian Realistic Handwriting

> **TL;DR (فارسی):** همه‌ی کارهایی که به سیستم شما وابسته نبود انجام شده
> (موتور تولید، pipeline آماده‌سازی Khayyam، حلقه‌ی بازخورد OCR، صفحه‌آرایی،
> برچسب‌های دست‌خط شما، مستندات). آنچه می‌ماند به‌ترتیب زیر است: گرفتن
> پسورد و دانلود دیتاست Khayyam، آموزش روی RTX 4060، وزن‌های TrOCR، و
> سپس personalization روی دست‌خط شما. هر مرحله دستورهای آماده‌ی اجرا دارد.

This checklist is written for an agent running on the user's local machine
(RTX 4060, 8 GB VRAM). Execute top to bottom; each step has an acceptance
criterion. Do not build fonts — the pipeline is OCR + AI generation only.
Printed Vazirmatn is a *shaping skeleton* for glyph conditioning, never the
output style.

## 0. What is already done (do not redo)

| Deliverable | Where |
|---|---|
| Dataset prep (deskew, page segmentation, line crops, manifests) | `src/prh/{preprocess,lines,io_pdf,pipeline}.py`, `prh preprocess` |
| Khayyam adapter (inspect → label map → train/val manifests) | `scripts/prepare_khayyam.py` (5 tests) |
| Generator engine (style encoder + conditional diffusion + glyph condition) | `src/prh/gen/`, `scripts/{train_generator,generate_line,make_synthetic_lines}.py` |
| Training loop: `--amp`, `--resume`, `--val-manifest`, `--style-mode writer\|occlude` | `scripts/train_generator.py` |
| OCR feedback loop (best-of-N by CER) | `src/prh/feedback.py`, `scripts/rank_candidates.py` |
| RTL page assembly | `src/prh/layout.py`, `prh assemble` |
| User's handwriting labels (7 confident + 4 review) | `labels/user-handwriting{,-review}.jsonl` |
| Persian runbook incl. Khayyam password email draft | `docs/khayyam-guide.md` |
| Research survey + roadmap | `docs/research-fa.md` |
| Tests | `tests/` — 47 collected; 44 pass and 3 PyTorch-dependent tests skip without the `[gen]` extra |
| Smoke checkpoint (synthetic, 800 steps) | `model_zoo/generator-smoke/ckpt.pt` |

## 1. Khayyam dataset (network + author's password)

1. **Email the author** using the ready draft in `docs/khayyam-guide.md`
   (§ «ایمیل به نویسنده») → `pouryajafarzadeh@gmail.com` asks for the zip
   password. The user may already have it in old correspondence — check first.
2. **Download** `Khayyam_Persian_Dataset_Password_Protected.zip` (830.9 MB):
   Harvard Dataverse `doi:10.7910/DVN/WYRTKS`, or the GitHub release on
   `pouryajafarzadeh/Khayyam-Offline-Persian-Handwriting-Dataset`.
3. **Unzip** → `<root>/` with subdirs `digits/ numbers/ letters/ words/ sentences/`
   (+ `arithmetic signs/`).

- [ ] Acceptance: extracted tree exists; `python scripts/prepare_khayyam.py --inspect --root <root>` prints its structure without error.

## 2. Inspect and prepare Khayyam

1. `python scripts/prepare_khayyam.py --inspect --root <root>` — read the
   summary: letter folders are named by **index 1–34**; verify the index→letter
   mapping against the paper's table (note the ش/س order quirk) and write
   `labels/khayyam-letters.csv` (`folder,text`) if names are indices.
2. Determine the writer-ID convention in filenames (`--writer-regex`), e.g.
   `form(\d+)`. If writer IDs cannot be recovered, fall back to
   `--style-mode occlude` at training time.
3. Build manifests (line-level `sentences` are the best fit for the generator):

```bash
python scripts/prepare_khayyam.py --root <root> --out data/khayyam \
  --kinds words,sentences,numbers,signs \
  --labels-map labels/khayyam-letters.csv \  # only if needed
  --writer-regex 'form(\d+)' \               # adapt after inspect
  --split-by sample --val-frac 0.05
```

- [ ] Acceptance: `data/khayyam/manifest.jsonl` + `manifest.val.jsonl` +
  `summary.json` exist; `summary.json` shows nonzero counts per kind; a few
  records' `text` fields match their images visually.

## 3. Re-derive the user's sample crops

```bash
.venv/bin/prh preprocess --raw data/raw --out data/processed
```

- [ ] Acceptance: `data/processed/sample-riazi/lines/` contains the
  `page-003-line-*.png` crops referenced by `labels/user-handwriting.jsonl`.
  Labels are already written — transcribe **nothing** again; only verify the
  `low`-confidence rows in `labels/user-handwriting-review.jsonl` with the user
  and move confirmed rows into the main file.

## 4. Train the generator on the RTX 4060

Exact budget for 8 GB VRAM (verified knobs; adjust only on OOM):

```bash
.venv/bin/python scripts/train_generator.py \
  --manifest data/khayyam/manifest.jsonl \
  --val-manifest data/khayyam/manifest.val.jsonl \
  --out model_zoo/generator-khayyam \
  --steps 30000 --batch 16 --lr 2e-4 --timesteps 1000 \
  --base-ch 32 --style-dim 128 \
  --style-mode writer --amp
```

- OOM → `--batch 8` or `--base-ch 24`.
- No writer IDs → `--style-mode occlude`.
- Interrupted → `--resume model_zoo/generator-khayyam/ckpt.pt`.
- Expect roughly 1–2 h; watch `train.log` (loss should trend below 0.1).

Smoke-verify first (5 min, CPU/GPU): same command with `--steps 300` and
`data/synthetic/train.jsonl`.

- [ ] Acceptance: `model_zoo/generator-khayyam/ckpt.pt` produced; val loss
  reported in the log and decreasing; `generate_line.py` renders a readable
  line from the checkpoint (use `--compare` against a real crop).

## 5. TrOCR weights + feedback loop

1. `bash scripts/download_weights.sh` (needs HuggingFace access) →
   `model_zoo/trocr-fa/`.
2. Baseline CER on the user's labeled lines:

```bash
.venv/bin/python scripts/rank_candidates.py \
  --images data/processed/sample-riazi/lines/page-003-line-00{2,4,5,6,8}.png \
  --target-file labels/user-handwriting.jsonl --backend trocr \
  --trocr-model model_zoo/trocr-fa
```
   (For per-line targets run it once per line with `--target`.)

3. Optional: fine-tune TrOCR on Khayyam sentences + the user's `high`
   confidence rows (`scripts/finetune_trocr.py`) — improves the judge and the
   feedback loop.

- [ ] Acceptance: `rank_candidates.py --backend trocr` runs and reports CER
  per image; CER on clean printed-style lines is < 0.3.

## 6. Personalization to the user's handwriting

1. Ask the user for **1–2 more pages** of daily handwriting — 7 confident lines
  are enough for a demo but not for a convincing style. Add new labels to
  `labels/user-handwriting.jsonl` in the same format.
2. Fine-tune from the Khayyam checkpoint at low LR on the user's lines (plus
  Khayyam data replay at ~10:1 to avoid collapse):

```bash
.venv/bin/python scripts/train_generator.py \
  --manifest <mix: user + khayyam-subset> \
  --out model_zoo/generator-user \
  --steps 3000 --batch 8 --lr 5e-5 \
  --base-ch 32 --style-dim 128 --style-mode writer --amp \
  --resume model_zoo/generator-khayyam/ckpt.pt
```

- [ ] Acceptance: generated lines with the user's style embedding visibly
  differ from Khayyam style and resemble `outputs/compare-phase1.png` targets.

## 7. Full pipeline demo (the actual product)

For a requested text T:

1. Segment T into lines; render each line's glyph condition with **Vazirmatn**
  (shaping skeleton only) via `src/prh/gen/glyph.py`.
2. For each line: `generate_line.py --samples 8` → `rank_candidates.py
  --backend trocr` → keep best (this is the OCR feedback loop).
3. Compose: `prh assemble --images <best line pngs...> --out outputs/page.png
  --jitter 3 --seed 42` (RTL right-aligned by default).
4. Optional PDF export via `src/prh/io_pdf.py`.

- [ ] Acceptance: one A4 PNG/PDF page in the user's handwriting for a
  paragraph of Persian text; user approves the look.

## 8. Optional — publish weights

Push `generator-user` (and fine-tuned TrOCR) to HuggingFace Hub so future runs
skip training. Keep the Khayyam license/attribution in the model card.

## Notes & guardrails

- **Never** create a font file; output must always be generated images.
- Persian digits in labels; `prh.persian.normalize` is the canonical normalizer.
- Manifest image paths resolve **relative to the manifest's directory**.
- 8 GB VRAM budget: `base_ch 32`, `batch 16`, AMP on = ~3–5 GB. Never exceed
  `base_ch 48` on this card.
- `google_drive` connector is available but currently OFF — if the user wants
  dataset/weights transferred via Drive, ask them to turn it on first.
