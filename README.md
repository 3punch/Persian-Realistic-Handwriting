# Persian-Realistic-Handwriting

Synthesize arbitrary requested text in a user's own handwriting style — from a
single scan/photo/PDF sample. This is **not** font generation: the pipeline is
OCR + style-conditioned generative models (diffusion), with an OCR feedback
loop that guarantees the output actually reads as the requested text.

## Status

**Phase 0 — data + preprocessing + OCR baseline** ✅:
- [x] PDF → page images → deskew → rule/border-artifact removal
- [x] Text-line segmentation (projection profiles + valley splitting) with tests
- [x] Persian text normalization + CER/WER metrics with tests
- [x] Pluggable TrOCR recognizer backend + fine-tuning script
- [ ] TrOCR fine-tuned on Persian handwriting (needs GPU + weights — see below)

**Phase 1 — style-conditioned line generator** (engine complete):
- [x] Persian glyph conditioning (contextual shaping, RTL, ZWNJ) — `prh/gen/glyph.py`
- [x] Style encoder with high-frequency branch — `prh/gen/style_encoder.py`
- [x] Conditional U-Net + DDPM/DDIM diffusion — `prh/gen/unet.py`, `prh/gen/diffusion.py`
- [x] Training / synthetic-bootstrap / generation scripts
- [x] End-to-end smoke training verified on CPU (loss 1.31 → 0.02, glyph structure emerges)
- [ ] Quality training: GPU + real datasets (Khayyam, IfN/Farsi, ...) + larger model
- [ ] Personalization on user samples + OCR feedback loop (best-of-N via CER)

Full model/dataset survey and roadmap (in Persian): [`docs/research-fa.md`](docs/research-fa.md).
Khayyam dataset preparation + RTX 4060 training runbook (in Persian): [`docs/khayyam-guide.md`](docs/khayyam-guide.md).

## Quickstart

```bash
python3 -m venv .venv
.venv/bin/pip install -e ".[dev]"
.venv/bin/python -m pytest tests/ -q

# put sample PDFs in data/raw/, then:
.venv/bin/python -m prh.cli preprocess --raw data/raw --out data/processed --dpi 200

# OCR — requires local model weights (see scripts/download_weights.sh):
.venv/bin/python -m prh.cli ocr --doc sample-riazi --model model_zoo/trocr-fa

# score a transcription against ground truth:
.venv/bin/python -m prh.cli score --ref ref.txt --pred pred.txt
```

## Repository layout

```
src/prh/
  persian.py      Persian/Arabic normalization + charset
  metrics.py      CER / WER (Persian-aware)
  preprocess.py   binarization, skew correction, rule & scanner-artifact removal
  lines.py        text-line segmentation
  io_pdf.py       PDF -> page images
  pipeline.py     end-to-end preprocessing pipeline + manifest
  ocr/            pluggable recognizer backends (TrOCR)
  gen/            Phase 1: style-conditioned line generator
    glyph.py        Persian glyph conditioning (shaping + RTL rendering)
    tokenizer.py    char-level tokenizer
    style_encoder.py  style embedding (high-frequency branch)
    unet.py         conditional U-Net (FiLM style injection)
    diffusion.py    DDPM training / DDIM sampling
    model.py        LineGenerator wrapper
    data.py         manifests, loading, collation
scripts/
  download_weights.sh      fetch OCR weights (needs huggingface.co access)
  finetune_trocr.py        fine-tune TrOCR on Persian line images (GPU)
  make_synthetic_lines.py  synthetic bootstrapping dataset
  train_generator.py       train the line generator (CPU/GPU)
  generate_line.py         text + style sample -> handwritten line PNG
assets/fonts/    Vazirmatn TTFs (OFL) — glyph-condition rendering only
tests/           unit tests (37)
docs/research-fa.md     research survey (Persian)
```

### Generator quickstart (Phase 1)

```bash
.venv/bin/python scripts/make_synthetic_lines.py --out data/synthetic --writers 10 --per-writer 36
.venv/bin/python scripts/train_generator.py --manifest data/synthetic/manifest.jsonl \
    --out model_zoo/generator --steps 800 --batch 8 --timesteps 400
.venv/bin/python scripts/generate_line.py --text "سلام دنیا" \
    --style data/processed/sample-riazi/lines/page-003-line-005.png \
    --ckpt model_zoo/generator/ckpt.pt --out outputs/gen-salam.png
```

## Data & weights

`data/` and `model_zoo/` are **gitignored** on purpose:

- `data/raw/` — user handwriting samples (personal data: never commit)
- `data/processed/` — derived pages, line crops, `manifest.jsonl`
- `model_zoo/` — model weights (large binaries)

Model weights are hosted on HuggingFace; run `scripts/download_weights.sh` on a
machine with internet access and copy `model_zoo/` in. Training/fine-tuning
details: `scripts/finetune_trocr.py --help`.
