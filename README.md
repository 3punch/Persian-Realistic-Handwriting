# Persian-Realistic-Handwriting

Synthesize arbitrary requested text in a user's own handwriting style — from a
single scan/photo/PDF sample. This is **not** font generation: the pipeline is
OCR + style-conditioned generative models (diffusion), with an OCR feedback
loop that guarantees the output actually reads as the requested text.

## Status

**Phase 0 — data + preprocessing + OCR baseline** (current):
- [x] PDF → page images → deskew → rule/border-artifact removal
- [x] Text-line segmentation (projection profiles + valley splitting) with tests
- [x] Persian text normalization + CER/WER metrics with tests
- [x] Pluggable TrOCR recognizer backend + fine-tuning script
- [ ] TrOCR fine-tuned on Persian handwriting (needs GPU + weights — see below)
- [ ] Phase 1+: style encoder + diffusion generation, OCR feedback, page layout

Full model/dataset survey and roadmap (in Persian): [`docs/research-fa.md`](docs/research-fa.md).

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
scripts/
  download_weights.sh   fetch OCR weights (needs huggingface.co access)
  finetune_trocr.py     fine-tune TrOCR on Persian line images (GPU)
tests/                  unit tests
docs/research-fa.md     research survey (Persian)
```

## Data & weights

`data/` and `model_zoo/` are **gitignored** on purpose:

- `data/raw/` — user handwriting samples (personal data: never commit)
- `data/processed/` — derived pages, line crops, `manifest.jsonl`
- `model_zoo/` — model weights (large binaries)

Model weights are hosted on HuggingFace; run `scripts/download_weights.sh` on a
machine with internet access and copy `model_zoo/` in. Training/fine-tuning
details: `scripts/finetune_trocr.py --help`.
