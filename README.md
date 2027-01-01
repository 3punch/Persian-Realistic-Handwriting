# Handwriting Engine — Stage 4

A lightweight, CPU-only, multi-page PNG renderer for Persian, English and mixed-language study notes with mathematical formulas and five distinct page themes.

**Disclosure:** this is a **digital typographic renderer**, not a human-handwriting generator and not an imitation of any person's handwriting. Every generated page carries the visible label `DIGITALLY RENDERED STUDY NOTES`. The five themes are page layouts, **not** authentic handwriting styles or learned writer identities.

## Stage 4 features

- **Mathematical formulas** via Matplotlib MathText (no LaTeX installation, no GPU, no external services): inline `$...$` and display `$$...$$`, fractions, powers, subscripts, square roots, summations, integrals, Greek letters, and common LaTeX aliases (`\ge`, `\le`, `\ne`, `\bigl...\bigr`, `\text{...}`). Invalid expressions produce a clearly marked fallback box and a warning instead of crashing.
- **Persian shaping & bidi**: Pillow RAQM (HarfBuzz/FriBidi) when available, with a pure-Python `arabic-reshaper` + `python-bidi` fallback. Directional run layout keeps Persian letters joined, handles Persian punctuation (`،؛؟«»`), parentheses, Persian/ASCII digits and embedded English words inside RTL paragraphs, while English paragraphs and fenced code blocks stay LTR. Bundled Vazirmatn (OFL) fonts provide Persian + Latin coverage out of the box.
- **Intelligent pagination**: avoids splitting paragraphs unnecessarily, keeps headings with their following content, treats display formulas as atomic blocks, supports configurable margins/line spacing/page numbering (`N / total`), and streams finished pages to disk so very long documents stay O(1 page) in memory.
- **Five visual themes**, distinct in typography, line spacing, margins, heading treatment and subtle layout details: `classic`, `compact`, `wide`, `soft`, `exam-paper`.
- **Automated tests** covering Persian, English, mixed RTL/LTR, formulas, long multi-page documents, empty input, invalid formulas, punctuation/special characters, PNG integrity, and the CI workflow.

## Installation

Requires Python 3.10+ and a CPU only.

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
```

For the best Persian shaping on Linux, install `libraqm0` (used by GitHub Actions):

```bash
sudo apt-get install -y libraqm0 fonts-noto-core fonts-dejavu-core
```

Pillow wheels on Linux do not bundle `libraqm`; without it the engine uses the `arabic-reshaper` + `python-bidi` fallback automatically.

## Usage

```bash
# Basic (Stage 3 compatible CLI)
.venv/bin/python -m handwriting_engine \
    --input examples/stage4_demo.txt --style classic --output output/notes.png

# Choose any of the five themes
.venv/bin/python -m handwriting_engine \
    --input examples/mixed.txt --style exam-paper --output output/exam.png

# Custom layout and page numbers
.venv/bin/python -m handwriting_engine \
    --input examples/stage4_demo.txt --style wide \
    --margin-left 150 --margin-right 110 --margin-top 140 --line-spacing 1.2 \
    --show-total-pages --output output/wide.png

# Read from stdin
printf 'سلام $x^2$\n' | .venv/bin/python -m handwriting_engine --input - --output output/stdin.png

.venv/bin/python -m handwriting_engine --list-styles
.venv/bin/python -m handwriting_engine --version
```

Multi-page output is named `notes-01.png`, `notes-02.png`, ...; a single page is written to the exact `--output` path.

### Python API

```python
from handwriting_engine import render_pages, RenderOptions

paths = render_pages(
    "الگوریتم $O(n \\log n)$ و $\\frac{a}{b}$\n\n$$\\sum_{i=1}^{n} i = \\frac{n(n+1)}{2}$$",
    "output/notes.png",
    style_name="classic",          # or style="classic"
    options=RenderOptions(
        margin_left=120,
        line_spacing=1.15,
        page_numbers=True,
        total_pages=True,
        strict_math=False,         # True raises ValueError on invalid formulas
    ),
)
```

### Formula syntax

| Feature | Syntax | Example |
|---|---|---|
| Inline math | `$...$` | `انرژی $E = mc^2$ است` |
| Display math | `$$...$$` (own line or fenced block) | `$$\sum_{i=1}^{n} i = \frac{n(n+1)}{2}$$` |
| Fractions | `\frac{num}{den}` | `$\frac{a+b}{c}$` |
| Powers / subscripts | `x^2`, `x_{i+1}` | `$e^{-\alpha x}$` |
| Roots | `\sqrt{...}` | `$\sqrt{a^2 + b^2}$` |
| Sums / integrals | `\sum_{i=1}^{n}`, `\int_{0}^{\infty}` | `$$\int_{0}^{\infty} e^{-x} dx = 1$$` |
| Greek letters | `\alpha`, `\beta`, `\gamma`, `\pi`, `\theta`, `\sigma` | `$\alpha + \beta = \pi$` |
| Operators | `+ - \times \cdot \div \pm \leq \geq \neq \approx \infty \nabla \in` | `$w \geq 0$` |

Common LaTeX aliases (`\ge` → `\geq`, `\le` → `\leq`, `\ne` → `\neq`, `\bigl( ... \bigr)` → `\left( ... \right)`, `\text{...}` → `\mathrm{...}`) are normalised automatically. LaTeX environments such as `\begin{pmatrix} ... \end{pmatrix}` are **not** supported by MathText and fall back like any other unsupported command. Unsupported commands or malformed braces render a dashed fallback box containing the raw expression and emit `MathRenderWarning`; pass `--strict-math` (or `strict_math=True`) to raise `MathRenderError` instead. `$5 and $10` is treated as plain text unless the `$...$` pair is well-formed inline math.

### Document markup

- `#`, `##`, `###` — headings (kept with following content).
- `- item` / `* item` / `1. item` — list items.
- ` ```lang ... ``` ` — LTR code block in a tinted box.
- `` `inline code` `` — LTR inline code.
- `---` — horizontal rule.
- Blank lines separate paragraphs.

## Examples

`examples/mixed.txt` (Stage 3 sample), `examples/stage4_demo.txt` (Persian + English + inline/display math + code), and `examples/stage4_multipage.txt` (multi-page notes spanning several sections):

```bash
.venv/bin/python -m handwriting_engine --input examples/stage4_demo.txt \
    --style exam-paper --output output/demo.png --show-total-pages

# Multi-page example (writes output/multipage-01.png, -02.png, ...)
.venv/bin/python -m handwriting_engine --input examples/stage4_multipage.txt \
    --style classic --output output/multipage.png --show-total-pages
```

## Automated tests

```bash
.venv/bin/python -m pytest tests/test_styles.py tests/engine -q
```

## GitHub Actions

`.github/workflows/render.yml` runs on Ubuntu CPU runners (`ubuntu-24.04`), installs `libraqm0` and Noto/DejaVu fonts plus the minimal Python requirements, runs the test suite, renders the selected theme and all five demo themes, verifies every PNG with Pillow, and uploads `output/*.png` as a workflow artifact.

Open **Actions → Render study notes → Run workflow**, pick a theme and optionally enter custom text. Pushes to `main` and pull requests also run the workflow with `examples/stage4_demo.txt`.

## Font notes

- Bundled [Vazirmatn](https://github.com/rastikerdar/vazirmatn) TTFs (`assets/fonts/`, OFL-1.1) are a modern Persian/Latin UI typeface, **not** a handwriting font.
- Override with `--font /path/to/font.ttf` if you prefer another licensed font with Persian coverage.
- [Dastkhat](https://github.com/dastyar-io/dastkhat-font) (OFL-1.1) is an open Persian/Latin UI font, not a handwriting font.
- [IranNastaliq](https://github.com/farsi-fonts/fonts-irannastaliq) (OFL-1.1) is Persian calligraphy, not ordinary notebook handwriting.
- The MPHD dataset is useful for research/benchmarking but its CC BY-NC-ND license does not permit derivative training material; this project does not bundle or train on it.

---

## Legacy research pipeline (Phase 0–1)

The repository also retains the earlier `src/prh` OCR + style-conditioned diffusion research pipeline described below. It is independent of the Stage 4 `handwriting_engine` package and requires its own optional dependencies from `pyproject.toml` (`[gen]` / `[ocr]` extras).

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
- [x] Training / synthetic-bootstrap / generation scripts (`--amp`, `--resume`, `--val-manifest`)
- [x] End-to-end smoke training verified on CPU (loss 1.31 → 0.02, glyph structure emerges)
- [x] OCR feedback loop (best-of-N ranking by CER) — `prh/feedback.py`, `scripts/rank_candidates.py`
- [x] RTL page assembly — `prh/layout.py`, `prh assemble`
- [x] User handwriting transcription labels — `labels/user-handwriting{,-review}.jsonl`
- [ ] Quality training: GPU + Khayyam dataset (needs password + download — see below)
- [ ] TrOCR weights + feedback-judge quality (needs huggingface.co access)
- [ ] Personalization fine-tune on user samples

Full model/dataset survey and roadmap (in Persian): [`docs/research-fa.md`](docs/research-fa.md).
Khayyam dataset preparation + RTX 4060 training runbook (in Persian): [`docs/khayyam-guide.md`](docs/khayyam-guide.md).
**Remaining work checklist for a local agent:** [`docs/LOCAL_AGENT_PLAN.md`](docs/LOCAL_AGENT_PLAN.md).

## Quickstart

```bash
python3 -m venv .venv
.venv/bin/pip install -e ".[dev]"
.venv/bin/python -m pytest tests/ -q

# put sample PDFs in data/raw/, then:
.venv/bin/python -m prh.cli preprocess --raw data/raw --out data/processed --dpi 200

# OCR — requires local model weights (see scripts/download_weights.sh):
# install once with: .venv/bin/pip install -e ".[ocr]"
.venv/bin/python -m prh.cli ocr --doc sample-riazi --model model_zoo/trocr-fa

# score a transcription against ground truth:
.venv/bin/python -m prh.cli score --ref ref.txt --pred pred.txt
```

## Repository layout

```
handwriting_engine/   Stage 4 study-note renderer (this document)
  styles.py           five page themes
  document.py         headings, lists, code, inline/display math parser
  bidi.py             Persian shaping + directional run layout
  math.py             Matplotlib MathText renderer + graceful fallback
  renderer.py         pagination + PNG composition (Stage 3 API preserved)
  cli.py              command-line interface
examples/             mixed.txt (Stage 3) and stage4_demo.txt
.github/workflows/    render.yml (tests + PNG artifacts)

src/prh/              legacy research pipeline
  persian.py      Persian/Arabic normalization + charset
  metrics.py      CER / WER (Persian-aware)
  preprocess.py   binarization, skew correction, rule & scanner-artifact removal
  lines.py        text-line segmentation
  io_pdf.py       PDF -> page images
  pipeline.py     end-to-end preprocessing pipeline + manifest
  feedback.py     OCR feedback loop: best-of-N candidate ranking by CER
  layout.py       RTL page assembly (line images -> A4 page)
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
  train_generator.py       train the line generator (CPU/GPU; --amp/--resume)
  generate_line.py         text + style sample -> handwritten line PNG
  prepare_khayyam.py       Khayyam dataset inspection -> train/val manifests
  rank_candidates.py       best-of-N ranking of generated lines via OCR (CER)
labels/          user handwriting transcriptions (+ review queue)
assets/fonts/    Vazirmatn TTFs (OFL) — renderer and glyph-condition rendering
tests/           unit tests (test_styles.py + engine/ for Stage 4)
docs/research-fa.md       research survey (Persian)
docs/khayyam-guide.md     Khayyam runbook + RTX 4060 commands (Persian)
docs/LOCAL_AGENT_PLAN.md  remaining-work checklist for a local agent
```

### Generator quickstart (Phase 1)

Install the optional PyTorch generator dependency first:

```bash
.venv/bin/pip install -e ".[gen]"
```

```bash
.venv/bin/python scripts/make_synthetic_lines.py --out data/synthetic --writers 10 --per-writer 36
.venv/bin/python scripts/train_generator.py --manifest data/synthetic/manifest.jsonl \
    --out model_zoo/generator --steps 800 --batch 8 --timesteps 400
.venv/bin/python scripts/generate_line.py --text "سلام دنیا" \
    --style data/processed/sample-riazi/lines/page-003-line-005.png \
    --ckpt model_zoo/generator/ckpt.pt --out outputs/gen-salam.png

# Each invocation writes one image; run it with distinct --out paths:
for i in 00 01 02 03; do
  .venv/bin/python scripts/generate_line.py --text "سلام دنیا" \
    --style data/processed/sample-riazi/lines/page-003-line-005.png \
    --ckpt model_zoo/generator/ckpt.pt --out "outputs/samples/$i.png"
done

# Rank candidates (install .[ocr] and use --backend trocr for real OCR):
.venv/bin/python scripts/rank_candidates.py --images outputs/samples/*.png \
    --target "سلام دنیا" --backend mock   # or --backend trocr

# Compose lines into an RTL A4 page
.venv/bin/python -m prh.cli assemble --images outputs/samples/00.png \
    outputs/samples/01.png --out outputs/page.png --jitter 3 --seed 42
```

## Data & weights

`data/` and `model_zoo/` are **gitignored** on purpose:

- `data/raw/` — user handwriting samples (personal data: never commit)
- `data/processed/` — derived pages, line crops, `manifest.jsonl`
- `model_zoo/` — model weights (large binaries)

Model weights are hosted on HuggingFace; run `scripts/download_weights.sh` on a
machine with internet access and copy `model_zoo/` in. Training/fine-tuning
details: `scripts/finetune_trocr.py --help`.
