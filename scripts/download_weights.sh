#!/usr/bin/env bash
# Download OCR model weights into model_zoo/.
#
# NOTE: requires access to huggingface.co. This sandbox does not have it, so
# run this on your own machine (or a GPU box) and copy `model_zoo/` over.
set -euo pipefail
cd "$(dirname "$0")/.."

python -m pip install -U "huggingface_hub[cli]"

# 1) base TrOCR (English handwriting pretraining — the fine-tune starting point)
huggingface-cli download microsoft/trocr-base-handwritten \
  --local-dir model_zoo/trocr-base-handwritten

# 2) Persian fine-tuned checkpoint (after running scripts/finetune_trocr.py):
#    either point `prh ocr --model` at your training output dir, or publish it
#    and download it here:
# huggingface-cli download <your-hf-org>/trocr-fa-handwriting \
#   --local-dir model_zoo/trocr-fa

echo "done. weights are in model_zoo/"
