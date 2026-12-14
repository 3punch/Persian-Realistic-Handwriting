#!/usr/bin/env python
"""Fine-tune TrOCR on Persian handwritten line images (GPU recommended).

Dataset format: a CSV file with header `image_path,text`:

    image_path,text
    dataset/images/0001.png,نمونه متن فارسی
    dataset/images/0002.png,این یک متن نمونه است

Usage (on a machine with internet + GPU):

    python scripts/finetune_trocr.py \
        --base-model microsoft/trocr-base-handwritten \
        --train-csv dataset/train.csv \
        --val-csv dataset/val.csv \
        --output model_zoo/trocr-fa \
        --epochs 8

The output directory is a standard HuggingFace model dir; use it directly with
`prh ocr --model model_zoo/trocr-fa`. Persian normalization (ي→ی, ك→ک,
tashkeel removal) is applied to the labels before training via prh.persian.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-model", default="microsoft/trocr-base-handwritten")
    parser.add_argument("--train-csv", required=True)
    parser.add_argument("--val-csv", default=None)
    parser.add_argument("--output", default="model_zoo/trocr-fa")
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--max-target-length", type=int, default=128)
    args = parser.parse_args()

    try:
        import torch
        from PIL import Image
        from torch.utils.data import Dataset
        from transformers import (
            Seq2SeqTrainer,
            Seq2SeqTrainingArguments,
            TrOCRProcessor,
            VisionEncoderDecoderModel,
            default_data_collator,
        )
    except ImportError:
        print("needs: pip install torch transformers sentencepiece", file=sys.stderr)
        return 1

    import csv

    from prh.persian import normalize

    def load_csv(path: str) -> list[tuple[str, str]]:
        rows = []
        with open(path, encoding="utf-8") as f:
            for row in csv.DictReader(f):
                rows.append((row["image_path"], normalize(row["text"])))
        return rows

    processor = TrOCRProcessor.from_pretrained(args.base_model)
    model = VisionEncoderDecoderModel.from_pretrained(args.base_model)
    model.config.decoder_start_token_id = processor.tokenizer.cls_token_id or (
        processor.tokenizer.bos_token_id
    )
    model.config.pad_token_id = processor.tokenizer.pad_token_id
    model.config.vocab_size = model.config.decoder.vocab_size

    class LineDataset(Dataset):
        def __init__(self, rows):
            self.rows = rows

        def __len__(self):
            return len(self.rows)

        def __getitem__(self, idx):
            path, text = self.rows[idx]
            image = Image.open(path).convert("RGB")
            pixel_values = processor(images=image, return_tensors="pt").pixel_values.squeeze()
            labels = processor.tokenizer(
                text, padding="max_length", max_length=args.max_target_length,
                truncation=True,
            ).input_ids
            labels = [(l if l != processor.tokenizer.pad_token_id else -100) for l in labels]
            return {"pixel_values": pixel_values, "labels": torch.tensor(labels)}

    def compute_metrics(pred):
        pred_logits, labels = pred
        pred_ids = pred_logits.argmax(-1)
        labels[labels == -100] = processor.tokenizer.pad_token_id
        pred_str = processor.batch_decode(pred_ids, skip_special_tokens=True)
        label_str = processor.batch_decode(labels, skip_special_tokens=True)
        from prh.metrics import corpus_error_rates

        return corpus_error_rates(pred_str, label_str)

    train_ds = LineDataset(load_csv(args.train_csv))
    val_ds = LineDataset(load_csv(args.val_csv)) if args.val_csv else None

    # transformers v4 uses `evaluation_strategy`, v5 renamed it `eval_strategy`
    import inspect

    params = inspect.signature(Seq2SeqTrainingArguments.__init__).parameters
    strategy_key = "evaluation_strategy" if "evaluation_strategy" in params else "eval_strategy"

    training_args = Seq2SeqTrainingArguments(
        output_dir=args.output,
        predict_with_generate=True,
        save_strategy="epoch",
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        num_train_epochs=args.epochs,
        learning_rate=args.lr,
        fp16=torch.cuda.is_available(),
        logging_steps=50,
        save_total_limit=2,
        load_best_model_at_end=bool(val_ds),
        **{strategy_key: "epoch" if val_ds else "no"},
    )
    trainer = Seq2SeqTrainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        data_collator=default_data_collator,
        compute_metrics=compute_metrics if val_ds else None,
        tokenizer=processor.feature_extractor,
    )
    trainer.train()
    trainer.save_model(args.output)
    processor.save_pretrained(args.output)
    print(f"saved fine-tuned model to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
