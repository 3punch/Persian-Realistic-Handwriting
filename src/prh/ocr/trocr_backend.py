"""TrOCR-based line recognizer.

Weights are loaded from a LOCAL directory (this environment has no direct
access to huggingface.co). Use `scripts/download_weights.sh` on a machine
with internet access and copy `model_zoo/` over, or train your own with
`scripts/finetune_trocr.py`.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

_WEIGHTS_HINT = (
    "model weights not found at {path!s}.\n"
    "Run scripts/download_weights.sh on a machine with huggingface.co access\n"
    "and copy the resulting model_zoo/ directory here, or point --model to a\n"
    "local checkpoint of a fine-tuned TrOCR (see scripts/finetune_trocr.py)."
)


class TrOCRRecognizer:
    def __init__(
        self,
        model_dir: str | Path,
        device: str | None = None,
        max_new_tokens: int = 128,
    ) -> None:
        model_dir = Path(model_dir)
        if not model_dir.exists():
            raise FileNotFoundError(_WEIGHTS_HINT.format(path=model_dir))
        try:
            import torch
            from transformers import TrOCRProcessor, VisionEncoderDecoderModel
        except ImportError as exc:  # pragma: no cover
            raise RuntimeError(
                "TrOCR backend needs: pip install torch transformers sentencepiece"
            ) from exc

        self._torch = torch
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = device
        self.max_new_tokens = max_new_tokens
        self.processor = TrOCRProcessor.from_pretrained(str(model_dir))
        self.model = VisionEncoderDecoderModel.from_pretrained(str(model_dir))
        self.model.to(device).eval()

    def recognize(self, image: np.ndarray) -> str:
        return self.recognize_batch([image])[0]

    def recognize_batch(self, images: list[np.ndarray]) -> list[str]:
        from PIL import Image

        results: list[str] = []
        for image in images:
            if image.ndim == 2:
                pil = Image.fromarray(image).convert("RGB")
            else:
                pil = Image.fromarray(image[:, :, ::-1]).convert("RGB")
            inputs = self.processor(images=pil, return_tensors="pt").pixel_values.to(self.device)
            with self._torch.no_grad():
                generated = self.model.generate(
                    inputs, max_new_tokens=self.max_new_tokens
                )
            text = self.processor.batch_decode(generated, skip_special_tokens=True)[0]
            results.append(text)
        return results


def load_recognizer(model_dir: str | Path, device: str | None = None) -> TrOCRRecognizer:
    """Factory kept simple for now — more backends (e.g. Paddle) can be added."""
    return TrOCRRecognizer(model_dir, device=device)
