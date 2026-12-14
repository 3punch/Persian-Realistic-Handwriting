#!/usr/bin/env python
"""Generate a handwritten line image: --text in the style of --style image(s).

Usage:
    python scripts/generate_line.py --text "سلام دنیا" \
        --style data/processed/sample-riazi/lines/page-003-line-005.png \
        --ckpt model_zoo/generator/ckpt.pt --out out.png
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--text", required=True)
    ap.add_argument("--style", action="append", required=True,
                    help="style reference line image(s) (repeatable)")
    ap.add_argument("--ckpt", default="model_zoo/generator/ckpt.pt")
    ap.add_argument("--config", default=None, help="defaults to ckpt dir config.json")
    ap.add_argument("--out", default="generated.png")
    ap.add_argument("--steps", type=int, default=50)
    ap.add_argument("--width", type=int, default=None)
    ap.add_argument("--device", default=None)
    args = ap.parse_args()

    import numpy as np
    import torch

    from prh.gen.data import load_line_image
    from prh.gen.glyph import render_glyph_line
    from prh.gen.model import LineGenerator

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    ckpt_path = Path(args.ckpt)
    cfg_path = Path(args.config) if args.config else ckpt_path.parent / "config.json"
    cfg = json.loads(cfg_path.read_text()) if cfg_path.exists() else {}

    model = LineGenerator(
        style_dim=cfg.get("style_dim", 128),
        base_ch=cfg.get("base_ch", 32),
        timesteps=cfg.get("timesteps", 1000),
    ).to(device)
    model.load_state_dict(torch.load(ckpt_path, map_location=device))
    model.eval()

    height = 64
    styles = [
        load_line_image(p, height=height) for p in args.style
    ]
    max_w = max(s.shape[1] for s in styles)
    width = args.width or max(max_w, 64)
    width = int(np.ceil(width / 8.0) * 8)

    def pad_to(a, w):
        if a.shape[1] >= w:
            return a[:, :w]
        out = np.zeros((a.shape[0], w), np.float32)
        out[:, : a.shape[1]] = a
        return out

    style_t = torch.tensor(
        np.stack([pad_to(s, width) for s in styles])
    )[None, :, None, :, :].to(device)  # (1, k, 1, H, W) — k style samples, batch 1

    glyph = torch.tensor(render_glyph_line(args.text, height=height, width=width))[None, None].to(device)

    sample = model.generate(glyph, style_t, steps=args.steps)[0, 0]
    # model convention: ink=1, bg=-1 -> dark ink on white paper
    img = (255 - (sample.clamp(-1, 1) + 1) / 2 * 255).byte().cpu().numpy()

    import cv2

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(out_path), img):
        raise IOError(f"failed to write {out_path}")
    print(f"generated -> {out_path}  ({width}x{height})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
