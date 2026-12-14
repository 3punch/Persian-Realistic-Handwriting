#!/usr/bin/env python
"""Train the style-conditioned line generator (Phase 1).

CPU works for smoke runs; real quality needs a GPU + real data (see
docs/research-fa.md). Checkpoints are plain torch state dicts + config.

Usage:
    python scripts/train_generator.py --manifest data/synthetic/manifest.jsonl \
        --out model_zoo/generator --steps 300 --batch 8 --timesteps 400
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--manifest", action="append", required=True,
                    help="JSONL manifest (repeatable)")
    ap.add_argument("--out", default="model_zoo/generator")
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--timesteps", type=int, default=400)
    ap.add_argument("--base-ch", type=int, default=32)
    ap.add_argument("--style-dim", type=int, default=128)
    ap.add_argument("--style-mode", choices=["self", "writer", "occlude"], default="writer")
    ap.add_argument("--save-every", type=int, default=100)
    ap.add_argument("--val-manifest", default=None, help="optional val JSONL (periodic val loss)")
    ap.add_argument("--resume", action="store_true", help="resume from <out>/ckpt.pt")
    ap.add_argument("--amp", action="store_true", help="mixed precision (CUDA)")
    ap.add_argument("--device", default=None)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    import torch
    from torch.utils.data import DataLoader, Dataset

    from prh.gen.data import LineDataset, collate_lines, load_manifest
    from prh.gen.model import LineGenerator

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(args.seed)

    items = []
    for m in args.manifest:
        base = Path(m).parent
        for it in load_manifest(m):
            it.image = str(base / it.image) if base != Path(".") else it.image
            items.append(it)

    class ItemDS(Dataset):
        def __init__(self, recs, style_mode):
            self.core = LineDataset(recs, base_dir=".", style_mode=style_mode, seed=args.seed)

        def __len__(self):
            return len(self.core)

        def __getitem__(self, i):
            return self.core.get(i)

    loader = DataLoader(
        ItemDS(items, args.style_mode), batch_size=args.batch, shuffle=True,
        collate_fn=collate_lines, drop_last=True,
    )

    model = LineGenerator(
        style_dim=args.style_dim, base_ch=args.base_ch, timesteps=args.timesteps
    ).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if args.resume and (out / "ckpt.pt").exists():
        model.load_state_dict(torch.load(out / "ckpt.pt", map_location=device))
        print(f"resumed from {out / 'ckpt.pt'}")

    val_loader = None
    if args.val_manifest:
        val_items = []
        vbase = Path(args.val_manifest).parent
        for it in load_manifest(args.val_manifest):
            it.image = str(vbase / it.image) if vbase != Path(".") else it.image
            val_items.append(it)
        val_loader = DataLoader(
            ItemDS(val_items, args.style_mode), batch_size=args.batch,
            shuffle=False, collate_fn=collate_lines,
        )

    use_amp = args.amp and device.startswith("cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    config = {
        "style_dim": args.style_dim, "base_ch": args.base_ch,
        "timesteps": args.timesteps, "style_mode": args.style_mode,
    }
    (out / "config.json").write_text(json.dumps(config))

    step, t0 = 0, time.time()
    model.train()
    while step < args.steps:
        for batch in loader:
            if step >= args.steps:
                break
            x0 = batch["target"].to(device)
            glyph = batch["glyph"].to(device)
            style = batch["style"].to(device)
            with torch.amp.autocast("cuda", enabled=use_amp):
                loss = model.loss(x0, glyph, style)
            opt.zero_grad()
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            step += 1
            if step % 20 == 0 or step == 1:
                rate = step / max(time.time() - t0, 1e-6)
                print(f"step {step:5d}/{args.steps} | loss {loss.item():.4f} | {rate:.2f} it/s")
            if step % args.save_every == 0:
                torch.save(model.state_dict(), out / "ckpt.pt")
                msg = f"  saved checkpoint at step {step}"
                if val_loader is not None:
                    model.eval()
                    vloss, nb = 0.0, 0
                    with torch.no_grad():
                        for vb in val_loader:
                            vloss += model.loss(
                                vb["target"].to(device),
                                vb["glyph"].to(device),
                                vb["style"].to(device),
                            ).item()
                            nb += 1
                            if nb >= 20:
                                break
                    model.train()
                    msg += f" | val loss {vloss / max(nb, 1):.4f}"
                print(msg)

    torch.save(model.state_dict(), out / "ckpt.pt")
    print(f"done. final checkpoint -> {out / 'ckpt.pt'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
