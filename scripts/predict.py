#!/usr/bin/env python
"""Run inference with a trained MSMC-CNNs checkpoint."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch
from PIL import Image

from msmc_cnn.model import msmc_cnn
from msmc_cnn.utils import load_checkpoint, load_config, set_seed


def predict_image(model, path, device, out_path=None, threshold=0.5):
    image = np.asarray(Image.open(path).convert("L"), dtype=np.float32) / 255.0
    x = torch.from_numpy(image[None, None]).to(device)
    model.eval()
    with torch.no_grad():
        prob = model.predict(x)[0, 0].cpu().numpy()
    mask = (prob >= threshold).astype(np.uint8) * 255
    result = Image.fromarray(mask)
    if out_path:
        Path(out_path).parent.mkdir(parents=True, exist_ok=True)
        result.save(out_path)
    return result, prob


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--input", required=True,
                        help="an image file or a directory of images")
    parser.add_argument("--output", default="outputs/predictions")
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    args = parser.parse_args()

    cfg = load_config(args.config)
    set_seed(cfg.get("seed", 2026))
    device = torch.device(
        "cuda" if args.device == "cuda" or
        (args.device == "auto" and torch.cuda.is_available()) else "cpu"
    )
    binary = bool(cfg.get("model", {}).get("binary_output", True))
    model = msmc_cnn(
        in_channels=1,
        num_classes=1 if binary else int(cfg["data"].get("num_classes", 2)),
        upsample_mode=cfg.get("model", {}).get("upsample_mode", "bicubic"),
        use_global_context=bool(cfg.get("model", {}).get("use_global_context", False)),
    ).to(device)
    load_checkpoint(args.checkpoint, model)

    src = Path(args.input)
    paths = sorted(src.glob("*.*")) if src.is_dir() else [src]
    for p in paths:
        out = Path(args.output) / (p.stem + "_mask.png")
        predict_image(model, p, device, out, args.threshold)
        print(f"{p} -> {out}")


if __name__ == "__main__":
    main()
