#!/usr/bin/env python
"""Evaluate a trained MSMC-CNNs checkpoint with PA / MA / MIU / FWIU."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch
from gpu_runtime import Precision, floats, require_device
from PIL import Image
from torch.utils.data import DataLoader

from msmc_cnn.dataset import SonarSegDataset, SonarTransform, SyntheticSonarDataset
from msmc_cnn.losses import get_loss
from msmc_cnn.model import msmc_cnn
from msmc_cnn.trainer import evaluate, predict_mask
from msmc_cnn.utils import load_checkpoint, load_config, set_seed


def save_visualization(image, target, pred, path):
    """Side-by-side image / ground truth / prediction, colour-coded."""

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    img = image.squeeze().cpu().numpy()
    tgt = target.squeeze().cpu().numpy()
    prd = pred.squeeze().cpu().numpy()
    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    axes[0].imshow(img, cmap="gray")
    axes[0].set_title("Sonar image")
    axes[1].imshow(tgt, cmap="gray")
    axes[1].set_title("Ground truth")
    axes[2].imshow(prd, cmap="jet")
    axes[2].set_title("Prediction")
    for ax in axes:
        ax.axis("off")
    fig.tight_layout()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=120)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--data-root", default="data")
    parser.add_argument("--split", default="test")
    parser.add_argument("--synthetic", action="store_true")
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--tile-size",type=int,default=0)
    parser.add_argument("--out-dir", default="outputs/eval")
    parser.add_argument("--save-vis", action="store_true")
    parser.add_argument("--num-vis", type=int, default=8)
    args = parser.parse_args()

    cfg = load_config(args.config)
    set_seed(cfg.get("seed", 2026))
    dcfg = cfg["data"]
    device = require_device(args.device)
    ignore = int(dcfg.get("ignore_index", 255))

    binary = bool(cfg.get("model", {}).get("binary_output", True))
    model = msmc_cnn(
        in_channels=1,
        num_classes=1 if binary else int(dcfg.get("num_classes", 2)),
        upsample_mode=cfg.get("model", {}).get("upsample_mode", "bicubic"),
        use_global_context=bool(cfg.get("model", {}).get("use_global_context", False)),
    ).to(device)
    load_checkpoint(args.checkpoint, model)
    model.eval()

    tf = SonarTransform(crop_size=None, train=False, ignore_index=ignore)
    if args.synthetic:
        ds = SyntheticSonarDataset(num_samples=64, image_size=256, transform=tf,
                                   seed=cfg.get("seed", 2026) + 10000)
    else:
        ds = SonarSegDataset(
            args.data_root, args.split, dcfg["image_dir"], dcfg["mask_dir"],
            dcfg.get(f"{args.split}_list"), tf, ignore,
        )
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False)

    criterion = get_loss(
        "weighted_bce" if binary else "ce",
        num_classes=int(dcfg.get("num_classes", 2)), ignore_index=ignore,
    )
    criterion = criterion.to(device)
    scores = evaluate(
        model, loader, criterion, device,
        num_classes=int(dcfg.get("num_classes", 2)), ignore_index=ignore,
        tile_size=args.tile_size,
    )

    print("Results (paper Table 1 style)")
    print(f"  PA   = {scores['PA']:.2f} %")
    print(f"  MA   = {scores['MA']:.2f} %")
    print(f"  MIU  = {scores['MIU']:.2f} %")
    print(f"  FWIU = {scores['FWIU']:.2f} %")

    Path(args.out_dir).mkdir(parents=True, exist_ok=True)
    with open(os.path.join(args.out_dir, "metrics.json"), "w", encoding="utf-8") as fh:
        json.dump(scores, fh, indent=2)

    if args.save_vis:
        saved = 0
        for i, (img, mask) in enumerate(loader):
            img = img.to(device)
            if args.tile_size:
                from msmc_cnn.trainer import tiled_logits
                logits = tiled_logits(model,img.cpu(),device,args.tile_size)
                pred = (logits[:,0].sigmoid()>.5).long() if binary else logits.argmax(1)
            else:
                pred = predict_mask(model, img).cpu()
            for j in range(img.size(0)):
                if saved >= args.num_vis:
                    break
                save_visualization(
                    img[j], mask[j], pred[j],
                    os.path.join(args.out_dir, f"vis_{saved:03d}.png"),
                )
                saved += 1
            if saved >= args.num_vis:
                break
        print(f"saved {saved} visualisations to {args.out_dir}")


if __name__ == "__main__":
    main()
