#!/usr/bin/env python
"""Train MSMC-CNNs on a sonar segmentation dataset.

Examples
--------
# quick smoke test on synthetic sonar-like images
python scripts/train.py --config configs/default.yaml --synthetic --epochs 2 --batch-size 2

# real dataset
python scripts/train.py --config configs/default.yaml --data-root data

# progressive fine-tuning from a pretrained checkpoint
python scripts/train.py --config configs/default.yaml --data-root data \
    --pretrained checkpoints/pretrain.pth --progressive
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
from gpu_runtime import Precision, floats, require_device
from torch.utils.data import DataLoader

from msmc_cnn.dataset import (
    SonarSegDataset,
    SonarTransform,
    SyntheticSonarDataset,
)
from msmc_cnn.losses import get_loss
from msmc_cnn.model import msmc_cnn
from msmc_cnn.trainer import Trainer, evaluate, progressive_fit
from msmc_cnn.utils import (
    load_checkpoint,
    load_config,
    set_seed,
)


def build_loaders(cfg, args):
    dcfg = cfg["data"]
    crop = args.crop_size if args.crop_size is not None else dcfg.get("crop_size")
    num_workers = int(dcfg.get("num_workers", 0 if args.synthetic else 4))

    train_tf = SonarTransform(
        crop_size=crop, train=True, noise_std=0.02,
        ignore_index=int(dcfg.get("ignore_index", 255)),
    )
    eval_tf = SonarTransform(
        crop_size=None, train=False,
        ignore_index=int(dcfg.get("ignore_index", 255)),
    )

    if args.synthetic:
        train_ds = SyntheticSonarDataset(
            num_samples=args.num_samples, image_size=args.image_size,
            transform=train_tf, seed=cfg.get("seed", 2026),
        )
        val_ds = SyntheticSonarDataset(
            num_samples=max(args.num_samples // 4, 8), image_size=args.image_size,
            transform=eval_tf, seed=cfg.get("seed", 2026) + 10000,
        )
    else:
        train_ds = SonarSegDataset(
            args.data_root, "train", dcfg["image_dir"], dcfg["mask_dir"],
            dcfg["train_list"], train_tf, dcfg.get("ignore_index", 255),
        )
        val_ds = SonarSegDataset(
            args.data_root, "val", dcfg["image_dir"], dcfg["mask_dir"],
            dcfg["val_list"], eval_tf, dcfg.get("ignore_index", 255),
        )

    train_loader = DataLoader(
        train_ds, batch_size=args.batch_size, shuffle=True,
        num_workers=num_workers, pin_memory=bool(dcfg.get("pin_memory", True)),
    )
    val_loader = DataLoader(
        val_ds, batch_size=1, shuffle=False,
        num_workers=num_workers, pin_memory=bool(dcfg.get("pin_memory", True)),
    )
    return train_loader, val_loader


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--data-root", default=None)
    parser.add_argument("--synthetic", action="store_true",
                        help="use generated sonar-like images for a smoke test")
    parser.add_argument("--num-samples", type=int, default=64)
    parser.add_argument("--image-size", type=int, default=256)
    parser.add_argument("--crop-size", type=int, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--pretrained", default=None,
                        help="checkpoint path for transfer / progressive fine-tuning")
    parser.add_argument("--progressive", action="store_true",
                        help="run the three-stage progressive fine-tuning of Fig. 10")
    parser.add_argument("--checkpoint-dir", default="checkpoints")
    parser.add_argument("--seed", type=int, default=None)
    args = parser.parse_args()

    cfg = load_config(args.config)
    if args.seed is not None:
        cfg["seed"] = args.seed
    set_seed(cfg.get("seed", 2026))

    tcfg = cfg["train"]
    args.data_root = args.data_root or cfg["data"].get("root", "data")
    if args.epochs is not None:
        tcfg["epochs"] = args.epochs
    if args.batch_size is not None:
        tcfg["batch_size"] = args.batch_size
    if args.lr is not None:
        tcfg["lr"] = args.lr

    args.batch_size = args.batch_size or int(tcfg.get("batch_size", 4))
    device = require_device(args.device)
    print(f"device: {device}")

    binary = bool(cfg.get("model", {}).get("binary_output", True))
    model = msmc_cnn(
        in_channels=1,
        num_classes=1 if binary else int(cfg["data"].get("num_classes", 2)),
        upsample_mode=cfg.get("model", {}).get("upsample_mode", "bicubic"),
        use_global_context=bool(cfg.get("model", {}).get("use_global_context", False)),
    ).to(device)
    print(f"model parameters: {model.count_parameters():,}")

    pretrained = args.pretrained or cfg.get("model", {}).get("pretrained")
    if pretrained:
        state = load_checkpoint(pretrained, model)
        print(f"loaded pretrained weights from {pretrained} (epoch {state.get('epoch')})")

    if args.batch_size < 1 or tcfg["epochs"] < 1:raise ValueError("Positive batch size and epochs required")
    train_loader, val_loader = build_loaders(cfg, args)

    loss_name = tcfg.get("loss", "weighted_bce")
    if not binary and loss_name in ("weighted_bce", "bce"):
        print("[info] multi-class output detected; using weighted cross-entropy")
        loss_name = "ce"
    criterion = get_loss(
        loss_name,
        num_classes=int(cfg["data"].get("num_classes", 2)),
        alpha=float(tcfg.get("alpha", 0.65)),
        ignore_index=int(cfg["data"].get("ignore_index", 255)),
    )

    criterion = criterion.to(device)
    if args.progressive:
        results = progressive_fit(
            model, train_loader, val_loader, criterion, cfg, device,
            checkpoint_dir=args.checkpoint_dir,
        )
        for row in results:
            print(row)
    else:
        trainer = Trainer(
            model, train_loader, val_loader, criterion, tcfg, device,
            checkpoint_dir=args.checkpoint_dir,
        )
        final = trainer.fit()
        print("final epoch:", final)

    scores = evaluate(
        model, val_loader, criterion, device,
        num_classes=int(cfg["data"].get("num_classes", 2)),
        ignore_index=int(cfg["data"].get("ignore_index", 255)),
        tile_size=int(tcfg.get("eval_tile",0)),
    )
    print("validation:", {k: round(v, 3) for k, v in scores.items()})


if __name__ == "__main__":
    main()
