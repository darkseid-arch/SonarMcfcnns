#!/usr/bin/env python
"""K-fold cross-validation (Section IV, Table 5 of the paper).

For each fold a fresh model is trained on (K-1)/K of the data and evaluated on
the remaining 1/K. Reports mean and variance of PA and MA.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch
from torch.utils.data import DataLoader

from msmc_cnn.dataset import SonarSegDataset, SonarTransform, kfold_split
from msmc_cnn.losses import get_loss
from msmc_cnn.model import msmc_cnn
from msmc_cnn.trainer import Trainer, evaluate
from msmc_cnn.utils import load_config, set_seed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--data-root", default="data")
    parser.add_argument("--k", type=int, default=None)
    parser.add_argument("--epochs", type=int, default=20,
                        help="epochs per fold (paper uses full training)")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--folds-cache", default=None)
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    args = parser.parse_args()

    cfg = load_config(args.config)
    set_seed(cfg.get("seed", 2026))
    dcfg = cfg["data"]
    k = args.k or int(cfg.get("cv", {}).get("k", 7))
    cache = Path(args.folds_cache or cfg.get("cv", {}).get("folds_cache", "outputs/kfold"))
    cache.mkdir(parents=True, exist_ok=True)

    device = torch.device(
        "cuda" if args.device == "cuda" or
        (args.device == "auto" and torch.cuda.is_available()) else "cpu"
    )
    image_root = Path(args.data_root) / dcfg["image_dir"]
    names = sorted(p.name for p in image_root.glob("*.*"))
    if not names:
        raise RuntimeError(f"no images found in {image_root}")

    ignore = int(dcfg.get("ignore_index", 255))
    tf_train = SonarTransform(
        crop_size=dcfg.get("crop_size"), train=True, ignore_index=ignore
    )
    tf_eval = SonarTransform(crop_size=None, train=False, ignore_index=ignore)

    results = []
    for fold in range(k):
        train_names, test_names = kfold_split(names, k=k, fold=fold,
                                              seed=cfg.get("seed", 2026))
        fold_dir = cache / f"fold_{fold}"
        fold_dir.mkdir(exist_ok=True)
        (fold_dir / "train.txt").write_text("\n".join(train_names) + "\n", encoding="utf-8")
        (fold_dir / "test.txt").write_text("\n".join(test_names) + "\n", encoding="utf-8")

        train_ds = SonarSegDataset(
            args.data_root, "train", dcfg["image_dir"], dcfg["mask_dir"],
            fold_dir / "train.txt", tf_train, ignore,
        )
        test_ds = SonarSegDataset(
            args.data_root, "test", dcfg["image_dir"], dcfg["mask_dir"],
            fold_dir / "test.txt", tf_eval, ignore,
        )
        train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True)
        test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False)

        binary = bool(cfg.get("model", {}).get("binary_output", True))
        model = msmc_cnn(
            num_classes=1 if binary else int(dcfg.get("num_classes", 2)),
            upsample_mode=cfg.get("model", {}).get("upsample_mode", "bicubic"),
        ).to(device)
        tcfg = dict(cfg["train"])
        tcfg["epochs"] = args.epochs
        tcfg["batch_size"] = args.batch_size
        criterion = get_loss(
            "weighted_bce" if binary else "ce",
            num_classes=int(dcfg.get("num_classes", 2)), ignore_index=ignore,
        )
        Trainer(model, train_loader, None, criterion, tcfg, device,
                checkpoint_dir=str(fold_dir / "ckpt")).fit()
        scores = evaluate(
            model, test_loader, criterion, device,
            num_classes=int(dcfg.get("num_classes", 2)), ignore_index=ignore,
        )
        row = {"fold": fold, **scores}
        results.append(row)
        print(f"fold {fold}: PA={scores['PA']:.2f}  MA={scores['MA']:.2f}")

    pa = np.array([r["PA"] for r in results])
    ma = np.array([r["MA"] for r in results])
    summary = {
        "k": k,
        "PA_mean": float(pa.mean()), "PA_var": float(pa.var()),
        "MA_mean": float(ma.mean()), "MA_var": float(ma.var()),
        "folds": results,
    }
    print(json.dumps({k2: round(v, 3) for k2, v in summary.items() if k2 != "folds"},
                     indent=2))
    (cache / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
