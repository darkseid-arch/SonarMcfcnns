#!/usr/bin/env python
"""End-to-end smoke test with synthetic sonar-like images.

No dataset download required. Trains MSMC-CNNs for a couple of epochs,
evaluates PA/MA/MIU/FWIU and saves a prediction figure.

    python examples/demo.py
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
from torch.utils.data import DataLoader

from msmc_cnn.dataset import SyntheticSonarDataset, SonarTransform
from msmc_cnn.losses import get_loss
from msmc_cnn.model import msmc_cnn
from msmc_cnn.trainer import Trainer, evaluate, predict_mask
from msmc_cnn.utils import save_checkpoint, set_seed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--samples", type=int, default=24)
    parser.add_argument("--size", type=int, default=128)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--out-dir", default="outputs/demo")
    args = parser.parse_args()

    set_seed(2026)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)

    train_tf = SonarTransform(crop_size=args.size, train=True)
    eval_tf = SonarTransform(crop_size=None, train=False)
    train_ds = SyntheticSonarDataset(args.samples, args.size, train_tf, seed=2026)
    test_ds = SyntheticSonarDataset(12, args.size, eval_tf, seed=9026)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False)

    model = msmc_cnn(in_channels=1, num_classes=1).to(device)
    print(f"model: {model.count_parameters():,} parameters")
    criterion = get_loss("weighted_bce", alpha=0.65)
    cfg = {
        "optimizer": "adam", "lr": 1e-3, "weight_decay": 1e-4,
        "lr_scheduler": "none", "epochs": args.epochs,
    }

    t0 = time.time()
    Trainer(model, train_loader, test_loader, criterion, cfg, device,
            checkpoint_dir=str(out / "checkpoints")).fit()
    scores = evaluate(model, test_loader, criterion, device, num_classes=2)
    print("test:", {k: round(v, 2) for k, v in scores.items()})
    save_checkpoint(out / "demo.pth", model, epoch=args.epochs)

    # save an example prediction
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    img, mask = next(iter(test_loader))
    pred = predict_mask(model, img.to(device)).cpu()
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.5))
    for ax, data, title, cmap in zip(
        axes,
        [img[0, 0], mask[0], pred[0]],
        ["Input", "Ground truth", "Prediction"],
        ["gray", "gray", "jet"],
    ):
        ax.imshow(data, cmap=cmap)
        ax.set_title(title)
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(out / "demo_prediction.png", dpi=120)
    plt.close(fig)
    print(f"artifacts written to {out}  ({time.time() - t0:.1f}s)")


if __name__ == "__main__":
    main()
