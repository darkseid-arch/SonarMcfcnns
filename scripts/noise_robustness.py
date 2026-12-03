#!/usr/bin/env python
"""Noise-robustness experiment (Section IV, Figs. 15-16 of the paper).

Adds Gaussian (additive) and speckle (multiplicative) noise at several PSNR
levels to the test set and reports PA / MA / MIU / FWIU for each level.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
from torch.utils.data import DataLoader

from msmc_cnn.dataset import SonarSegDataset, SonarTransform, SyntheticSonarDataset
from msmc_cnn.losses import get_loss
from msmc_cnn.metrics import SegMetricMeter
from msmc_cnn.model import msmc_cnn
from msmc_cnn.utils import add_noise, load_checkpoint, load_config, set_seed


@torch.no_grad()
def evaluate_noisy(model, loader, device, psnr, kind, num_classes, ignore):
    model.eval()
    meter = SegMetricMeter(num_classes=num_classes, ignore_index=ignore)
    for image, mask in loader:
        image = add_noise(image, psnr, kind).to(device)
        logits = model(image)
        if logits.shape[1] == 1:
            pred = (torch.sigmoid(logits) > 0.5).long()[:, 0]
        else:
            pred = logits.argmax(dim=1)
        target = mask[:, 0] if mask.dim() == 4 and mask.size(1) == 1 else mask
        meter.update(pred.cpu(), target)
    return meter.compute()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--data-root", default="data")
    parser.add_argument("--synthetic", action="store_true")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--out-dir", default=None)
    args = parser.parse_args()

    cfg = load_config(args.config)
    set_seed(cfg.get("seed", 2026))
    dcfg = cfg["data"]
    ncfg = cfg.get("noise", {})
    out_dir = Path(args.out_dir or ncfg.get("out_dir", "outputs/noise"))
    out_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device(
        "cuda" if args.device == "cuda" or
        (args.device == "auto" and torch.cuda.is_available()) else "cpu"
    )
    ignore = int(dcfg.get("ignore_index", 255))
    binary = bool(cfg.get("model", {}).get("binary_output", True))
    model = msmc_cnn(
        num_classes=1 if binary else int(dcfg.get("num_classes", 2)),
        upsample_mode=cfg.get("model", {}).get("upsample_mode", "bicubic"),
    ).to(device)
    load_checkpoint(args.checkpoint, model)

    tf = SonarTransform(crop_size=None, train=False, ignore_index=ignore)
    if args.synthetic:
        ds = SyntheticSonarDataset(num_samples=64, image_size=256, transform=tf,
                                   seed=cfg.get("seed", 2026) + 10000)
    else:
        ds = SonarSegDataset(
            args.data_root, "test", dcfg["image_dir"], dcfg["mask_dir"],
            dcfg["test_list"], tf, ignore,
        )
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False)

    results = {"additive": {}, "multiplicative": {}}
    for kind, key in (("additive", "additive_psnr"), ("multiplicative", "multiplicative_psnr")):
        for psnr in ncfg.get(key, [50, 45, 40, 35, 30]):
            scores = evaluate_noisy(
                model, loader, device, float(psnr), kind,
                int(dcfg.get("num_classes", 2)), ignore,
            )
            results[kind][str(psnr)] = scores
            print(
                f"{kind:14s} PSNR={psnr:>4}: "
                f"PA={scores['PA']:.2f} MA={scores['MA']:.2f} "
                f"MIU={scores['MIU']:.2f} FWIU={scores['FWIU']:.2f}"
            )

    (out_dir / "noise_results.json").write_text(
        json.dumps(results, indent=2), encoding="utf-8"
    )
    print(f"saved -> {out_dir / 'noise_results.json'}")


if __name__ == "__main__":
    main()
