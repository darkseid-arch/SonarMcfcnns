"""Generic helpers: seeding, config, checkpoints, noise, fine-tuning."""

from __future__ import annotations

import fnmatch
import math
import os
import random
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence

import numpy as np
import torch
import yaml


def set_seed(seed: int = 2026) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def load_config(path: str | Path) -> Dict:
    """Load a YAML configuration file."""

    with open(path, "r", encoding="utf-8") as fh:
        return yaml.safe_load(fh)


class AverageMeter:
    """Running mean of scalar values."""

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self.val = 0.0
        self.avg = 0.0
        self.sum = 0.0
        self.count = 0

    def update(self, val: float, n: int = 1) -> None:
        self.val = float(val)
        self.sum += float(val) * n
        self.count += n
        self.avg = self.sum / max(self.count, 1)


def save_checkpoint(
    path: str | Path,
    model: torch.nn.Module,
    optimizer: Optional[torch.optim.Optimizer] = None,
    epoch: int = 0,
    extra: Optional[Dict] = None,
) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    state = {
        "epoch": epoch,
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict() if optimizer is not None else None,
    }
    if extra:
        state.update(extra)
    torch.save(state, path)


def load_checkpoint(
    path: str | Path,
    model: torch.nn.Module,
    optimizer: Optional[torch.optim.Optimizer] = None,
    strict: bool = True,
) -> Dict:
    # Only load trusted training artifacts.
    state = torch.load(path, map_location="cpu", weights_only=False)
    model.load_state_dict(state["model"], strict=strict)
    if optimizer is not None and state.get("optimizer") is not None:
        optimizer.load_state_dict(state["optimizer"])
    return state


# --------------------------------------------------------------------------- #
# Progressive fine-tuning (Fig. 10 of the paper)
# --------------------------------------------------------------------------- #
def set_trainable_by_patterns(
    model: torch.nn.Module, patterns: Iterable[str]
) -> List[str]:
    """Freeze all parameters, then unfreeze those matching a glob pattern.

    Patterns are matched against *parameter* names, e.g.
    ``"columns.*.conv6*"``. The special pattern ``"all"`` unfreezes everything.
    Returns the names of trainable parameters (useful for logging).
    """

    patterns = list(patterns)
    for param in model.parameters():
        param.requires_grad = False

    if "all" in patterns:
        for param in model.parameters():
            param.requires_grad = True
        return [name for name, _ in model.named_parameters()]

    trainable = []
    for name, param in model.named_parameters():
        if any(fnmatch.fnmatch(name, pat) for pat in patterns):
            param.requires_grad = True
            trainable.append(name)
    return trainable


def count_trainable(model: torch.nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


# --------------------------------------------------------------------------- #
# Robustness experiments (Fig. 15 of the paper)
# --------------------------------------------------------------------------- #
def add_noise(
    image: torch.Tensor, psnr: float, kind: str = "additive"
) -> torch.Tensor:
    """Corrupt a batch of images in [0, 1] at a target PSNR.

    Args:
        image: tensor with values roughly in [0, 1].
        psnr: target peak signal-to-noise ratio in dB.
        kind: ``"additive"`` (Gaussian) or ``"multiplicative"`` (speckle).
    """

    if psnr <= 0:
        raise ValueError("psnr must be positive")
    kind = kind.lower()
    mse = 1.0 / (10.0 ** (psnr / 10.0))
    std = math.sqrt(mse)

    if kind == "additive":
        return (image + torch.randn_like(image) * std).clamp(0.0, 1.0)
    if kind in ("multiplicative", "speckle"):
        noise = 1.0 + torch.randn_like(image) * std
        return (image * noise).clamp(0.0, 1.0)
    raise ValueError(f"Unsupported noise kind: {kind!r}")


def psnr_from_mse(mse: float, peak: float = 1.0) -> float:
    return float("inf") if mse <= 0 else 10.0 * math.log10(peak ** 2 / mse)


__all__ = [
    "set_seed",
    "load_config",
    "AverageMeter",
    "save_checkpoint",
    "load_checkpoint",
    "set_trainable_by_patterns",
    "count_trainable",
    "add_noise",
    "psnr_from_mse",
]
