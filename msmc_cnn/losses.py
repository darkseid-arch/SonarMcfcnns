"""Loss functions.

The paper's Eq. (5) is a weighted binary cross-entropy with an L2
regularisation term. The L2 term is applied through the optimiser's
``weight_decay`` (see ``configs/default.yaml``), which is equivalent.
"""

from __future__ import annotations

from typing import Optional, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F


class WeightedBCELoss(nn.Module):
    """Weighted binary cross-entropy (paper Eq. 5).

    ``Loss = mean( -[alpha * y * log(p) + (1-alpha) * (1-y) * log(1-p)] )``

    Args:
        alpha: weight of the foreground (target) class. Pixels of the
            background class receive weight ``1 - alpha``.
        ignore_index: label value excluded from the loss.
    """

    def __init__(self, alpha: float = 0.65, ignore_index: int = 255) -> None:
        super().__init__()
        if not 0.0 < alpha < 1.0:
            raise ValueError("alpha must be in (0, 1)")
        self.alpha = float(alpha)
        self.ignore_index = ignore_index

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        if target.dim() == 3:
            target = target.unsqueeze(1)  # (B,H,W) -> (B,1,H,W)
        elif target.dim() == 2:
            target = target[None, None]
        valid = target != self.ignore_index
        t = target.float()
        t = torch.where(valid, t, torch.zeros_like(t))

        bce = F.binary_cross_entropy_with_logits(
            logits, t, reduction="none"
        )
        weights = t * self.alpha + (1.0 - t) * (1.0 - self.alpha)
        weights = weights * valid.float()
        denom = valid.float().sum().clamp(min=1.0)
        return (bce * weights).sum() / denom


class WeightedCELoss(nn.Module):
    """Class-weighted cross-entropy for the multi-class variant."""

    def __init__(
        self,
        num_classes: int,
        weights: Optional[Sequence[float]] = None,
        ignore_index: int = 255,
    ) -> None:
        super().__init__()
        w = (
            torch.tensor(weights, dtype=torch.float32)
            if weights is not None
            else torch.ones(num_classes)
        )
        self.register_buffer("weights", w)
        self.ignore_index = ignore_index

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        if target.dim() == 4 and target.size(1) == 1:
            target = target[:, 0]
        target = target.long()
        valid = target != self.ignore_index
        if ((target[valid] < 0) | (target[valid] >= len(self.weights))).any():
            raise ValueError("Class label outside configured range")
        if not valid.any():return logits.sum() * 0
        return F.cross_entropy(
            logits, target, weight=self.weights, ignore_index=self.ignore_index
        )


class DiceLoss(nn.Module):
    """Soft Dice loss (useful for the small target regions in sonar images)."""

    def __init__(self, smooth: float = 1.0, ignore_index: int = 255) -> None:
        super().__init__()
        self.smooth = smooth
        self.ignore_index = ignore_index

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        probs = torch.sigmoid(logits)
        if target.dim() == 3:
            target = target.unsqueeze(1)
        elif target.dim() == 2:
            target = target[None, None]
        valid = (target != self.ignore_index).float()
        t = torch.where(valid.bool(), target.float(), torch.zeros_like(target.float()))
        probs = probs * valid
        intersection = (probs * t).sum()
        denom = probs.sum() + t.sum()
        return 1.0 - (2.0 * intersection + self.smooth) / (denom + self.smooth)


class BCEDiceLoss(nn.Module):
    """Weighted BCE + Dice, often more stable on highly imbalanced masks."""

    def __init__(self, alpha: float = 0.65, dice_weight: float = 0.5) -> None:
        super().__init__()
        self.bce = WeightedBCELoss(alpha=alpha)
        self.dice = DiceLoss()
        self.dice_weight = dice_weight

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        return self.bce(logits, target) + self.dice_weight * self.dice(logits, target)


def get_loss(
    name: str = "weighted_bce",
    num_classes: int = 1,
    alpha: float = 0.65,
    ignore_index: int = 255,
    **kwargs,
) -> nn.Module:
    """Loss factory used by the training script."""

    name = name.lower()
    if name in ("weighted_bce", "wbce"):
        return WeightedBCELoss(alpha=alpha, ignore_index=ignore_index)
    if name == "bce":
        return nn.BCEWithLogitsLoss()
    if name in ("weighted_ce", "ce", "cross_entropy"):
        return WeightedCELoss(num_classes, ignore_index=ignore_index, **kwargs)
    if name == "dice":
        return DiceLoss(ignore_index=ignore_index)
    if name in ("bce_dice", "bcedice"):
        return BCEDiceLoss(alpha=alpha, **kwargs)
    raise ValueError(f"Unsupported loss: {name!r}")


__all__ = [
    "WeightedBCELoss",
    "WeightedCELoss",
    "DiceLoss",
    "BCEDiceLoss",
    "get_loss",
]
