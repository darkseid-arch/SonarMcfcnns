"""Segmentation metrics from Eqs. (6)-(9) of the paper.

PA  = sum_i n_ii / sum_i t_i
MA  = (1/n_cl) sum_i n_ii / t_i
MIU = (1/n_cl) sum_i n_ii / (t_i + sum_j n_ji - n_ii)
FWIU = (sum_k t_k)^-1 sum_i t_i * n_ii / (t_i + sum_j n_ji - n_ii)
"""

from __future__ import annotations

from typing import Dict

import numpy as np
import torch


def fast_hist(
    pred: torch.Tensor,
    target: torch.Tensor,
    num_classes: int,
    ignore_index: int = 255,
) -> torch.Tensor:
    """Confusion matrix with rows = ground truth, columns = prediction."""

    pred = pred.detach().reshape(-1).long()
    target = target.detach().reshape(-1).long()
    valid = (target >= 0) & (target < num_classes) & (target != ignore_index)
    idx = num_classes * target[valid] + pred[valid]
    hist = torch.bincount(idx, minlength=num_classes ** 2)
    return hist.reshape(num_classes, num_classes).float()


def compute_metrics(hist: torch.Tensor, eps: float = 1e-8) -> Dict[str, float]:
    """Compute PA, MA, MIU and FWIoU from a confusion matrix."""

    hist = hist.detach().cpu().float()
    total = hist.sum().clamp(min=eps)
    diag = hist.diag()
    gt_sum = hist.sum(dim=1)          # t_i
    pred_sum = hist.sum(dim=0)        # sum_j n_ji
    union = gt_sum + pred_sum - diag  # t_i + sum_j n_ji - n_ii

    valid_gt = gt_sum > 0
    valid_union = union > 0

    pa = diag.sum() / total
    ma = torch.where(
        valid_gt, diag / gt_sum.clamp(min=eps), torch.zeros_like(diag)
    ).mean()
    iou = torch.where(
        valid_union, diag / union.clamp(min=eps), torch.zeros_like(diag)
    )
    miu = iou[valid_union].mean() if valid_union.any() else torch.tensor(0.0)
    fwiu = (gt_sum * iou).sum() / gt_sum.sum().clamp(min=eps)

    return {
        "PA": float(pa) * 100.0,
        "MA": float(ma) * 100.0,
        "MIU": float(miu) * 100.0,
        "FWIU": float(fwiu) * 100.0,
    }


class SegMetricMeter:
    """Accumulate confusion matrices over an epoch or a whole dataset."""

    def __init__(self, num_classes: int = 2, ignore_index: int = 255) -> None:
        self.num_classes = num_classes
        self.ignore_index = ignore_index
        self.hist = torch.zeros(num_classes, num_classes, dtype=torch.float32)

    def reset(self) -> None:
        self.hist.zero_()

    def update(self, pred: torch.Tensor, target: torch.Tensor) -> None:
        self.hist += fast_hist(pred, target, self.num_classes, self.ignore_index)

    def compute(self) -> Dict[str, float]:
        return compute_metrics(self.hist)


def binary_iou(pred: torch.Tensor, target: torch.Tensor, eps: float = 1e-8) -> float:
    """Convenience IoU for binary masks (used by the demo/tests)."""

    pred = pred.detach().reshape(-1) > 0.5
    target = target.detach().reshape(-1) > 0.5
    inter = (pred & target).sum().float()
    union = (pred | target).sum().float()
    return float((inter / union.clamp(min=eps)) * 100.0)


__all__ = [
    "fast_hist",
    "compute_metrics",
    "SegMetricMeter",
    "binary_iou",
]
