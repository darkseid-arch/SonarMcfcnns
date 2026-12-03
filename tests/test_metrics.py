import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pytest
import torch

from msmc_cnn.metrics import compute_metrics, fast_hist, SegMetricMeter
from msmc_cnn.losses import WeightedBCELoss


def test_perfect_prediction():
    target = torch.tensor([[0, 0, 1, 1], [1, 1, 0, 0]])
    hist = fast_hist(target, target, num_classes=2)
    scores = compute_metrics(hist)
    assert scores["PA"] == pytest.approx(100.0)
    assert scores["MA"] == pytest.approx(100.0)
    assert scores["MIU"] == pytest.approx(100.0)
    assert scores["FWIU"] == pytest.approx(100.0)


def test_meter_accumulates():
    meter = SegMetricMeter(num_classes=2)
    for _ in range(3):
        meter.update(torch.tensor([0, 1, 1]), torch.tensor([0, 1, 1]))
    assert meter.compute()["PA"] == pytest.approx(100.0)


def test_ignore_index():
    pred = torch.tensor([0, 1, 1])
    target = torch.tensor([0, 1, 255])
    hist = fast_hist(pred, target, num_classes=2, ignore_index=255)
    assert hist.sum() == 2


def test_weighted_bce_finite():
    logits = torch.randn(2, 1, 8, 8)
    target = torch.randint(0, 2, (2, 1, 8, 8))
    loss = WeightedBCELoss(alpha=0.65)(logits, target)
    assert torch.isfinite(loss) and loss.item() > 0
