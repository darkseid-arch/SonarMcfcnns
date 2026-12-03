import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pytest
import torch

from msmc_cnn.model import MSMCNet, msmc_cnn


@pytest.mark.parametrize("size", [64, 128, 160])
def test_forward_shape(size):
    model = msmc_cnn(in_channels=1, num_classes=1)
    x = torch.randn(2, 1, size, size)
    y = model(x)
    assert tuple(y.shape) == (2, 1, size, size)
    assert torch.isfinite(y).all()


def test_three_columns_and_multiscale_connections():
    model = msmc_cnn()
    assert len(model.columns) == 3
    col = model.columns[0]
    assert col.mp1.kernel_size == 2 and col.mp1.stride == 2
    assert col.mp4.kernel_size == 3 and col.mp4.stride == 1
    assert col.conv1.num_layers == 2 and col.conv7.num_layers == 1


def test_multiclass_softmax():
    model = msmc_cnn(num_classes=2)
    y = model.predict(torch.randn(1, 1, 64, 64))
    assert y.shape[1] == 2
    assert torch.allclose(y.sum(dim=1), torch.ones_like(y[:, 0]), atol=1e-5)


def test_backward():
    model = msmc_cnn()
    x = torch.randn(1, 1, 64, 64)
    target = torch.randint(0, 2, (1, 1, 64, 64)).float()
    out = model(x)
    loss = torch.nn.functional.binary_cross_entropy_with_logits(out, target)
    loss.backward()
    for name, p in model.named_parameters():
        if p.requires_grad:
            assert p.grad is not None, name


def test_parameter_count():
    model = msmc_cnn()
    assert 100_000 < model.count_parameters() < 5_000_000
