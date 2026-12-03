import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pytest
import torch

from msmc_cnn.layers import BicubicUpsample, ConvBlock, catmull_rom_kernel


def test_bicubic_kernel_phases():
    for scale in (2, 3, 4):
        kernel = catmull_rom_kernel(scale)
        assert kernel.shape == (4 * scale, 4 * scale)
        # every 2-D phase sub-matrix sums to ~1, so constant maps stay constant
        for phase in range(scale):
            sub = kernel[phase::scale, phase::scale]
            assert abs(sub.sum().item() - 1.0) < 0.08


@pytest.mark.parametrize("scale", [2, 4])
def test_bicubic_upsample_shape(scale):
    layer = BicubicUpsample(scale_factor=scale, channels=3)
    x = torch.randn(2, 3, 16, 20)
    y = layer(x)
    assert tuple(y.shape) == (2, 3, 16 * scale, 20 * scale)


def test_bicubic_preserves_constant():
    layer = BicubicUpsample(scale_factor=2, channels=1)
    x = torch.ones(1, 1, 12, 12)
    y = layer(x)
    # Border pixels see zero padding, as in standard interpolation; the
    # interior must remain exactly constant for a sum-one kernel.
    interior = y[:, :, 4:-4, 4:-4]
    assert torch.allclose(interior, torch.ones_like(interior), atol=1e-4)


def test_bicubic_gradient_flows():
    layer = BicubicUpsample(scale_factor=2, channels=2)
    x = torch.randn(1, 2, 8, 8, requires_grad=True)
    layer(x).square().mean().backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()


def test_conv_block_num_layers():
    block = ConvBlock(3, 8, kernel_size=3, num_layers=2)
    assert len(block.layers) == 2
    y = block(torch.randn(1, 3, 16, 16))
    assert tuple(y.shape) == (1, 8, 16, 16)
