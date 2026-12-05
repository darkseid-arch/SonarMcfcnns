"""MSMC-CNNs: sonar image detection with multi-scale multi-column CNNs.

Official PyTorch implementation accompanying:
    Z. Wang and S. Zhang, "Sonar Image Detection Based on Multi-Scale
    Multi-Column Convolution Neural Networks", IEEE Access, vol. 7, 2019.
"""

from .model import (
    ColumnConfig,
    PAPER_COLUMNS,
    MSMCColumn,
    MSMCNet,
    msmc_cnn,
)
from .layers import BicubicUpsample, BicubicDeconv, ConvBlock, ConvBNAct
from .dataset import (
    SonarSegDataset,
    SonarTransform,
    SyntheticSonarDataset,
)
from .losses import (
    WeightedBCELoss,
    WeightedCELoss,
    DiceLoss,
    BCEDiceLoss,
    get_loss,
)
from .metrics import (
    SegMetricMeter,
    fast_hist,
    compute_metrics,
    binary_iou,
)
from .utils import (
    set_seed,
    load_config,
    AverageMeter,
    save_checkpoint,
    load_checkpoint,
    set_trainable_by_patterns,
    count_trainable,
    add_noise,
)

__version__ = "1.0.0"

__all__ = [
    "ColumnConfig", "PAPER_COLUMNS", "MSMCColumn", "MSMCNet", "msmc_cnn",
    "BicubicUpsample", "BicubicDeconv", "ConvBlock", "ConvBNAct",
    "SonarSegDataset", "SonarTransform", "SyntheticSonarDataset",
    "WeightedBCELoss", "WeightedCELoss", "DiceLoss", "BCEDiceLoss", "get_loss",
    "SegMetricMeter", "fast_hist", "compute_metrics", "binary_iou",
    "set_seed", "load_config", "AverageMeter", "save_checkpoint",
    "load_checkpoint", "set_trainable_by_patterns", "count_trainable",
    "add_noise",
]
