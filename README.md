# MSMC-CNNs: Multi-Scale Multi-Column CNNs

Official PyTorch implementation of **MSMC-CNNs** for sonar image semantic segmentation and target detection.

> Zhen Wang and Shanwen Zhang. **Sonar Image Detection Based on Multi-Scale Multi-Column Convolution Neural Networks**. IEEE Access, 7, 160755-160767, 2019.

[Overview](#overview) | [Demo](#interactive-demo) | [Method](#method) | [Installation](#installation) | [Data Preparation](#data-preparation) | [Training](#training) | [Evaluation](#evaluation) | [Inference](#inference) | [Repository Structure](#repository-structure) | [Validation](#validation) | [Reported Results](#reported-results) | [Citation](#citation) | [License](#license)

## Overview

MSMC-CNNs uses three parallel convolution columns to segment underwater targets and shadows in side-scan sonar images.

### Interactive demo

Run a synthetic demonstration without datasets or pretrained weights:

```bash
python demo.py
```

Open `outputs/demo/index.html` for interactive controls. See [DEMO.md](DEMO.md) for installation, configuration and output details. A ready-made [offline report](demo.html) can be downloaded and opened locally.

![MSMC-CNNs synthetic demo preview](demo_preview.png)

This example runs the repository model with synthetic demo settings; it does not report real-data accuracy or robustness.

## Method

MSMC-CNNs is an encoder–decoder semantic-segmentation network for detecting underwater objects (and their shadows) in side-scan sonar images.

* **Encoder** — three *parallel* convolution columns with different kernel sizes (9×9 / 7×7 / 5×5 stems), each containing 12 convolution layers, 4 max-pooling layers and 2 multi-scale connections.
* **Decoder** — a **bicubic (Catmull–Rom) convolution** used as deconvolution (paper Eq. 1–4), instead of the bilinear interpolation used by FCN / SegNet / U-Net.
* **Fusion** — column outputs are concatenated, passed through a 1×1 Conv8 and Softmax/Sigmoid to produce the pixel-level detection map.
* **Training** — a three-stage **progressive fine-tuning** transfer-learning strategy (paper Fig. 10).

```
                    ┌── Column 1 (large kernel) ──┐
sonar image ────────┼── Column 2 (medium kernel) ─┼── concat ── Conv8 (1×1) ── Softmax ── mask
                    └── Column 3 (small kernel) ──┘
```

Each column:

```
Conv1 ─ MP1 ─ Conv2 ─ MP2 ─ Conv3 ─ MP3 ─ Conv4 ─ MP4 ─ Conv5
                              │                  │      │
                              │                  └──────┼── concat ── Deconv (bicubic ×2)
                              └─────────────────────────┼── concat ── Conv6 ── Conv7
```

### Exact per-column configuration (from Fig. 4 of the paper)

| Stage | Column 1 (large) | Column 2 (medium) | Column 3 (small) |
|---|---|---|---|
| Conv1 | 2 × 9×9 × 16 | 2 × 7×7 × 20 | 2 × 5×5 × 24 |
| MP1 | 2×2, s=2 | 2×2, s=2 | 2×2, s=2 |
| Conv2 | 2 × 7×7 × 32 | 2 × 5×5 × 40 | 2 × 3×3 × 48 |
| MP2 | 2×2, s=2 | 2×2, s=2 | 2×2, s=2 |
| Conv3 | 2 × 7×7 × 16 | 2 × 5×5 × 20 | 2 × 3×3 × 24 |
| MP3 | 2×2, s=2 | 2×2, s=2 | 2×2, s=2 |
| Conv4 | 2 × 7×7 × 16 | 2 × 7×7 × 20 | 2 × 7×7 × 24 |
| MP4 | 3×3, s=1, p=1 | 3×3, s=1, p=1 | 3×3, s=1, p=1 |
| Conv5 | 2 × 7×7 × 16 | 2 × 5×5 × 20 | 2 × 3×3 × 24 |
| Deconv | 1 × 7×7 × 16 | 1 × 7×7 × 20 | 1 × 7×7 × 24 |
| Conv6 | 1 × 7×7 × 16 | 1 × 5×5 × 20 | 1 × 3×3 × 24 |
| Conv7 | 1 × 7×7 × 8 | 1 × 5×5 × 10 | 1 × 3×3 × 12 |

Notation `p1 × p2×p3 × p4` = `p1` stacked convolutions, `p2×p3` kernel, `p4` output channels (as defined on page 5 of the paper). The bicubic deconvolution is implemented as a fixed 4s×4s Catmull–Rom transposed-convolution kernel with a 1×1 channel projection (`deconv_channels` above).

### Configuration notes

* The three columns, all convolution/pooling/deconvolution settings, the two multi-scale concatenations and the final fusion follow Fig. 4.
* MP4 uses `padding=1` with its 3×3 / stride-1 kernel so Conv4 and Conv5 share the same resolution and can be concatenated (as stated on page 5).
* Parameter counts depend on the active configuration. The default PyTorch layer stack has 558,993 parameters; use the model utilities to inspect a configured network.
* `use_global_context=True` enables an optional GAP branch; the paper mentions GAP in the discussion but does not draw it in Fig. 4, so it is off by default.
* This release uses PyTorch. The paper records the historical experimental environment as TensorFlow 1.8 / CUDA 9 / Python 3.5 on Windows 7.

## GPU training and validation

See [GPU.md](GPU.md) for CUDA wheel installation, device diagnostics, dataset requirements, smaller-batch starting profiles, training/validation commands and memory troubleshooting. The shared entry points are `python gpu.py doctor`, `python gpu.py train ...` and `python gpu.py validate ...`. This GPU update was statically reviewed; no local model training or GPU execution was performed.

## Installation

```bash
git clone https://github.com/darkseid-arch/SonarMcfcnns.git
cd SonarMcfcnns
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Python ≥ 3.8 and PyTorch ≥ 1.10 are recommended. CPU works; CUDA is optional.

## Data Preparation

The paper's sonar dataset is not publicly distributed with the article. Arrange any binary sonar segmentation dataset as follows (see `data/README.md`):

```
data/
├── images/  0001.png, 0002.png, ...
├── masks/   0001.png (0 = background, 255 = target), ...
├── train.txt
├── val.txt
└── test.txt
```

To generate the splits automatically:

```python
from msmc_cnn.dataset import write_split_lists
from pathlib import Path
names = [p.name for p in Path('data/images').glob('*.*')]
write_split_lists(names, 'data', ratios=(0.7, 0.2, 0.1))
```

The paper reports 4120 train / 932 validation / 1125 test images.

## Training

```bash
# standard training
python scripts/train.py --config configs/default.yaml --data-root data

# smoke test on synthetic data
python scripts/train.py --config configs/default.yaml --synthetic --epochs 2 --batch-size 2

# progressive fine-tuning from a pretrained checkpoint (Fig. 10)
python scripts/train.py --config configs/default.yaml --data-root data \
    --pretrained checkpoints/pretrain.pth --progressive
```

Default hyperparameters follow the paper: SGD + momentum, initial LR `0.001`, weight decay (regularisation λ) `0.001`, weighted BCE (Eq. 5) with foreground weight `α = 0.65`, poly LR schedule.

### Progressive fine-tuning (Fig. 10)

| Stage | Trainable modules |
|---|---|
| 1. `head` | newly initialised decoder / fusion / classifier |
| 2. `decoder` | decoder + deconv + head |
| 3. `all` | the entire network |

Edit `progressive.stages` in `configs/default.yaml` to change the schedule. `--progressive` runs all stages sequentially and saves one checkpoint directory per stage.

## Evaluation

```bash
python scripts/evaluate.py --config configs/default.yaml \
    --checkpoint checkpoints/best.pth --data-root data --split test --save-vis
```

Prints paper-style metrics and writes `outputs/eval/metrics.json`.

**Metric definitions** (Eqs. 6–9 in the paper):

* **PA** — pixel-classification accuracy
* **MA** — mean accuracy over classes
* **MIU** — mean intersection over union
* **FWIU** — frequency-weighted IoU

### Additional experiments

```bash
# Noise robustness (Figs. 15-16): additive & multiplicative noise at 50/45/40/35/30 dB PSNR
python scripts/noise_robustness.py --checkpoint checkpoints/best.pth --data-root data

# K-fold cross-validation (Table 5), K = 7 by default
python scripts/kfold_cv.py --config configs/default.yaml --data-root data --k 7 --epochs 20
```

`noise_robustness.py` writes `outputs/noise/noise_results.json`; `kfold_cv.py` writes `outputs/kfold/summary.json` with mean/variance of PA and MA.

## Inference

```bash
python scripts/predict.py --checkpoint checkpoints/best.pth \
    --input path/to/image.png --output outputs/predictions
```

`--input` may also be a directory. Binary masks are saved as PNG.

## Repository Structure

```
SonarMcfcnns/
├── configs/default.yaml           # all hyperparameters
├── msmc_cnn/
│   ├── layers.py                  # conv blocks + bicubic deconvolution
│   ├── model.py                   # MSMCNet (3 columns, multi-scale, fusion)
│   ├── dataset.py                 # sonar dataset, augmentation, synthetic demo data
│   ├── losses.py                  # weighted BCE / CE / Dice
│   ├── metrics.py                 # PA, MA, MIU, FWIU (Eqs. 6-9)
│   ├── trainer.py                 # train/eval loops + progressive fine-tuning
│   └── utils.py                   # seeding, checkpoints, noise, helpers
├── scripts/{train,evaluate,predict,kfold_cv,noise_robustness}.py
├── examples/demo.py               # dependency-free demo
├── tests/                         # 17 unit tests
└── data/README.md                 # dataset instructions
```

## Validation

A synthetic sonar-like dataset is included for smoke tests and CI:

```bash
python examples/demo.py
python -m pytest tests -q
```

`examples/demo.py` generates speckle-corrupted images with elliptical targets and acoustic shadows, trains for a few epochs, evaluates PA/MA/MIU/FWIoU and writes `outputs/demo/demo_prediction.png`.

## Reported Results

| Model | PA (%) | MA (%) | MIU (%) | FWIU (%) |
|---|---|---|---|---|
| FCN | 92.84 | 75.96 | 66.81 | 86.92 |
| SegNet | 92.85 | 76.89 | 68.93 | 87.04 |
| U-Net | 93.25 | 76.89 | 67.93 | 87.04 |
| **MSMC-CNNs** | **95.32** | **78.03** | **69.32** | **88.61** |

> These numbers are reported in Table 1 of the paper. Results from a new run depend on its dataset split, preprocessing and training configuration.

## Citation

```bibtex
@article{wang2019sonar,
  title={Sonar Image Detection Based on Multi-Scale Multi-Column Convolution Neural Networks},
  author={Wang, Zhen and Zhang, Shanwen},
  journal={IEEE Access},
  volume={7},
  pages={160755--160767},
  year={2019},
  doi={10.1109/ACCESS.2019.2951443}
}
```

## License

This project is released under the [MIT License](LICENSE).
