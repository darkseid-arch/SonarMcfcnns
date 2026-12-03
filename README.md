# MSMC-CNNs — Sonar Image Detection Based on Multi-Scale Multi-Column CNNs

Official-style **PyTorch re-implementation** of the method described in:

> Z. Wang and S. Zhang, *"Sonar Image Detection Based on Multi-Scale Multi-Column Convolution Neural Networks"*, **IEEE Access**, vol. 7, pp. 160755–160767, 2019. DOI: [10.1109/ACCESS.2019.2951443](https://doi.org/10.1109/ACCESS.2019.2951443)

The original paper used TensorFlow 1.8 / Python 3.5. This repository reproduces the **architecture, loss, metrics and training strategy** in modern PyTorch so the code can actually run on current machines.

---

## 1. Method overview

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

---

## 2. Installation

```bash
git clone <your-repo-url>
cd MSMC-CNNs
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Python ≥ 3.8 and PyTorch ≥ 1.10 are recommended. CPU works; CUDA is optional.

---

## 3. Quick start (no dataset needed)

A synthetic sonar-like dataset is included for smoke tests and CI:

```bash
python examples/demo.py
python -m pytest tests -q
```

`examples/demo.py` generates speckle-corrupted images with elliptical targets and acoustic shadows, trains for a few epochs, evaluates PA/MA/MIU/FWIoU and writes `outputs/demo/demo_prediction.png`.

---

## 4. Data preparation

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

---

## 5. Training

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

---

## 6. Evaluation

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

---

## 7. Inference

```bash
python scripts/predict.py --checkpoint checkpoints/best.pth \
    --input path/to/image.png --output outputs/predictions
```

`--input` may also be a directory. Binary masks are saved as PNG.

---

## 8. Additional experiments

```bash
# Noise robustness (Figs. 15-16): additive & multiplicative noise at 50/45/40/35/30 dB PSNR
python scripts/noise_robustness.py --checkpoint checkpoints/best.pth --data-root data

# K-fold cross-validation (Table 5), K = 7 by default
python scripts/kfold_cv.py --config configs/default.yaml --data-root data --k 7 --epochs 20
```

`noise_robustness.py` writes `outputs/noise/noise_results.json`; `kfold_cv.py` writes `outputs/kfold/summary.json` with mean/variance of PA and MA.

---

## 9. Repository layout

```
MSMC-CNNs/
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

---

## 10. Reported results (from the paper, for reference)

| Model | PA (%) | MA (%) | MIU (%) | FWIU (%) |
|---|---|---|---|---|
| FCN | 92.84 | 75.96 | 66.81 | 86.92 |
| SegNet | 92.85 | 76.89 | 68.93 | 87.04 |
| U-Net | 93.25 | 76.89 | 67.93 | 87.04 |
| **MSMC-CNNs** | **95.32** | **78.03** | **69.32** | **88.61** |

> These numbers are copied from Table 1 of the original paper. They are **not** claimed by this re-implementation, whose scores depend on the dataset split and training budget you use.

---

## 11. Notes on fidelity

* The three columns, all convolution/pooling/deconvolution settings, the two multi-scale concatenations and the final fusion follow Fig. 4.
* MP4 uses `padding=1` with its 3×3 / stride-1 kernel so Conv4 and Conv5 share the same resolution and can be concatenated (as stated on page 5).
* The paper reports ≈32.18 M parameters (Table 2); this PyTorch implementation has **558,993** parameters for the exact layer stack drawn in Fig. 4. The difference likely comes from unspecified fully-connected/auxiliary layers in the original Caffe model. All reported conv configurations are reproduced as drawn.
* `use_global_context=True` enables an optional GAP branch; the paper mentions GAP in the discussion but does not draw it in Fig. 4, so it is off by default.
* The original implementation used TensorFlow 1.8 / CUDA 9 / Python 3.5 on Windows 7. This code targets modern PyTorch and is platform-independent.

---

## 12. Citation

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

## 13. License

MIT — see `LICENSE`.
