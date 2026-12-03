"""Sonar image segmentation datasets and augmentation.

The repository does not bundle the sonar data used in the paper. Point
``root`` at a directory organised as described in ``data/README.md``.
"""

from __future__ import annotations

import os
import random
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset


def _read_list(path: str | Path) -> List[str]:
    with open(path, "r", encoding="utf-8") as fh:
        return [line.strip() for line in fh if line.strip() and not line.startswith("#")]


class SonarTransform:
    """Joint image/mask augmentation preserving geometric alignment.

    Args:
        crop_size: random crop size for training (``None`` disables cropping).
        train: enables random horizontal/vertical flips and 90-degree rotations.
        noise_std: std of additive Gaussian noise applied to the image only.
        mean, std: per-image normalisation statistics.
        ignore_index: label value kept untouched (ignored by the loss).
    """

    def __init__(
        self,
        crop_size: Optional[int] = None,
        train: bool = False,
        noise_std: float = 0.0,
        mean: float = 0.5,
        std: float = 0.25,
        ignore_index: int = 255,
    ) -> None:
        self.crop_size = crop_size
        self.train = train
        self.noise_std = noise_std
        self.mean = mean
        self.std = std
        self.ignore_index = ignore_index

    def __call__(
        self, image: np.ndarray, mask: np.ndarray
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        # image: float32 HxW in [0, 1]; mask: int64 HxW with values 0/1/255
        if self.crop_size is not None:
            h, w = image.shape
            if h >= self.crop_size and w >= self.crop_size:
                top = random.randint(0, h - self.crop_size)
                left = random.randint(0, w - self.crop_size)
                image = image[top:top + self.crop_size, left:left + self.crop_size]
                mask = mask[top:top + self.crop_size, left:left + self.crop_size]

        if self.train:
            if random.random() < 0.5:
                image = np.fliplr(image).copy()
                mask = np.fliplr(mask).copy()
            if random.random() < 0.5:
                image = np.flipud(image).copy()
                mask = np.flipud(mask).copy()
            k = random.randint(0, 3)
            if k:
                image = np.rot90(image, k).copy()
                mask = np.rot90(mask, k).copy()

        if self.noise_std > 0 and self.train:
            image = image + np.random.normal(0.0, self.noise_std, image.shape)
            image = np.clip(image, 0.0, 1.0)

        image = (image - self.mean) / self.std
        image_t = torch.from_numpy(np.ascontiguousarray(image, dtype=np.float32))[None]
        mask_t = torch.from_numpy(np.ascontiguousarray(mask, dtype=np.int64))
        return image_t, mask_t


class SonarSegDataset(Dataset):
    """Binary sonar segmentation dataset.

    Masks are converted from ``{0, 255}`` (LabelMe style) to ``{0, 1}``;
    ``ignore_index`` pixels are kept for the loss to discard.
    """

    def __init__(
        self,
        root: str | Path,
        split: str = "train",
        image_dir: str = "images",
        mask_dir: str = "masks",
        list_file: Optional[str | Path] = None,
        transform: Optional[SonarTransform] = None,
        ignore_index: int = 255,
    ) -> None:
        self.root = Path(root)
        self.split = split
        self.ignore_index = ignore_index
        self.transform = transform

        if list_file is None:
            list_file = self.root / f"{split}.txt"
        self.samples: List[Tuple[Path, Path]] = []
        for name in _read_list(list_file):
            stem = Path(name).stem
            # keep the original extension when possible
            img_path = self.root / image_dir / name
            if not img_path.exists():
                candidates = list((self.root / image_dir).glob(stem + ".*"))
                if not candidates:
                    raise FileNotFoundError(f"image not found for {name!r}")
                img_path = candidates[0]
            mask_candidates = list((self.root / mask_dir).glob(stem + ".*"))
            if not mask_candidates:
                raise FileNotFoundError(f"mask not found for {name!r}")
            self.samples.append((img_path, mask_candidates[0]))

        if not self.samples:
            raise RuntimeError(f"no samples found in {list_file}")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int):
        img_path, mask_path = self.samples[index]
        image = np.asarray(Image.open(img_path).convert("L"), dtype=np.float32) / 255.0
        raw = np.asarray(Image.open(mask_path).convert("L"))
        mask = np.where(raw > 127, 1, 0).astype(np.int64)
        mask[raw == self.ignore_index] = self.ignore_index

        if self.transform is not None:
            return self.transform(image, mask)
        return (
            torch.from_numpy(image[None].copy()),
            torch.from_numpy(mask.copy()),
        )


class SyntheticSonarDataset(Dataset):
    """Synthetic side-scan-like images for demos and unit tests.

    Generates speckle-corrupted backgrounds with a bright elliptical target
    and its acoustic shadow, plus a binary ground-truth mask.
    """

    def __init__(
        self,
        num_samples: int = 64,
        image_size: int = 256,
        transform: Optional[SonarTransform] = None,
        seed: int = 2026,
        speckle: float = 0.35,
    ) -> None:
        self.num_samples = num_samples
        self.image_size = image_size
        self.transform = transform
        self.seed = seed
        self.speckle = speckle

    def __len__(self) -> int:
        return self.num_samples

    def __getitem__(self, index: int):
        rng = np.random.RandomState(self.seed + index)
        size = self.image_size
        yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)

        # seabed background with speckle (multiplicative) noise
        base = 0.25 + 0.15 * np.sin(xx / 37.0 + rng.rand() * 6.28)
        image = np.clip(base * (1.0 + self.speckle * rng.randn(size, size)), 0, 1)

        cx = rng.uniform(size * 0.25, size * 0.75)
        cy = rng.uniform(size * 0.25, size * 0.75)
        rx = rng.uniform(size * 0.06, size * 0.13)
        ry = rng.uniform(size * 0.06, size * 0.13)
        angle = rng.uniform(0, np.pi)
        ca, sa = np.cos(angle), np.sin(angle)
        xr = (xx - cx) * ca + (yy - cy) * sa
        yr = -(xx - cx) * sa + (yy - cy) * ca
        ellipse = (xr / rx) ** 2 + (yr / ry) ** 2

        mask = (ellipse < 1.0).astype(np.int64)
        image[ellipse < 1.0] = np.clip(
            0.85 + 0.12 * rng.randn(int((ellipse < 1.0).sum())), 0, 1
        )
        # acoustic shadow just behind the target
        shadow = (ellipse >= 1.0) & (ellipse < 3.2) & (yr > 0)
        image[shadow] *= 0.25
        image = np.clip(image, 0.0, 1.0)

        if self.transform is not None:
            return self.transform(image, mask)
        return (
            torch.from_numpy(image[None].copy()),
            torch.from_numpy(mask.copy()),
        )


def write_split_lists(
    names: Sequence[str],
    out_dir: str | Path,
    ratios: Sequence[float] = (0.7, 0.2, 0.1),
    seed: int = 2026,
) -> None:
    """Randomly split filenames into train/val/test list files.

    The paper uses 70% training / 20% of that for validation / 10% test.
    """

    names = list(names)
    random.Random(seed).shuffle(names)
    n = len(names)
    n_train = int(n * ratios[0])
    n_val = int(n * ratios[1])
    splits = {
        "train": names[:n_train],
        "val": names[n_train:n_train + n_val],
        "test": names[n_train + n_val:],
    }
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for split, items in splits.items():
        with open(out_dir / f"{split}.txt", "w", encoding="utf-8") as fh:
            fh.write("\n".join(items) + "\n")


def kfold_split(
    names: Sequence[str], k: int = 7, fold: int = 0, seed: int = 2026
) -> Tuple[List[str], List[str]]:
    """Return (train_names, test_names) for one fold of K-fold CV."""

    names = list(names)
    if not 1 <= fold < k:
        raise ValueError(f"fold must be in [0, {k - 1}]")
    random.Random(seed).shuffle(names)
    chunks = np.array_split(np.array(names), k)
    test = list(chunks[fold])
    train = [n for i, chunk in enumerate(chunks) if i != fold for n in chunk]
    return train, test


__all__ = [
    "SonarTransform",
    "SonarSegDataset",
    "SyntheticSonarDataset",
    "write_split_lists",
    "kfold_split",
]
