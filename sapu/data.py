"""Dataset loading with MNIST and deterministic synthetic fallback."""

from __future__ import annotations

import random
from typing import Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset
from torchvision import datasets, transforms


def set_seed(seed: int) -> None:
    """Set global random seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _generate_synthetic_digits(
    n_train: int = 6000,
    n_test: int = 1000,
    seed: int = 1234,
) -> Tuple[TensorDataset, TensorDataset]:
    """Generate synthetic 28x28 10-class digit-like images with numpy."""
    rng = np.random.default_rng(seed)
    templates = np.zeros((10, 28, 28), dtype=np.float32)
    for c in range(10):
        # Create distinct geometric bar/ring/diagonal patterns per class
        img = np.zeros((28, 28), dtype=np.float32)
        cx, cy = 14 + (c % 3 - 1) * 3, 14 + (c // 3 - 1) * 3
        rr, cc = np.ogrid[:28, :28]
        if c % 2 == 0:
            mask = ((rr - cy) ** 2 + (cc - cx) ** 2) <= (5 + c % 4) ** 2
            inner = ((rr - cy) ** 2 + (cc - cx) ** 2) <= (2 + c % 3) ** 2
            img[mask & ~inner] = 1.0
        else:
            angle = (c * np.pi) / 5.0
            proj = (rr - 14) * np.cos(angle) + (cc - 14) * np.sin(angle)
            img[np.abs(proj) < 2.5] = 1.0
            img[4 + c : 8 + c, 6:22] = 0.8
        templates[c] = img

    def make_split(n: int) -> TensorDataset:
        y = rng.integers(0, 10, size=n)
        x = np.empty((n, 1, 28, 28), dtype=np.float32)
        for i in range(n):
            shift_r = int(rng.integers(-2, 3))
            shift_c = int(rng.integers(-2, 3))
            base = np.roll(templates[y[i]], shift=(shift_r, shift_c), axis=(0, 1))
            noise = rng.normal(0.0, 0.25, size=(28, 28)).astype(np.float32)
            x[i, 0] = (base + noise - 0.1307) / 0.3081
        return TensorDataset(torch.from_numpy(x), torch.from_numpy(y).long())

    return make_split(n_train), make_split(n_test)


def get_dataloaders(
    data_dir: str = "data",
    batch_size: int = 128,
    test_batch_size: int = 128,
    seed: int = 1234,
) -> Tuple[DataLoader, DataLoader, bool]:
    """Load MNIST train/test DataLoaders, falling back to synthetic data on error.

    Returns:
        (train_loader, test_loader, is_synthetic)
    """
    transform = transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize((0.1307,), (0.3081,)),
        ]
    )
    is_synthetic = False
    try:
        train_ds = datasets.MNIST(
            root=data_dir, train=True, download=True, transform=transform
        )
        test_ds = datasets.MNIST(
            root=data_dir, train=False, download=True, transform=transform
        )
    except Exception as exc:
        print(
            f"WARNING: MNIST download/load failed ({exc}). "
            "Falling back to synthetic 28x28 digit-like dataset."
        )
        train_ds, test_ds = _generate_synthetic_digits(seed=seed)
        is_synthetic = True

    generator = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True, generator=generator
    )
    test_loader = DataLoader(test_ds, batch_size=test_batch_size, shuffle=False)
    return train_loader, test_loader, is_synthetic
