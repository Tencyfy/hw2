from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Tuple

import numpy as np
from PIL import Image
from scipy.io import loadmat
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms


@dataclass
class SplitIndices:
    train: np.ndarray
    val: np.ndarray
    test: np.ndarray


class OxfordFlowers102Dataset(Dataset):
    def __init__(
        self,
        root_dir: str | Path,
        image_indices: np.ndarray,
        labels_1based: np.ndarray,
        transform=None,
    ) -> None:
        self.root_dir = Path(root_dir)
        self.images_dir = self.root_dir / "102flowers" / "jpg"
        self.image_indices = image_indices.astype(np.int64)
        self.labels_1based = labels_1based.astype(np.int64)
        self.transform = transform

    def __len__(self) -> int:
        return len(self.image_indices)

    def __getitem__(self, idx: int):
        image_id = int(self.image_indices[idx])
        label_0based = int(self.labels_1based[image_id - 1] - 1)
        image_path = self.images_dir / f"image_{image_id:05d}.jpg"

        image = Image.open(image_path).convert("RGB")
        if self.transform is not None:
            image = self.transform(image)

        return image, label_0based


def load_split_indices(root_dir: str | Path) -> SplitIndices:
    root_dir = Path(root_dir)
    setid = loadmat(root_dir / "setid.mat")
    return SplitIndices(
        train=setid["trnid"].reshape(-1),
        val=setid["valid"].reshape(-1),
        test=setid["tstid"].reshape(-1),
    )


def load_labels(root_dir: str | Path) -> np.ndarray:
    root_dir = Path(root_dir)
    labels = loadmat(root_dir / "imagelabels.mat")["labels"].reshape(-1)
    return labels


def build_transforms(image_size: int = 224) -> Tuple[transforms.Compose, transforms.Compose]:
    train_tf = transforms.Compose(
        [
            transforms.RandomResizedCrop(image_size, scale=(0.6, 1.0)),
            transforms.RandomHorizontalFlip(),
            transforms.ColorJitter(0.2, 0.2, 0.2, 0.1),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )

    eval_tf = transforms.Compose(
        [
            transforms.Resize(int(image_size * 1.14)),
            transforms.CenterCrop(image_size),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )
    return train_tf, eval_tf


def build_dataloaders(
    root_dir: str | Path,
    image_size: int = 224,
    batch_size: int = 32,
    num_workers: int = 4,
) -> tuple[DataLoader, DataLoader, DataLoader]:
    splits = load_split_indices(root_dir)
    labels = load_labels(root_dir)
    train_tf, eval_tf = build_transforms(image_size=image_size)

    train_ds = OxfordFlowers102Dataset(root_dir, splits.train, labels, transform=train_tf)
    val_ds = OxfordFlowers102Dataset(root_dir, splits.val, labels, transform=eval_tf)
    test_ds = OxfordFlowers102Dataset(root_dir, splits.test, labels, transform=eval_tf)

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
    )

    return train_loader, val_loader, test_loader
