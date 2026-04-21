from __future__ import annotations

import json
import os
from dataclasses import dataclass
from typing import Iterator, Sequence

import numpy as np
from PIL import Image


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
Sample = tuple[str, int]


@dataclass
class DataSplit:
    class_names: list[str]
    train: list[Sample]
    val: list[Sample]
    test: list[Sample]


def resolve_counts(n: int, val_ratio: float, test_ratio: float) -> tuple[int, int, int]:
    n_test = max(1, int(round(n * test_ratio)))
    n_val = max(1, int(round(n * val_ratio)))

    if n_test + n_val >= n:
        n_test = max(1, int(n * test_ratio))
        n_val = max(1, int(n * val_ratio))
        if n_test + n_val >= n:
            n_val = max(1, n - n_test - 1)
        if n_test + n_val >= n:
            n_test = max(1, n - n_val - 1)

    n_train = n - n_val - n_test
    if n_train < 1:
        n_train = 1
        if n_val > 1:
            n_val -= 1
        elif n_test > 1:
            n_test -= 1

    return n_train, n_val, n_test


def list_classes(data_root: str) -> list[str]:
    class_names = [
        d
        for d in os.listdir(data_root)
        if os.path.isdir(os.path.join(data_root, d))
    ]
    class_names.sort()
    return class_names


def scan_dataset(data_root: str) -> tuple[list[str], list[Sample]]:
    class_names = list_classes(data_root)
    samples: list[Sample] = []

    for label, class_name in enumerate(class_names):
        class_dir = os.path.join(data_root, class_name)
        for file_name in sorted(os.listdir(class_dir)):
            _, ext = os.path.splitext(file_name)
            if ext.lower() not in IMAGE_EXTENSIONS:
                continue
            samples.append((os.path.join(class_dir, file_name), label))

    return class_names, samples


def stratified_split(
    class_names: Sequence[str],
    samples: Sequence[Sample],
    val_ratio: float,
    test_ratio: float,
    seed: int,
) -> DataSplit:
    if val_ratio <= 0 or test_ratio <= 0:
        raise ValueError("val_ratio and test_ratio must be positive")
    if val_ratio + test_ratio >= 1.0:
        raise ValueError("val_ratio + test_ratio must be < 1")

    rng = np.random.default_rng(seed)
    by_class: dict[int, list[str]] = {i: [] for i in range(len(class_names))}
    for path, label in samples:
        by_class[label].append(path)

    train: list[Sample] = []
    val: list[Sample] = []
    test: list[Sample] = []

    for label, paths in by_class.items():
        paths = list(paths)
        rng.shuffle(paths)
        n = len(paths)
        n_train, n_val, n_test = resolve_counts(n, val_ratio, test_ratio)

        train_paths = paths[:n_train]
        val_paths = paths[n_train : n_train + n_val]
        test_paths = paths[n_train + n_val :]

        train.extend((p, label) for p in train_paths)
        val.extend((p, label) for p in val_paths)
        test.extend((p, label) for p in test_paths)

    rng.shuffle(train)
    rng.shuffle(val)
    rng.shuffle(test)
    return DataSplit(class_names=list(class_names), train=train, val=val, test=test)


def save_split(split: DataSplit, out_path: str) -> None:
    payload = {
        "class_names": split.class_names,
        "train": split.train,
        "val": split.val,
        "test": split.test,
    }
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)


def load_split(split_path: str) -> DataSplit:
    with open(split_path, "r", encoding="utf-8") as f:
        payload = json.load(f)

    return DataSplit(
        class_names=list(payload["class_names"]),
        train=[(p, int(y)) for p, y in payload["train"]],
        val=[(p, int(y)) for p, y in payload["val"]],
        test=[(p, int(y)) for p, y in payload["test"]],
    )


def load_image(path: str, image_size: int) -> np.ndarray:
    img = Image.open(path).convert("RGB")
    if img.size != (image_size, image_size):
        img = img.resize((image_size, image_size), Image.BILINEAR)
    arr = np.asarray(img, dtype=np.float32) / 255.0
    return arr


def compute_channel_stats(
    samples: Sequence[Sample],
    image_size: int,
    seed: int,
    max_samples: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    if len(samples) == 0:
        raise ValueError("samples cannot be empty")

    rng = np.random.default_rng(seed)
    indices = np.arange(len(samples))
    if max_samples > 0 and max_samples < len(samples):
        indices = rng.choice(indices, size=max_samples, replace=False)

    pixel_sum = np.zeros(3, dtype=np.float64)
    pixel_sq_sum = np.zeros(3, dtype=np.float64)
    pixel_count = 0

    for idx in indices:
        path, label = samples[int(idx)]
        arr = load_image(path, image_size)
        flat = arr.reshape(-1, 3)
        pixel_sum += flat.sum(axis=0)
        pixel_sq_sum += (flat ** 2).sum(axis=0)
        pixel_count += flat.shape[0]

    mean = pixel_sum / pixel_count
    var = pixel_sq_sum / pixel_count - (mean ** 2)
    std = np.sqrt(np.clip(var, 1e-8, None))

    mean = mean.astype(np.float32).reshape(1, 1, 3)
    std = std.astype(np.float32).reshape(1, 1, 3)
    return mean, std


class BatchIterator:
    def __init__(
        self,
        samples: Sequence[Sample],
        batch_size: int,
        image_size: int,
        mean: np.ndarray,
        std: np.ndarray,
        flatten: bool,
        shuffle: bool,
        seed: int,
        return_paths: bool = False,
    ) -> None:
        self.samples = list(samples)
        self.batch_size = int(batch_size)
        self.image_size = int(image_size)
        self.mean = mean
        self.std = np.maximum(std, 1e-8)
        self.flatten = flatten
        self.shuffle = shuffle
        self.rng = np.random.default_rng(seed)
        self.return_paths = return_paths

    def __len__(self) -> int:
        n = len(self.samples)
        return (n + self.batch_size - 1) // self.batch_size

    def __iter__(self) -> Iterator[tuple[np.ndarray, np.ndarray] | tuple[np.ndarray, np.ndarray, list[str]]]:
        indices = np.arange(len(self.samples))
        if self.shuffle:
            self.rng.shuffle(indices)

        for start in range(0, len(indices), self.batch_size):
            batch_indices = indices[start : start + self.batch_size]
            images: list[np.ndarray] = []
            labels: list[int] = []
            paths: list[str] = []

            for idx in batch_indices:
                path, label = self.samples[int(idx)]
                arr = load_image(path, self.image_size)
                images.append(arr)
                labels.append(label)
                paths.append(path)

            x = np.stack(images, axis=0)
            x = (x - self.mean) / self.std
            if self.flatten:
                x = x.reshape(x.shape[0], -1)
            y = np.array(labels, dtype=np.int64)

            if self.return_paths:
                yield x.astype(np.float32), y, paths
            else:
                yield x.astype(np.float32), y
