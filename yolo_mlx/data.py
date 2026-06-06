from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from random import shuffle

import numpy as np
from PIL import Image


IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


@dataclass(frozen=True)
class DetectionSample:
    image_path: Path
    label_path: Path


class YoloDataset:
    def __init__(self, root: str | Path, split: str = "train2017", image_size: int = 224):
        self.root = Path(root)
        self.split = split
        self.image_size = image_size
        image_dir = self.root / "images" / split
        label_dir = self.root / "labels" / split
        if not image_dir.exists():
            raise FileNotFoundError(f"Missing image directory: {image_dir}")
        if not label_dir.exists():
            raise FileNotFoundError(f"Missing label directory: {label_dir}")

        self.samples = []
        for image_path in sorted(image_dir.iterdir()):
            if image_path.suffix.lower() not in IMAGE_SUFFIXES:
                continue
            self.samples.append(DetectionSample(image_path, label_dir / f"{image_path.stem}.txt"))

        if not self.samples:
            raise RuntimeError(f"No images found in {image_dir}")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> tuple[np.ndarray, np.ndarray]:
        sample = self.samples[index]
        image = Image.open(sample.image_path).convert("RGB")
        image = image.resize((self.image_size, self.image_size), Image.BILINEAR)
        image_array = np.asarray(image, dtype=np.float32) / 255.0
        labels = read_yolo_labels(sample.label_path)
        return image_array, labels


def read_yolo_labels(path: Path) -> np.ndarray:
    if not path.exists():
        return np.zeros((0, 5), dtype=np.float32)

    rows = []
    for line in path.read_text().splitlines():
        parts = line.strip().split()
        if len(parts) != 5:
            continue
        rows.append([float(value) for value in parts])
    if not rows:
        return np.zeros((0, 5), dtype=np.float32)
    return np.asarray(rows, dtype=np.float32)


def make_target(labels: np.ndarray, grid_size: int, num_classes: int) -> np.ndarray:
    target = np.zeros((grid_size, grid_size, 5 + num_classes), dtype=np.float32)
    for class_id, x, y, w, h in labels:
        class_index = int(class_id)
        if class_index < 0 or class_index >= num_classes:
            continue
        col = min(int(x * grid_size), grid_size - 1)
        row = min(int(y * grid_size), grid_size - 1)

        target[row, col, 0:4] = [x * grid_size - col, y * grid_size - row, w, h]
        target[row, col, 4] = 1.0
        target[row, col, 5 + class_index] = 1.0
    return target


def batches(
    dataset: YoloDataset,
    batch_size: int,
    grid_size: int,
    num_classes: int,
    *,
    shuffle_samples: bool = True,
):
    indices = list(range(len(dataset)))
    if shuffle_samples:
        shuffle(indices)

    for start in range(0, len(indices), batch_size):
        batch_indices = indices[start : start + batch_size]
        images = []
        targets = []
        for index in batch_indices:
            image, labels = dataset[index]
            images.append(image)
            targets.append(make_target(labels, grid_size, num_classes))
        yield np.stack(images), np.stack(targets)

