from __future__ import annotations

import argparse
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from mlx.utils import tree_flatten
from tqdm import tqdm

from yolo_mlx.config import COCO80_NAMES
from yolo_mlx.data import YoloDataset, batches
from yolo_mlx.model import TinyYolo, detection_loss


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a tiny YOLO-style detector with MLX.")
    parser.add_argument("--data-root", default="data/coco128", help="Dataset root containing images/ and labels/.")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--checkpoint-dir", default="checkpoints")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    num_classes = len(COCO80_NAMES)
    grid_size = args.image_size // 32

    dataset = YoloDataset(args.data_root, split="train2017", image_size=args.image_size)
    model = TinyYolo(num_classes=num_classes)
    optimizer = optim.Adam(learning_rate=args.lr)

    def loss_fn(model, images, targets):
        return detection_loss(model(images), targets)

    loss_and_grad = nn.value_and_grad(model, loss_fn)
    checkpoint_dir = Path(args.checkpoint_dir)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, args.epochs + 1):
        model.train()
        epoch_loss = 0.0
        steps = 0
        progress = tqdm(
            batches(dataset, args.batch_size, grid_size, num_classes),
            total=(len(dataset) + args.batch_size - 1) // args.batch_size,
            desc=f"epoch {epoch}/{args.epochs}",
        )
        for image_np, target_np in progress:
            images = mx.array(image_np)
            targets = mx.array(target_np)
            loss, grads = loss_and_grad(model, images, targets)
            optimizer.update(model, grads)
            mx.eval(model.parameters(), optimizer.state)

            loss_value = float(loss.item())
            epoch_loss += loss_value
            steps += 1
            progress.set_postfix(loss=f"{loss_value:.4f}")

        avg_loss = epoch_loss / max(steps, 1)
        print(f"epoch={epoch} avg_loss={avg_loss:.4f}")
        flat_params = dict(tree_flatten(model.parameters()))
        mx.save_safetensors(str(checkpoint_dir / f"tiny-yolo-epoch-{epoch}.safetensors"), flat_params)


if __name__ == "__main__":
    main()
