# YOLO MLX Demo

## Python virtual environment

The local virtual environment is in `.venv`.

Activate it with:

```bash
source .venv/bin/activate
```

Current Python version:

```text
Python 3.14.2
```

If MLX or object detection dependencies do not yet support Python 3.14, recreate the environment with Python 3.12.

Install the project dependencies:

```bash
pip install -e .
```

## Recommended dataset

Start with **COCO128**.

Why:

- It is small enough for quickly validating the MLX training pipeline.
- It uses the same 80 detection classes as COCO, so the task shape matches normal YOLO training.
- It is already available in YOLO-friendly form through Ultralytics examples.
- It avoids the long download and conversion cycle of full COCO while the model code is still being built.

Suggested path:

1. Use COCO128 for smoke tests and debugging.
2. Move to full COCO 2017 once loss, dataloader, augmentation, evaluation, and checkpointing are stable.
3. Use a custom dataset later if the target use case is domain-specific.

Download COCO128:

```bash
python -m scripts.download_coco128
```

The dataset is stored under `data/coco128` and is ignored by git.

## Train

Run a small smoke training job:

```bash
python -m yolo_mlx.train --epochs 1 --batch-size 4 --image-size 224
```

Checkpoints are written to `checkpoints/` and are ignored by git.

This demo intentionally starts with a compact YOLO-style model and a simple grid loss. It is meant to prove the MLX training loop, YOLO-format dataloader, COCO128 labels, and checkpointing path before growing into a larger detector.
