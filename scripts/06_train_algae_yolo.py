"""Train a tiny YOLO detector on synthetic microscopy-like algae images.

Purpose: give the demo a real, runnable visual branch without needing a
licensed plankton dataset. The detector is explicitly a *teaching* model;
replace data/ with real annotated images for scientific use.

Output: models/algae_yolo11n.pt
Run: py scripts/06_train_algae_yolo.py
"""
from __future__ import annotations

import random
import argparse
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "algae_synth"
MODELS = ROOT / "models"
BASE_WEIGHTS = "yolo11n.pt"

random.seed(42)
np.random.seed(42)


def make_image(path: Path, label_path: Path, n_cells: int):
    h = w = 640
    img = np.full((h, w, 3), 238, dtype=np.uint8)
    noise = np.random.normal(0, 6, (h, w, 3)).astype(np.int16)
    img = np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)
    labels = []
    for _ in range(n_cells):
        cx, cy = random.randint(25, w - 25), random.randint(25, h - 25)
        ra, rb = random.randint(3, 12), random.randint(3, 12)
        angle = random.randint(0, 180)
        color = random.choice([(60, 140, 60), (40, 110, 40), (80, 120, 40),
                               (70, 100, 90), (90, 150, 70)])
        cv2.ellipse(img, (cx, cy), (ra, rb), angle, 0, 360, color, -1)
        # subtle inner texture
        cv2.ellipse(img, (cx, cy), (max(1, ra // 2), max(1, rb // 2)),
                    angle, 0, 360, tuple(int(c * 0.75) for c in color), -1)
        x1, x2 = max(0, cx - ra), min(w - 1, cx + ra)
        y1, y2 = max(0, cy - rb), min(h - 1, cy + rb)
        labels.append(f"0 {((x1+x2)/2)/w:.6f} {((y1+y2)/2)/h:.6f} "
                      f"{(x2-x1)/w:.6f} {(y2-y1)/h:.6f}")
    if random.random() < 0.5:
        img = cv2.GaussianBlur(img, (3, 3), 0)
    cv2.imwrite(str(path), img)
    label_path.write_text("\n".join(labels), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", default=BASE_WEIGHTS)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--epochs", type=int, default=30)
    args = parser.parse_args()
    for split, n in (("train", 180), ("val", 40)):
        img_dir = DATA / "images" / split
        lbl_dir = DATA / "labels" / split
        img_dir.mkdir(parents=True, exist_ok=True)
        lbl_dir.mkdir(parents=True, exist_ok=True)
        for i in range(n):
            make_image(img_dir / f"{split}_{i:03d}.jpg", lbl_dir / f"{split}_{i:03d}.txt",
                       random.randint(6, 28))
    (DATA / "data.yaml").write_text(
        f"path: {DATA.as_posix()}\ntrain: images/train\nval: images/val\n"
        "names:\n  0: algae\n", encoding="utf-8")

    from ultralytics import YOLO
    MODELS.mkdir(exist_ok=True)
    model = YOLO(args.weights)
    model.train(data=str(DATA / "data.yaml"), epochs=args.epochs, imgsz=640, batch=8,
                device=args.device, workers=0, project=str(ROOT / "runs"), name="algae_synth",
                exist_ok=True, verbose=False)
    best = ROOT / "runs" / "algae_synth" / "weights" / "best.pt"
    target = MODELS / "algae_yolo11n.pt"
    target.write_bytes(best.read_bytes())
    print("saved:", target)


if __name__ == "__main__":
    main()
