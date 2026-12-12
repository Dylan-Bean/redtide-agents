"""Validate existing teaching weights on a fresh, deterministic synthetic split."""
import argparse
import hashlib
import random
import runpy
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", type=Path, default=ROOT / "models/algae_yolo11n.pt")
    args = parser.parse_args()
    if not args.weights.is_file():
        parser.error("Provide existing algae weights")
    make = runpy.run_path(str(ROOT / "scripts/06_train_algae_yolo.py"))["make_image"]
    random.seed(20261212)
    np.random.seed(20261212)
    base = ROOT / "runs" / "synth_eval_20261212"
    for subdir in ["images", "labels"]:
        (base / subdir / "val").mkdir(parents=True, exist_ok=True)
    for i in range(40):
        make(base / f"images/val/{i}.jpg", base / f"labels/val/{i}.txt", random.randint(6, 28))
    spec = base / "val.yaml"
    spec.write_text(f"path: {base.as_posix()}\ntrain: images/val\nval: images/val\nnames: [algae]\n", encoding="utf8")
    from ultralytics import YOLO
    print("Synthetic only; weights SHA256", hashlib.sha256(args.weights.read_bytes()).hexdigest())
    metrics = YOLO(args.weights).val(data=str(spec), workers=0, batch=4, device="cpu",
                                     plots=False, project=str(ROOT / "runs"), name="validation")
    print(metrics.results_dict)


if __name__ == "__main__":
    main()
