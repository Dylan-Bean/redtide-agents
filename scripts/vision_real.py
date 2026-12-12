"""Small, reproducible, single-class real-microscopy transfer pilot."""
import argparse
import hashlib
import io
import json
import math
import shutil
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "runs/real_microscopy"
OUT = BASE / "artifact"
REPO = "bloombio/phytoplankton-microscopy"
REV = "37d4c9ae30ba698c8edca4825409daa23586bd4b"
SOURCE = "Fiifi Baidoo & Phyllis Amamoo (2026), DOI 10.57967/hf/9967, CC BY 4.0"


def sample(files):
    """Spread the pilot across the source's ordered shards."""
    plan = []
    for split, prefix, count in [('train','train',5), ('val','val',1), ('test','test',2)]:
        choices = sorted(f for f in files if f.startswith("detection/" + prefix)
                         and f.endswith(".parquet"))
        if len(choices) < count:
            raise ValueError(f"{prefix} shards unavailable: {choices[:6]}")
        for i in range(count):
            plan.append((split, choices[int((i + .5) * len(choices) / count)]))
    return plan


def box(values):
    if len(values) != 4 or not all(math.isfinite(v) and 0 <= v <= 1 for v in values):
        raise ValueError("Expected normalized YOLO xywh")
    x, y, w, h = values
    x1, x2 = max(0, x-w/2), min(1, x+w/2)
    y1, y2 = max(0, y-h/2), min(1, y+h/2)
    if x1 >= x2 or y1 >= y2:
        raise ValueError("Degenerate box")
    return [(x1+x2)/2, (y1+y2)/2, x2-x1, y2-y1]


def save(name, obj):
    (OUT / name).write_text(json.dumps(obj, indent=2, allow_nan=False), encoding="utf8")


def prepare():
    import pyarrow.parquet as pq
    from huggingface_hub import HfApi, hf_hub_download
    from PIL import Image
    OUT.mkdir(parents=True, exist_ok=True)
    plan = sample(HfApi().list_repo_files(REPO, repo_type="dataset", revision=REV))
    print(SOURCE, plan)

    def download(pair):
        return hf_hub_download(REPO, pair[1], repo_type="dataset", revision=REV)

    used, sources, rows = set(), set(), []
    counts = dict(train=0, val=0, test=0)
    with ThreadPoolExecutor(max_workers=3) as pool:
        for (split, shard), path in zip(plan, pool.map(download, plan)):
            for folder in ["images", "labels"]:
                (BASE / folder / split).mkdir(parents=True, exist_ok=True)
            for batch in pq.ParquetFile(path).iter_batches(batch_size=4):
                for idx, item in enumerate(batch.to_pylist()):
                    ref = item.get("source_file")
                    with Image.open(io.BytesIO(item["image"]["bytes"])) as raw:
                        image = raw.convert("RGB")
                    digest = hashlib.sha256(image.tobytes()).hexdigest()
                    if digest in used or (ref and ref in sources):
                        continue
                    coords = box(item["bbox"])
                    image.thumbnail((640,640))
                    image.save(BASE / "images" / split / (digest + ".jpg"), quality=96)
                    label = BASE / "labels" / split / (digest + ".txt")
                    label.write_text("0 " + " ".join(map(str, coords)) + "\n")
                    rows.append(dict(split=split, shard=shard, source=ref, pixel_sha256=digest,
                                     source_label=item["label"], bbox=coords))
                    used.add(digest)
                    sources.add(ref)
                    counts[split] += 1
    if min(counts.values()) < 4:
        raise RuntimeError(f"Insufficient unique images {counts}")
    for split, count in counts.items():
        if len(list((BASE/'images'/split).glob("*.jpg"))) != count:
            raise RuntimeError("Use a clean runs/real_microscopy directory")
    save("manifest.json", dict(source=SOURCE, repo=REPO, revision=REV, counts=counts, rows=rows))
    (BASE/"data.yaml").write_text(f"path: {BASE.as_posix()}\ntrain: images/train\n"
                                  "val: images/val\ntest: images/test\nnames: [algae-like]\n")
    print("Unique microscopy images:", counts)


def train(epochs):
    import ultralytics
    from ultralytics import YOLO
    initial = ROOT / "models/algae_yolo11n.pt"
    kwargs = dict(data=str(BASE/"data.yaml"), imgsz=320, device="cpu", workers=0, batch=8,
                  plots=False, verbose=False, project=str(BASE), exist_ok=True)
    model = YOLO(str(initial))
    model.train(**kwargs, epochs=epochs, freeze=10, seed=42, optimizer="AdamW", lr0=.001,
                mosaic=.25, close_mosaic=2, warmup_epochs=1, name="transfer", amp=False)
    weights = BASE / "transfer/weights/best.pt"
    target = OUT / "real_microscopy.pt"
    shutil.copy2(weights, target)
    report = dict(source=SOURCE, ultralytics=ultralytics.__version__, epochs=epochs,
                  split="held-out test", counts=json.loads((OUT/"manifest.json").read_text())["counts"])
    for name, path in [("synthetic", initial), ("transfer", target)]:
        metrics = YOLO(str(path)).val(**kwargs, name="test_" + name, split="test", single_cls=True)
        report[name] = dict(sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                            precision=float(metrics.box.mp), recall=float(metrics.box.mr),
                            map50=float(metrics.box.map50), map50_95=float(metrics.box.map))
        print(name, report[name])
        save("metrics.json", report)
    sys.path.insert(0, str(ROOT))
    from redtide.vision import analyze_image
    image = sorted((BASE/"images/test").glob("*.jpg"))[0]
    result = analyze_image(image, weights=target)
    assert result["method"] == "yolo"
    save("observation.json", result)
    print("Runtime integration:", result["method"], result["weights"], "count", result["count"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["prepare","train"])
    parser.add_argument("--epochs", type=int, default=12)
    args = parser.parse_args()
    if args.mode == "prepare":
        prepare()
    else:
        train(args.epochs)
