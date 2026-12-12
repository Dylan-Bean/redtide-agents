"""Visual evidence branch (multimodal input).

Two backends, selected automatically:
  1. YOLO detector if a weights file exists (default: models/algae_yolo11n.pt),
     trained on synthetic microscopy-like images as a teaching detector;
  2. classical OpenCV segmentation fallback (green/dark blob counting) so the
     demo still produces visual evidence with no weights.

Output is a structured observation that the multi-agent graph puts into state;
the ecological expert must use it and the audit agent checks cross-modal
consistency (image species/density vs text evidence).
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
REAL_WEIGHTS = ROOT / "models" / "real_microscopy.pt"
DEFAULT_WEIGHTS = REAL_WEIGHTS if REAL_WEIGHTS.is_file() else ROOT / "models" / "algae_yolo11n.pt"

_model = None
_model_path = None


def _load_yolo(weights: Path):
    global _model, _model_path
    if _model is not None and _model_path == str(weights):
        return _model
    from ultralytics import YOLO
    _model = YOLO(str(weights))
    _model_path = str(weights)
    return _model


def _quality(img: np.ndarray) -> dict:
    import cv2
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    blur = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    return {"blur_score": round(blur, 1),
            "brightness": round(float(gray.mean()), 1),
            "sharp_enough": bool(blur > 30)}


def _classical_count(img: np.ndarray) -> list[dict]:
    """Detect green/dark blobs; robust enough for teaching microscopy images."""
    import cv2
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    # green-ish or dark objects on a light background
    mask_green = cv2.inRange(hsv, (35, 40, 20), (95, 255, 255))
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    _, mask_dark = cv2.threshold(gray, 90, 255, cv2.THRESH_BINARY_INV)
    mask = cv2.bitwise_or(mask_green, mask_dark)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    h, w = gray.shape
    min_area = max(12, int(h * w * 0.00005))
    dets = []
    for c in contours:
        area = cv2.contourArea(c)
        if area < min_area:
            continue
        x, y, bw, bh = cv2.boundingRect(c)
        dets.append({"bbox": [int(x), int(y), int(x + bw), int(y + bh)],
                     "confidence": 0.6, "class": "algae-like", "area_px": float(area)})
    return dets


def _yolo_count(img: np.ndarray, weights: Path, conf: float) -> list[dict]:
    res = _load_yolo(weights)(img, conf=conf, verbose=False)[0]
    names = res.names
    dets = []
    for box in res.boxes:
        x1, y1, x2, y2 = [float(v) for v in box.xyxy[0].tolist()]
        cls = int(box.cls[0]) if box.cls is not None else -1
        dets.append({"bbox": [round(x1), round(y1), round(x2), round(y2)],
                     "confidence": round(float(box.conf[0]), 3),
                     "class": names.get(cls, str(cls)),
                     "area_px": round((x2 - x1) * (y2 - y1), 1)})
    return dets


def analyze_image(path: str | Path, weights: str | Path | None = None,
                  conf: float = 0.25) -> dict:
    """Return a structured visual observation (JSON-serialisable)."""
    import cv2
    path = Path(path)
    img = cv2.imread(str(path))
    if img is None:
        raise ValueError(f"cannot read image: {path}")
    h, w = img.shape[:2]
    weights = Path(weights or os.getenv("YOLO_WEIGHTS", "")) if (weights or os.getenv("YOLO_WEIGHTS")) else DEFAULT_WEIGHTS
    method = "yolo"
    if weights.exists():
        dets = _yolo_count(img, weights, conf)
        weights_name = weights.name
    else:
        dets = _classical_count(img)
        method = "opencv-blob"
        weights_name = ""
    area_total = float(h * w)
    coverage = min(1.0, sum(d.get("area_px", 0) for d in dets) / area_total) if area_total else 0.0
    q = _quality(img)
    # relative density: objects per 100k px (no physical scale without metadata)
    density = len(dets) / (area_total / 100_000) if area_total else 0.0
    uncertainty = 0.25 if method == "yolo" else 0.5
    if not q["sharp_enough"]:
        uncertainty = min(0.9, uncertainty + 0.2)
    species = sorted({d["class"] for d in dets if d.get("class") not in ("algae-like", "cell")})
    return {
        "modality": "image",
        "file": path.name,
        "width": w, "height": h,
        "method": method,
        "weights": weights_name,
        "count": len(dets),
        "density_per_100k_px": round(density, 2),
        "coverage": round(coverage, 4),
        "species_candidates": species,
        "quality": q,
        "uncertainty": round(uncertainty, 2),
        "summary": (f"图像（{method}）检测到 {len(dets)} 个藻类样目标，"
                    f"覆盖度 {coverage:.2%}，密度 {density:.1f}/10万像素；"
                    f"清晰度{'合格' if q['sharp_enough'] else '偏低'}"
                    f"（Laplacian 方差 {q['blur_score']}），不确定度 {uncertainty:.2f}。"),
        "note": "教学用视觉证据；物理密度需配合视野面积/放大倍率标定。",
        "detections": dets[:50],
    }


def annotate(path: str | Path, observation: dict) -> np.ndarray:
    """Draw detection boxes, return RGB array for Streamlit."""
    import cv2
    img = cv2.imread(str(path))
    for d in observation.get("detections", []):
        x1, y1, x2, y2 = d["bbox"]
        cv2.rectangle(img, (x1, y1), (x2, y2), (0, 200, 0), 2)
        cv2.putText(img, f"{d.get('class','')} {d.get('confidence',0):.2f}",
                    (x1, max(10, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 200, 0), 1)
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
