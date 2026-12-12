"""Fixed-station input and causal anomaly screening. No network side effects."""
import hashlib
import json
import math
import re
import sqlite3
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path
from statistics import median


# Canonical unit, accepted units with multiplicative conversion.
UNITS = {
    "chlorophyll_a": ("mg/m3", {"mg/m3": 1, "µg/L": 1, "ug/L": 1, "mg/L": 1000}),
    "temperature": ("degC", {"degC": 1, "°C": 1}),
    "dissolved_oxygen": ("mg/L", {"mg/L": 1, "ug/L": .001}),
    "turbidity": ("NTU", {"NTU": 1}),
    "ph": ("pH", {"pH": 1}),
}


def utc(stamp):
    if not isinstance(stamp, str):
        raise ValueError("timestamp required")
    parsed = datetime.fromisoformat(stamp.replace("Z", "+00:00"))
    if parsed.utcoffset() is None:
        raise ValueError("timestamp must specify UTC or an offset")
    return parsed.astimezone(timezone.utc).isoformat(timespec="microseconds")


def number(value):
    if type(value) not in (int, float) or not math.isfinite(value):
        raise ValueError("expected a finite numeric value")
    return float(value)


def normalize(packet):
    if not isinstance(packet, dict):
        raise ValueError("one object expected")
    station, mode = packet["station"], packet["mode"]
    if not isinstance(station, str) or not re.fullmatch(r"[A-Za-z0-9_.-]{1,64}", station):
        raise ValueError("invalid station identifier")
    if mode not in ("sensor", "historical_replay", "synthetic"):
        raise ValueError("invalid mode")
    lat, lon = number(packet["latitude"]), number(packet["longitude"])
    if packet.get("crs", "EPSG:4326") != "EPSG:4326" or abs(lat) > 90 or abs(lon) > 180:
        raise ValueError("expected WGS84 coordinates in decimal degrees")
    observed = utc(packet["observed_at"])
    available = utc(packet["available_at"]) if packet.get("available_at") is not None else None
    if available and available < observed:
        raise ValueError("available_at precedes observation")
    key = packet["variable"]
    unit, factors = UNITS[key]
    value = number(number(packet["value"]) * factors[packet["unit"]])
    if (key != "temperature" and value < 0) or (key == "ph" and value > 14):
        raise ValueError("invalid measurement")
    return dict(station=station, mode=mode, observed_at=observed, available_at=available,
                latitude=lat, longitude=lon, crs="EPSG:4326", variable=key, value=value,
                unit=unit, forecast_eligible=False)


def screen(prior, value):
    """One-sided time window, two-sided residual. Threshold is illustrative."""
    if len(prior) < 8:
        return {"status": "warming_up", "n": len(prior), "anomaly": None}
    center = median(prior)
    mad = median(abs(x-center) for x in prior)
    # With a constant series a robust z-score is undefined.
    score = (value-center)/(1.4826*mad) if mad else None
    return {"status": "scored" if mad else "constant_baseline", "n": len(prior),
            "median": center, "mad": mad, "robust_z": score,
            "anomaly": abs(score) >= 3.5 if mad else value != center}


class Gateway:
    def __init__(self, database, image_dir=None, weights=None):
        self.database = Path(database)
        self.database.parent.mkdir(parents=True, exist_ok=True)
        self.image_dir = Path(image_dir).resolve() if image_dir else None
        self.weights = weights
        with closing(sqlite3.connect(self.database)) as db:
            db.execute("""CREATE TABLE IF NOT EXISTS readings (
                stream TEXT, stamp TEXT, fingerprint TEXT, result TEXT,
                PRIMARY KEY (stream,stamp))""")

    def ingest(self, packet):
        data = normalize(packet)
        frame = packet.get("frame")
        path = None
        if frame is not None:
            if not self.image_dir or not re.fullmatch(r"[A-Za-z0-9_-]+\.(jpg|jpeg|png)", frame, re.I):
                raise ValueError("frame must be a local camera filename")
            path = (self.image_dir/frame).resolve(strict=True)
            if path.parent != self.image_dir or path.stat().st_size > 12_000_000:
                raise ValueError("invalid frame")
            data["frame_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
        fingerprint = hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()
        stream = json.dumps([data[k] for k in ("mode","station","latitude","longitude","variable")])
        stamp = data["observed_at"]
        with closing(sqlite3.connect(self.database)) as db, db:
            db.execute("BEGIN IMMEDIATE")
            old = db.execute("SELECT fingerprint,result FROM readings WHERE stream=? AND stamp=?",
                             (stream, stamp)).fetchone()
            if old:
                if old[0] != fingerprint:
                    raise ValueError("conflicting observation at the same timestamp")
                return {**json.loads(old[1]), "duplicate": True}
            rows = db.execute("""SELECT stamp,result FROM readings WHERE stream=?
                                 ORDER BY stamp DESC LIMIT 32""", (stream,)).fetchall()
            if rows and rows[0][0] > stamp:
                raise ValueError("out-of-order observation; replay in timestamp order")
            previous = [json.loads(row[1]) for row in rows]
            temporal = screen([item["measurement"]["value"] for item in previous], data["value"])
            image = None
            if path:
                from .vision import analyze_image
                image = analyze_image(path, weights=self.weights)
                image.pop("detections", None)
                image["frame_sha256"] = data["frame_sha256"]
                peers = [item["image"] for item in previous if item["image"]
                         and item["image"]["method"] == image["method"]
                         and item["image"]["weights"] == image["weights"]
                         and item["image"]["quality"]["sharp_enough"]]
                image["screen"] = (screen([x["density_per_100k_px"] for x in peers],
                                          image["density_per_100k_px"])
                                   if image["quality"]["sharp_enough"] else
                                   {"status": "blurred", "anomaly": None})
            alarms = [temporal["anomaly"], image["screen"]["anomaly"] if image else None]
            result = dict(measurement=data, temporal=temporal, image=image,
                          flagged=any(alarms), duplicate=False, model="rolling_median_mad_32")
            db.execute("INSERT INTO readings VALUES(?,?,?,?)",
                       (stream, stamp, fingerprint, json.dumps(result, allow_nan=False)))
            return result


def diagnose(result, kb):
    """Explicit action. A flag is not a confirmed HAB event or a forecast."""
    from .workflow import run
    m = result["measurement"]
    obs = {**m, "modality":"timeseries", "columns":[m["variable"]],
           "value_column":m["variable"], "screen":result["temporal"],
           "summary":f'{m["mode"]} {m["station"]} {m["observed_at"]}: '
                     f'{m["variable"]}={m["value"]} {m["unit"]}. No attached CSV.'}
    return run("解释该站点的观测及异常筛查结果。区分模拟、回放与实测，列出证据缺口。"
               "图像目标密度不能证明毒性或物种。没有 CSV，不要尝试读取文件。",
               kb, task_scope="observation", timeseries_observations=[obs],
               image_observations=[result["image"]] if result["image"] else [], tag="sensor")
