"""Historical replay of bundled station observations, not a live sensor feed."""
import argparse
import csv
import json
import math
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

def replay(path, column, threshold):
    observations = []
    with Path(path).open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            try:
                stamp = datetime.fromisoformat(row["time"].replace("Z", "+00:00"))
                value = float(row[column])
                if not math.isfinite(value):
                    continue
            except (ValueError, KeyError, TypeError):
                continue
            observations.append((stamp, value))
    for stamp, value in sorted(observations):
        yield {"mode": "historical_replay", "source": Path(path).name,
               "observed_at": stamp.isoformat(), "available_at": None,
               "variable": column, "value": value,
               "event": "illustrative_threshold_trigger" if value >= threshold else "observation",
               "threshold": threshold, "forecast_eligible": False}

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--csv", default=ROOT / "data/real/sccoos_scripps_2023_2024.csv")
    p.add_argument("--column", default="Avg_Chloro")
    p.add_argument("--threshold", type=float, required=True)
    args = p.parse_args()
    for event in replay(args.csv, args.column, args.threshold):
        print(json.dumps(event, ensure_ascii=False))
