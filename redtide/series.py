"""Numerical evidence branch: deterministic analysis of monitoring time series.

Images and text are not the only modalities in this domain — cell counts,
chlorophyll and nutrients arrive as time series. This module turns a CSV into
a structured observation (peak, trend, changepoint, threshold exceedance,
monthly means) so agents reason over measured numbers instead of inventing
them, and so the exact same numbers can be scored in evaluation.
"""
from __future__ import annotations

import csv
import math
from collections import defaultdict
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SERIES_DIR = ROOT / "data" / "real"


def _parse_date(text: str):
    text = (text or "").strip().replace("Z", "+00:00")
    for fmt in ("%Y-%m-%dT%H:%M:%S%z", "%Y-%m-%dT%H:%M:%S", "%Y-%m-%d %H:%M:%S",
                "%Y-%m-%d", "%Y/%m/%d"):
        try:
            return datetime.strptime(text, fmt)
        except ValueError:
            continue
    try:
        return datetime.fromisoformat(text)
    except ValueError:
        return None


def _to_float(text):
    try:
        value = float(str(text).strip())
        return None if math.isnan(value) else value
    except (TypeError, ValueError):
        return None


def resolve_path(path: str | Path) -> Path:
    """Resolve a series path, refusing anything outside data/real or the repo."""
    p = Path(path)
    if not p.is_absolute():
        p = ROOT / p
    p = p.resolve()
    allowed = (ROOT / "data").resolve()
    if allowed not in p.parents and p != allowed:
        raise ValueError(f"series path must stay under {allowed}")
    if not p.exists():
        raise FileNotFoundError(str(p))
    return p


def analyze_series(path: str | Path, value_column: str | None = None,
                   threshold: float | None = None) -> dict:
    """Analyse one numeric column of a CSV and return a JSON-safe observation."""
    p = resolve_path(path)
    with open(p, encoding="utf-8-sig", newline="") as fh:
        reader = csv.DictReader(fh)
        rows = list(reader)
    if not rows:
        raise ValueError(f"empty series: {p.name}")

    columns = list(rows[0].keys())
    date_col = columns[0]
    numeric_cols = []
    for col in columns[1:]:
        vals = [_to_float(r.get(col)) for r in rows]
        if sum(v is not None for v in vals) >= max(3, len(rows) // 4):
            numeric_cols.append(col)
    if value_column:
        if value_column not in columns:
            raise ValueError(f"column {value_column!r} not in {columns}")
        value_col = value_column
    elif numeric_cols:
        value_col = numeric_cols[0]
    else:
        raise ValueError("no numeric column found")

    points = []
    row_by_date = {}
    for row in rows:
        dt = _parse_date(row.get(date_col, ""))
        val = _to_float(row.get(value_col))
        if dt is not None and val is not None:
            points.append((dt, val))
            row_by_date.setdefault(dt, row)
    if len(points) < 3:
        raise ValueError(f"not enough numeric points in {value_col}")
    points.sort(key=lambda x: x[0])

    dates = [d for d, _ in points]
    values = [v for _, v in points]
    n = len(values)
    mean = sum(values) / n
    variance = sum((v - mean) ** 2 for v in values) / n
    std = math.sqrt(variance)
    peak_idx = max(range(n), key=lambda i: values[i])
    trough_idx = min(range(n), key=lambda i: values[i])

    # What the file actually measured, and the values on the peak day. With
    # these an agent can name the measured groups that co-occurred instead of
    # guessing at taxa the file never counted.
    columns = [{"name": c, "unit": _unit_hint(rows[0].get(c, ""))} for c in numeric_cols]
    peak_row = row_by_date[dates[peak_idx]]
    peak_day_values = {c: round(v, 3) for c in numeric_cols
                       if (v := _to_float(peak_row.get(c))) is not None}

    # least-squares slope in value units per day
    t0 = dates[0]
    days = [(d - t0).total_seconds() / 86400 for d in dates]
    mean_t = sum(days) / n
    denom = sum((t - mean_t) ** 2 for t in days) or 1.0
    slope = sum((t - mean_t) * (v - mean) for t, v in zip(days, values)) / denom
    total_change = slope * (days[-1] - days[0])

    # Mann-Kendall tau (scipy when available, otherwise a sign-count approximation)
    tau = None
    try:
        from scipy.stats import kendalltau
        tau = round(float(kendalltau(values, list(range(n))).statistic), 3)
    except Exception:
        concordant = discordant = 0
        for i in range(n):
            for j in range(i + 1, n):
                if values[j] > values[i]:
                    concordant += 1
                elif values[j] < values[i]:
                    discordant += 1
        total = concordant + discordant
        tau = round((concordant - discordant) / total, 3) if total else 0.0

    # single changepoint: split maximizing normalised mean shift
    best = None
    for i in range(max(2, int(n * 0.15)), min(n - 2, int(n * 0.85)) + 1):
        left, right = values[:i], values[i:]
        lm, rm = sum(left) / len(left), sum(right) / len(right)
        pooled = math.sqrt((variance or 1e-9))
        score = abs(rm - lm) / pooled
        if best is None or score > best[0]:
            best = (score, i, lm, rm)
    cp = None
    if best:
        score, i, lm, rm = best
        cp = {"date": dates[i].strftime("%Y-%m-%d"), "score": round(score, 2),
              "mean_before": round(lm, 3), "mean_after": round(rm, 3),
              "direction": "up" if rm > lm else "down"}

    monthly: dict[str, list[float]] = defaultdict(list)
    for d, v in points:
        monthly[d.strftime("%Y-%m")].append(v)
    monthly_means = {k: round(sum(v) / len(v), 3) for k, v in sorted(monthly.items())}

    # Kendall's tau is robust to the single bloom peak that dominates the
    # least-squares slope, so it decides the reported direction when strong.
    if tau is not None and abs(tau) >= 0.05:
        direction = "up" if tau > 0 else "down"
    else:
        direction = "up" if slope > 0 else ("down" if slope < 0 else "flat")
    observation = {
        "modality": "timeseries",
        "file": p.relative_to(ROOT).as_posix() if ROOT in p.parents else p.name,
        "value_column": value_col,
        "unit_hint": _unit_hint(rows[0].get(value_col, "")),
        "n": n,
        "start": dates[0].strftime("%Y-%m-%d"),
        "end": dates[-1].strftime("%Y-%m-%d"),
        "mean": round(mean, 3),
        "std": round(std, 3),
        "min": {"date": dates[trough_idx].strftime("%Y-%m-%d"), "value": round(values[trough_idx], 3)},
        "max": {"date": dates[peak_idx].strftime("%Y-%m-%d"), "value": round(values[peak_idx], 3)},
        "columns": columns,
        "peak_day_values": peak_day_values,
        "trend": {"slope_per_day": round(slope, 5),
                  "total_change": round(total_change, 3),
                  "kendall_tau": tau,
                  "direction": direction},
        "changepoint": cp,
        "monthly_means": monthly_means,
    }
    if threshold is not None:
        exceed = [(d, v) for d, v in points if v >= threshold]
        observation["threshold"] = {
            "value": threshold,
            "exceed_count": len(exceed),
            "exceed_ratio": round(len(exceed) / n, 3),
            "first_exceed": exceed[0][0].strftime("%Y-%m-%d") if exceed else None,
            "peak_over_threshold": round(values[peak_idx] / threshold, 2) if threshold else None,
        }

    peak_part = f"{value_col} 在 {observation['max']['date']} 达到峰值 {observation['max']['value']}"
    trend_cn = {"up": "上升", "down": "下降", "flat": "基本持平"}[observation["trend"]["direction"]]
    cp_part = ""
    if cp:
        cp_part = (f"；约在 {cp['date']} 出现一次{'上升' if cp['direction'] == 'up' else '下降'}"
                   f"突变（均值 {cp['mean_before']} → {cp['mean_after']}）")
    others = [f"{c}={peak_day_values[c]:g}" for c in peak_day_values if c != value_col]
    others_part = f"；峰值当日其余实测值：{'、'.join(others)}" if others else ""
    observation["summary"] = (
        f"{p.name} 的 {value_col}（{n} 个有效点，{observation['start']} 至 {observation['end']}）："
        f"{peak_part}，整体呈{trend_cn}趋势（Kendall τ={tau}）{cp_part}{others_part}。"
    )
    observation["note"] = ("Deterministic computation from the CSV; units follow the source "
                           "dataset. Only the listed columns were measured — any group or "
                           "variable not among them is unknown, not zero.")
    return observation


def _unit_hint(header_value: str) -> str:
    text = str(header_value or "").strip()
    return "" if _to_float(text) is not None else text
