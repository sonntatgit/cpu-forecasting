"""Build continuous windows and fit input transformations on training rows only."""

import csv
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
FEATURES = (
    "cpu_pct",
    "cpu_mhz",
    "package_c",
    "ram_pct",
    "processes",
    "ctx_per_s",
    "read_Bps",
    "write_Bps",
    "rx_Bps",
    "tx_Bps",
    "load_1m",
)
HISTORY = 60


def read_splits(folder=ROOT / "data"):
    blocks = []
    keys = ("utc_ms", "session", *FEATURES)
    for name in ("train", "valid", "test"):
        with (folder / (name + ".csv")).open(newline="", encoding="utf-8-sig") as f:
            rows = csv.DictReader(f)
            block = np.array(
                [[float(r[k]) if r[k] else np.nan for k in keys] for r in rows]
            )
        if (
            not len(block)
            or not np.isfinite(block[:, :2]).all()
            or np.any(np.diff(block[:, 0]) <= 0)
        ):
            raise ValueError(f"Empty, invalid or unordered split: {name}")
        if blocks and block[0, 0] <= blocks[-1][-1, 0]:
            raise ValueError(f"Overlapping split: {name}")
        blocks.append(block)
    return blocks


def windows(rows, horizon):
    # A valid window includes the complete prediction gap, even though only the
    # target is read from the future. All indices below refer to one split.
    length = HISTORY + horizon
    if len(rows) < length:
        raise ValueError("Insufficient raw rows in split")
    dt = np.diff(rows[:, 0])
    bad = (np.diff(rows[:, 1]) != 0) | (dt < 750) | (dt > 1250)
    breaks = np.r_[0, np.cumsum(bad)]
    start = np.arange(len(rows) - length + 1)
    origin = start + HISTORY - 1
    target = origin + horizon
    valid = (
        (breaks[target] == breaks[start])
        & (np.abs(rows[target, 0] - rows[origin, 0] - horizon * 1000) <= 300)
        & np.isfinite(rows[target, 2])
    )
    if not valid.any():
        raise ValueError("No continuous windows in this split")
    return start[valid], origin[valid], target[valid]


def prepare(blocks, horizon):
    with np.errstate(invalid="ignore"):
        med = np.array(
            [
                np.median(x[np.isfinite(x)]) if np.isfinite(x).any() else 0
                for x in blocks[0][:, 2:].T
            ]
        )
    batches = []
    for rows in blocks:
        start, origin, target = windows(rows, horizon)
        data = np.where(np.isfinite(rows[:, 2:]), rows[:, 2:], med)
        data[:, 5:10] = np.log1p(np.maximum(data[:, 5:10], 0))
        # Tabular features are computed at the forecast origin.
        cols = [data[origin - lag] for lag in (0, 1, 4, 9, 29, 59)]
        for width in (5, 15, 60):
            hist = np.lib.stride_tricks.sliding_window_view(data, width, axis=0)[
                origin - width + 1
            ]
            cols.extend([hist.mean(axis=2), hist.std(axis=2)])
        if not batches:
            mu = data.mean(axis=0)
            scale = data.std(axis=0)
            scale[scale < 1e-6] = 1
        seq = ((data - mu) / scale).clip(-8, 8).astype("float32")
        batches.append(
            {
                "x": np.column_stack(cols),
                "y": rows[target, 2],
                "seq": seq,
                "starts": start,
                "times": rows[target, 0].astype("int64"),
                "last": data[origin, 0],
                "rolling": cols[6][:, 0],
            }
        )
    return batches
