"""Score forecasts in percentage points and review saved predictions without training."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

FIELDS = ("split", "model", "n", "mae_pp", "rmse_pp", "r2")


def score(actual, predicted):
    y = np.asarray(actual, dtype=float)
    p = np.asarray(predicted, dtype=float)
    if y.shape != p.shape or y.ndim != 1 or not len(y):
        raise ValueError("Expected two nonempty, aligned vectors")
    if not np.isfinite(y).all() or not np.isfinite(p).all():
        raise ValueError("Non-finite measurement or forecast")
    diff = p - y
    mae = np.abs(diff).mean()
    rmse = np.sqrt(np.mean(diff**2))
    r2 = 1 - rmse**2 / y.var() if y.var() > 0 else float("nan")
    return tuple(round(float(v), 6) for v in (mae, rmse, r2))


def evaluate(folder, split="test"):
    """Recompute metrics directly from the published prediction columns."""
    with (folder / f"{split}_predictions.csv").open(newline="") as stream:
        reader = csv.DictReader(stream)
        models = reader.fieldnames[2:]
        rows = list(reader)
    actual = [r["actual"] for r in rows]
    for model in models:
        metrics = score(actual, [r[model] for r in rows])
        yield dict(zip(FIELDS, (split, model, len(rows), *metrics)))


def save_results(folder, info, batches, predictions):
    folder.mkdir(parents=True, exist_ok=False)
    (folder / "run.json").write_text(json.dumps(info, indent=2) + "\n")
    with (folder / "metrics.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        writer.writeheader()
        for index, (split, batch) in enumerate(
            zip(("validation", "test"), batches, strict=True)
        ):
            with (folder / f"{split}_predictions.csv").open("w", newline="") as file:
                output = csv.writer(file)
                output.writerow(["target_utc_ms", "actual", *predictions])
                columns = [values[index] for values in predictions.values()]
                output.writerows(zip(batch["times"], batch["y"], *columns, strict=True))
            for row in evaluate(folder, split):
                writer.writerow(row)
                print(
                    f"{split:10} {row['model']:20} MAE {row['mae_pp']:6.2f} RMSE {row['rmse_pp']:6.2f} R² {row['r2']:7.3f}"
                )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--split", choices=["test", "validation"], default="test")
    for row in evaluate(**vars(parser.parse_args())):
        print(row)
