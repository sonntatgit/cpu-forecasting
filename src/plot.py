"""Render the first five minutes of the five-second test forecast."""

import csv
from pathlib import Path

folder = Path(__file__).resolve().parents[1] / "results" / "5s"
with (folder / "test_predictions.csv").open() as source:
    rows = list(csv.DictReader(source))[:300]

svg = [
    '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 900 330">',
    '<rect width="900" height="330" rx="12" fill="#f7fafc"/>',
    '<g font-family="sans-serif" font-size="14" fill="#334155">',
    '<text x="24" y="30" font-weight="bold">CPU utilization · 5-second forecast</text>',
]
for level in range(0, 101, 25):
    y = 260 - 2 * level
    svg.append(f'<path d="M65 {y}H865" stroke="#d9e2ec"/>')
    svg.append(f'<text x="56" y="{y + 5}" text-anchor="end">{level}%</text>')
for minute in range(6):
    x = 65 + minute * 160
    svg.append(f'<text x="{x}" y="285" text-anchor="middle">{minute}</text>')
svg.append('<text x="390" y="314">Minutes into test predictions</text>')
for label, color, x in [("actual", "#475569", 660), ("LSTM", "#008478", 770)]:
    svg.append(
        f'<text x="{x}" y="30" fill="{color}" font-weight="bold">━ {label}</text>'
    )
    points = []
    for row in rows:
        elapsed = int(row["target_utc_ms"]) - int(rows[0]["target_utc_ms"])
        points.append(f"{65 + elapsed / 375:.1f},{260 - 2 * float(row[label]):.1f}")
    svg.append(
        f'<polyline points="{" ".join(points)}" fill="none" stroke="{color}" stroke-width="2"/>'
    )
(folder / "forecast.svg").write_text("\n".join(svg + ["</g></svg>"]) + "\n")
