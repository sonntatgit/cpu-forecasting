"""Summarise sample quality and compare short-term forecasts, without fitting."""
from datetime import datetime, timezone
import argparse
from pathlib import Path
import sqlite3
from math import sqrt
from statistics import mean

ROOT = Path(__file__).resolve().parents[1]


def compare(rows, horizon, window=5):
    n = 0
    sums = [[0., 0.], [0., 0.]]
    for i in range(window-1, len(rows)-horizon):
        first, last = rows[i-window+1], rows[i+horizon]
        if first[1] != last[1] or abs(last[0]-first[0]-(window+horizon-1)*1000) > 300:
            continue
        guesses = rows[i][2], mean(r[2] for r in rows[i-window+1:i+1])
        for totals, pred in zip(sums,guesses):
            err = pred-last[2]
            totals[0] += abs(err)
            totals[1] += err*err
        n += 1
    return n, [(s/n, sqrt(q/n)) for s,q in sums] if n else []


def show(db):
    con = sqlite3.connect(db.resolve().as_uri()+'?mode=ro',uri=True)
    try:
        rows = con.execute('SELECT utc_ms, session, cpu_pct FROM samples ORDER BY session,utc_ms').fetchall()
    finally:
        con.close()
    if not rows:
        print('Waiting for first sample.')
        return
    stamp = lambda v: datetime.fromtimestamp(v/1000,timezone.utc).astimezone().isoformat(timespec='seconds')
    print(f'{stamp(rows[0][0])} to {stamp(rows[-1][0])}')
    print(f'{len(rows):,} samples | {len(set(r[1] for r in rows))} sessions | {len(rows)/3600:.2f} active hours')
    values = sorted(r[2] for r in rows)
    print(f'CPU mean {mean(values):.2f}% | p95 {values[int(.95*(len(values)-1))]:.2f}% | max {values[-1]:.2f}%')
    print('Diagnostic only. All available samples. Errors in percentage points.')
    print('Horizon   Pairs    Last MAE/RMSE    Mean of last 5 MAE/RMSE')
    for h in (1,5,10,30):
        n, metrics = compare(rows,h)
        if n:
            print(f'{h:>5}s {n:>8}', '  '.join(f'{a:7.2f} / {b:5.2f}' for a,b in metrics))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--db', type=Path, default=ROOT/'data/raw/cpu.sqlite3')
    show(parser.parse_args().db)
