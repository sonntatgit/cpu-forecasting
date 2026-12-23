"""Train and evaluate all models for one forecast horizon."""

import argparse
import random
import time
from pathlib import Path

import numpy as np

if __package__:
    from .evaluate import save_results
    from .preprocess import FEATURES, HISTORY, ROOT, prepare, read_splits
else:
    from evaluate import save_results
    from preprocess import FEATURES, HISTORY, ROOT, prepare, read_splits

SEED = 42


def lstm(batches, epochs):
    import torch
    from torch import nn

    torch.set_num_threads(2)
    torch.manual_seed(SEED)
    train, val, test = batches
    mean, sd = train["y"].mean(), max(train["y"].std(), 1e-6)

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.rnn = nn.LSTM(len(FEATURES), 32, batch_first=True)
            self.out = nn.Linear(32, 1)

        def forward(self, x):
            return self.out(self.rnn(x)[0][:, -1])[:, 0]

    net = Net()
    optimizer = torch.optim.AdamW(net.parameters(), lr=0.003)

    def inputs(b, idx):
        return torch.from_numpy(b["seq"][b["starts"][idx, None] + np.arange(HISTORY)])

    @torch.no_grad()
    def predict(b):
        net.eval()
        return np.clip(
            np.concatenate(
                [
                    net(inputs(b, idx)).numpy()
                    for idx in np.array_split(
                        np.arange(len(b["y"])), 1 + len(b["y"]) // 512
                    )
                ]
            )
            * sd
            + mean,
            0,
            100,
        )

    best, step, state = float("inf"), 0, None
    y = torch.tensor((train["y"] - mean) / sd, dtype=torch.float32)
    rng = np.random.default_rng(SEED)
    for ep in range(1, epochs + 1):
        net.train()
        order = rng.permutation(len(y))
        for pos in range(0, len(y), 64):
            ix = order[pos : pos + 64]
            optimizer.zero_grad()
            loss = nn.functional.smooth_l1_loss(net(inputs(train, ix)), y[ix])
            loss.backward()
            optimizer.step()
        mae = np.abs(predict(val) - val["y"]).mean()
        if mae < best:
            best, step = mae, ep
            state = {k: v.detach().clone() for k, v in net.state_dict().items()}
        elif ep - step >= 4:
            break
    net.load_state_dict(state)
    return [predict(val), predict(test)], step


def fit(batches, epochs):
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.linear_model import LinearRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from xgboost import XGBRegressor

    train, val, test = batches
    preds = {
        "Train mean": [np.full_like(b["y"], train["y"].mean()) for b in (val, test)],
        "Train median": [
            np.full_like(b["y"], np.median(train["y"])) for b in (val, test)
        ],
        "Persistence": [b["last"] for b in (val, test)],
        "Moving average (5s)": [b["rolling"] for b in (val, test)],
    }
    models = {
        "Linear regression": make_pipeline(StandardScaler(), LinearRegression()),
        "Random forest": RandomForestRegressor(
            n_estimators=100,
            min_samples_leaf=6,
            max_depth=10,
            n_jobs=2,
            random_state=SEED,
        ),
        "XGBoost": XGBRegressor(
            n_estimators=100,
            max_depth=3,
            learning_rate=0.05,
            subsample=0.9,
            n_jobs=2,
            random_state=SEED,
        ),
    }
    for name, model in models.items():
        model.fit(train["x"], train["y"])
        preds[name] = [np.clip(model.predict(b["x"]), 0, 100) for b in (val, test)]
    preds["LSTM"], step = lstm(batches, epochs)
    return preds, step


def run(horizon=5, epochs=20, csv_dir=ROOT / "data", out=None):
    if horizon not in (1, 5, 10, 30) or epochs < 1:
        raise ValueError("Choose 1, 5, 10 or 30 seconds and at least one epoch.")
    if out is None:
        out = ROOT / "results" / time.strftime("run-%Y%m%d-%H%M%S")
    if out.exists():
        raise FileExistsError(out)
    random.seed(SEED)
    np.random.seed(SEED)
    blocks = read_splits(csv_dir)
    rows = np.concatenate(blocks)
    batches = prepare(blocks, horizon)
    preds, step = fit(batches, epochs)
    info = {
        "raw": len(rows),
        "sessions": len(np.unique(rows[:, 1])),
        "history": HISTORY,
        "horizon": horizon,
        "cutoff": int(rows[-1, 0]),
        "test_start": int(blocks[2][0, 0]),
        "split_rows": list(map(len, blocks)),
        "windows": [len(b["y"]) for b in batches],
        "lstm_epoch": step,
        "seed": SEED,
        "features": FEATURES,
    }

    save_results(out, info, batches[1:], preds)
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--horizon", type=int, choices=(1, 5, 10, 30), default=5)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--out", type=Path)
    print("Results saved to", run(**vars(parser.parse_args())))
