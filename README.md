# CPU utilization forecasting

How far ahead can we predict CPU load from the last minute of system activity? This benchmark compares four regressors with four simple reference forecasts on a single machine. The target is the **one-second CPU utilization reading** at the forecast horizon.

![First five minutes of five-second test forecasts compared with measured CPU utilization](results/5s/forecast.svg)

## Test results

At five seconds, the LSTM reduced RMSE by **5.2%** relative to the trailing five-second mean. The MAE improvement was smaller, just **0.09 percentage points**. The [full comparison](results/5s/metrics.csv) includes all 1,436 test windows.

| Horizon | Lowest MAE | MAE | Lowest RMSE | RMSE |
|---|---|---:|---|---:|
| [1s](results/1s/metrics.csv) | LSTM | 3.85 | LSTM | 6.46 |
| [5s](results/5s/metrics.csv) | LSTM | 6.17 | LSTM | 10.12 |
| [10s](results/10s/metrics.csv) | Moving average (5s) | 7.41 | XGBoost | 12.15 |
| [30s](results/30s/metrics.csv) | Moving average (5s) | 11.33 | XGBoost | 17.36 |

Errors are in CPU percentage points. Each horizon uses a separately trained model. See [results](results/) for validation and test scores, predictions, sample counts and selected epochs.

## Notebook walkthrough

Open any notebook independently in JupyterLab or VS Code. Each includes saved output and imports the same Python modules used by the command line.

| Notebook | What to inspect |
|---|---|
| [01 · Exploration](notebooks/01_exploration.ipynb) | Training sensor coverage and second-to-second changes |
| [02 · Preprocessing](notebooks/02_preprocessing.ipynb) | Trace a target back to its 60 readings and compare the two input shapes |
| [03 · Training](notebooks/03_training.ipynb) | Compare validation errors or set `retrain = True` to fit all models |
| [04 · Evaluation](notebooks/04_evaluation.ipynb) | Recompute scores and compare median and tail errors |

The defaults read the published runs. To examine a new run in notebook 04, change the corresponding entry in `folders` before the loop. Install `jupyterlab` separately to launch the notebooks locally.

## Python modules

- [preprocess.py](src/preprocess.py) checks chronological ordering, builds windows and transforms inputs.
- [train.py](src/train.py) fits all models and selects the LSTM epoch on validation data.
- [evaluate.py](src/evaluate.py) saves predictions and computes MAE, RMSE and R². Run `python -m src.evaluate results/5s --split validation` to review a saved run without training.
- [plot.py](src/plot.py) renders the five-second test comparison.

## Reproduce on Linux

Tested with Python 3.14.4 on CPU. In a fresh Python environment, run these commands from the repository root.

```bash
python -m pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python -m src.evaluate results/5s
python -m unittest discover -s tests -v
for h in 1 5 10 30; do
    python src/train.py --horizon "$h" --out "results/run-local-${h}s"
done
```

Use a new output directory for each run. The trainer refuses to overwrite results. Run `python src/plot.py` to redraw the figure from the committed five-second predictions.

## Dataset and evaluation

The [frozen snapshot](data/) contains the first 10,000 observations across four sessions, about 2.78 hours of active sampling. Training uses the first 7,000 rows, validation the next 1,500 and testing the final 1,500. The three files preserve 24 columns.

- The 11 inputs cover CPU load and frequency, package temperature, RAM usage, process count, context switches, disk and network throughput, and one-minute load average.
- Unix timestamps in milliseconds and session IDs enforce continuity. Battery, power and per-core readings are retained for analysis. None of these fields enter the models.
- Each window contains 60 readings. Windows crossing a split, session boundary or sampling gap are discarded. Missing inputs use training medians. Scaling uses training statistics.
- Linear regression, random forest and XGBoost use six lag positions plus rolling means and standard deviations over 5, 15 and 60 readings. The 32-unit LSTM receives the sequence and uses validation MAE for early stopping. The random seed is 42.
- Reference forecasts use the training mean, training median, latest reading and trailing five-reading mean.

The test period overlaps an earlier exploratory experiment on a shorter snapshot. Treat these scores as descriptive. Adjacent windows share observations, and one short trace cannot establish performance on different machines or future workloads. A later collection period can provide a fresh holdout.
