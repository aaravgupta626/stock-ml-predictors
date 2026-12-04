"""Notebook 061: multi-ticker next-day-close predictor (Keras MLP).

The original was a genuine personal project — a Keras model predicting the
5th day's close from the previous 4 closes, for GIS, NKE, GS, IBM and AAPL
(2016-2018) — but it never ran: the single 6,113-character cell died at
`import quandl`, and it also used the dead `pandas_datareader` Yahoo reader.

This rebuild keeps the idea and the architecture (4 inputs -> 4x Dense(10,
relu) -> 1 linear output, Adam lr 0.01, MSE, 1,000 epochs) and fixes what
was broken:

- quandl / pandas_datareader -> yfinance (data cached in data/).
- The giant cell is split into load / window / scale / model / evaluate.
- Windows: the original grouped closes into non-overlapping blocks of 5 and
  patched weekend gaps by duplicating closes (`test_close.insert(60, ...)`
  and a date-arithmetic hack). This version uses standard sliding windows
  over consecutive trading days: 4 closes -> next close.
- Scaling: the original called `fit_transform` on the test set too, fitting
  a *separate* scaler to the test data (leakage and inconsistent scaling).
  Both scalers are now fit on train only; the test set is transformed.
- Keras 3 API: `Adam(learning_rate=...)`, `input_shape` on the first layer.

Metrics reported per ticker: test MSE (scaled units, the original's "Test
loss"), RMSE/MAE in dollars, mean relative accuracy (the original's
1 - |pred - actual| / actual), and directional accuracy (did the model get
the up/down move vs the 4th day right). A naive baseline (predict the 4th
day's close, i.e. "tomorrow = today") is reported alongside — a next-day
model that cannot beat "no change" has no edge.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
from pathlib import Path

import numpy as np
import pandas as pd

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"

SYMBOLS = ["GIS", "NKE", "GS", "IBM", "AAPL"]
TRAIN_END = "2018-06-08"
EPOCHS = 1000
BATCH_SIZE = 32
SEED = 42


def set_seeds(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    import tensorflow as tf

    tf.random.set_seed(seed)


def load_symbol(symbol: str, data_dir: Path = DATA_DIR) -> pd.Series:
    path = data_dir / f"{symbol.lower()}_daily_2016_2018.csv"
    df = pd.read_csv(path, index_col=0, parse_dates=True)
    closes = df["close"] if "close" in df.columns else df.iloc[:, 0]
    return closes.dropna()


def make_windows(closes: np.ndarray, window: int = 4) -> tuple[np.ndarray, np.ndarray]:
    """Sliding windows: X = `window` consecutive closes, y = the next close."""
    n = len(closes) - window
    x = np.lib.stride_tricks.sliding_window_view(closes, window)[:n]
    y = closes[window:]
    return x.astype(np.float64), y.astype(np.float64)


def split_train_test(
    closes: pd.Series, train_end: str = TRAIN_END
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Split on the calendar date, then window each side separately.

    Windowing after the split (rather than before) keeps every test window
    inside the test period — no training close ever appears in a test input.
    The first test window needs 4 prior closes, so the last 4 training
    closes seed it; those closes are inputs only, never targets.
    """
    train = closes.loc[:train_end].to_numpy(dtype=float)
    test = closes.loc[closes.index > train_end].to_numpy(dtype=float)
    # seed the first test window with the last 4 training closes
    test_seed = np.concatenate([train[-4:], test])
    x_train, y_train = make_windows(train)
    x_test, y_test = make_windows(test_seed)
    return x_train, y_train, x_test, y_test


def build_model() -> "keras.Model":
    import keras

    model = keras.Sequential(
        [
            keras.Input(shape=(4,)),
            keras.layers.Dense(10, activation="relu"),
            keras.layers.Dense(10, activation="relu"),
            keras.layers.Dense(10, activation="relu"),
            keras.layers.Dense(10, activation="relu"),
            keras.layers.Dense(1, activation="linear"),
        ]
    )
    model.compile(loss="mse", optimizer=keras.optimizers.Adam(learning_rate=0.01))
    return model


def evaluate_ticker(symbol: str, data_dir: Path = DATA_DIR) -> dict:
    """Train + evaluate the MLP for one ticker. Returns a metrics dict."""
    from sklearn.metrics import mean_absolute_error, mean_squared_error
    from sklearn.preprocessing import MinMaxScaler

    set_seeds()
    closes = load_symbol(symbol, data_dir)
    x_train, y_train, x_test, y_test = split_train_test(closes)
    x_scaler = MinMaxScaler().fit(x_train)
    y_scaler = MinMaxScaler().fit(y_train.reshape(-1, 1))
    x_train_s = x_scaler.transform(x_train)
    x_test_s = x_scaler.transform(x_test)
    y_train_s = y_scaler.transform(y_train.reshape(-1, 1))
    y_test_s = y_scaler.transform(y_test.reshape(-1, 1))

    model = build_model()
    history = model.fit(
        x_train_s, y_train_s,
        epochs=EPOCHS, batch_size=BATCH_SIZE, verbose=0,
        validation_data=(x_test_s, y_test_s),
    )
    test_loss = float(model.evaluate(x_test_s, y_test_s, verbose=0))
    pred_s = model.predict(x_test_s, batch_size=BATCH_SIZE, verbose=0)
    pred = y_scaler.inverse_transform(pred_s).flatten()

    diff = pred - y_test
    rel_acc = float(np.mean(1 - np.abs(diff) / y_test))
    # directional accuracy: predicted move vs the 4th input day, vs actual move
    last_input = x_test[:, 3]
    correct = int(
        np.sum(
            ((pred > last_input) & (y_test > last_input))
            | ((pred < last_input) & (y_test < last_input))
        )
    )
    direction_acc = correct / len(y_test)
    # naive baseline: tomorrow's close = today's close (the 4th input day)
    naive_rmse = float(np.sqrt(mean_squared_error(y_test, last_input)))
    naive_mae = float(mean_absolute_error(y_test, last_input))

    return {
        "symbol": symbol,
        "n_train_windows": int(len(x_train)),
        "n_test_windows": int(len(x_test)),
        "test_loss_mse_scaled": round(test_loss, 6),
        "test_rmse_usd": round(float(np.sqrt(mean_squared_error(y_test, pred))), 4),
        "test_mae_usd": round(float(mean_absolute_error(y_test, pred)), 4),
        "mean_relative_accuracy": round(rel_acc, 4),
        "directional_accuracy": round(direction_acc, 4),
        "naive_rmse_usd": round(naive_rmse, 4),
        "naive_mae_usd": round(naive_mae, 4),
        "final_train_loss": round(float(history.history["loss"][-1]), 6),
        "final_val_loss": round(float(history.history["val_loss"][-1]), 6),
    }


def main(argv: list[str] | None = None) -> int:
    global EPOCHS
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", default=str(DATA_DIR))
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--out", default=str(ROOT / "results" / "multi_ticker_mlp.json"))
    args = parser.parse_args(argv)
    EPOCHS = args.epochs
    results = []
    for symbol in SYMBOLS:
        metrics = evaluate_ticker(symbol, Path(args.data_dir))
        results.append(metrics)
        print(
            f"{symbol}: test RMSE ${metrics['test_rmse_usd']:.2f} "
            f"(naive ${metrics['naive_rmse_usd']:.2f}), "
            f"directional {metrics['directional_accuracy']:.1%}, "
            f"rel. acc. {metrics['mean_relative_accuracy']:.4f}"
        )
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, indent=2) + "\n")
    print(f"saved {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
