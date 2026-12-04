"""Notebook 052: next-day QCOM close prediction with an LSTM — rebuilt.

The original was a copied tutorial demo ("Copy of Demo - Predicting Stock
Prices with LSTM") with someone else's hard-coded Alpha Vantage key, so it
cannot be published as-is. This module is a from-scratch rebuild of the
*same idea* (2-layer LSTM, 20-day window, next-day close) with original
code, no key, and the tutorial's weaknesses fixed:

- **Data**: QCOM adjusted closes from Yahoo Finance (cached in
  `data/qcom_daily_full.csv`), 2016-01-01 -> present. No API key anywhere.
- **Split**: the demo had train/validation only — no held-out test set, so
  its "test" loss was a validation loss. This version splits 70/15/15
  (train/val/test, chronological) and reports all three.
- **Scaling**: the demo's `Normalizer` was fit on the *entire* series,
  including the validation period (leakage). The scaler here is fit on the
  training slice only.
- **Model**: a plain 2-layer LSTM (hidden 32, dropout 0.2) that reads the
  last timestep's output through a linear head. (The demo concatenated the
  final hidden states of *both* layers into its head; the last-step output
  is the standard formulation.)
- **Evaluation**: the demo reported only normalised MSE loss — a number with
  no dollar meaning. This version reports RMSE/MAE in dollars, directional
  accuracy, and a naive baseline (predict the last close in the window).
  A next-day model that cannot beat "tomorrow = today" has no edge.

Hyperparameters kept from the demo's design (they are standard, not the
demo's IP): window 20, batch 64, Adam lr 0.01, StepLR(40, gamma 0.1),
100 epochs.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "qcom_daily_full.csv"

WINDOW = 20
EPOCHS = 100
BATCH_SIZE = 64
HIDDEN = 32
LAYERS = 2
DROPOUT = 0.2
LR = 0.01
SEED = 42
START_DATE = "2016-01-01"


def load_series(path: Path = DATA, start: str = START_DATE) -> np.ndarray:
    df = pd.read_csv(path, index_col=0, parse_dates=True)
    closes = df["close"] if "close" in df.columns else df.iloc[:, 0]
    closes = closes.loc[start:]
    return closes.to_numpy(dtype=float).flatten()


def make_windows(series: np.ndarray, window: int = WINDOW):
    """X: `window` consecutive closes; y: the next close."""
    x = np.lib.stride_tricks.sliding_window_view(series, window)[:-1]
    y = series[window:]
    return x.astype(np.float32), y.astype(np.float32)


def chronological_splits(
    series: np.ndarray, window: int = WINDOW, train_frac: float = 0.70, val_frac: float = 0.15
):
    """Window first, then split chronologically (no shuffling across time)."""
    x, y = make_windows(series, window)
    n = len(x)
    i_train = int(n * train_frac)
    i_val = int(n * (train_frac + val_frac))
    return (
        (x[:i_train], y[:i_train]),
        (x[i_train:i_val], y[i_train:i_val]),
        (x[i_val:], y[i_val:]),
    )


class StandardScaler1D:
    """Mean/std scaler fit on train only (the demo fit on all data)."""

    def fit(self, x: np.ndarray) -> "StandardScaler1D":
        self.mu_ = float(np.mean(x))
        self.sd_ = float(np.std(x))
        return self

    def transform(self, x: np.ndarray) -> np.ndarray:
        return (x - self.mu_) / self.sd_

    def inverse(self, x: np.ndarray) -> np.ndarray:
        return x * self.sd_ + self.mu_


def build_model(input_size: int = 1, hidden: int = HIDDEN, layers: int = LAYERS, dropout: float = DROPOUT):
    import torch
    import torch.nn as nn

    class LSTMRegressor(nn.Module):
        def __init__(self):
            super().__init__()
            self.lstm = nn.LSTM(
                input_size, hidden, num_layers=layers,
                batch_first=True, dropout=dropout if layers > 1 else 0.0,
            )
            self.head = nn.Linear(hidden, 1)

        def forward(self, x):
            # x: [batch, window, 1]; use the last timestep's hidden state
            out, _ = self.lstm(x)
            return self.head(out[:, -1, :]).squeeze(-1)

    return LSTMRegressor()


def train_and_evaluate(
    series: np.ndarray, epochs: int = EPOCHS, seed: int = SEED, verbose: bool = True
) -> dict:
    import torch
    import torch.nn as nn
    from sklearn.metrics import mean_absolute_error, mean_squared_error
    from torch.utils.data import DataLoader, TensorDataset

    torch.manual_seed(seed)
    np.random.seed(seed)
    (x_train, y_train), (x_val, y_val), (x_test, y_test) = chronological_splits(series)
    scaler = StandardScaler1D().fit(y_train)
    # scale inputs and targets with the train-fitted scaler
    to_t = lambda a: torch.tensor(a, dtype=torch.float32)
    train_ds = TensorDataset(
        to_t(scaler.transform(x_train))[..., None], to_t(scaler.transform(y_train))
    )
    val_ds = TensorDataset(
        to_t(scaler.transform(x_val))[..., None], to_t(scaler.transform(y_val))
    )
    test_ds = TensorDataset(
        to_t(scaler.transform(x_test))[..., None], to_t(scaler.transform(y_test))
    )
    train_dl = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
    val_dl = DataLoader(val_ds, batch_size=BATCH_SIZE)
    test_dl = DataLoader(test_ds, batch_size=BATCH_SIZE)

    model = build_model()
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LR, betas=(0.9, 0.98), eps=1e-9)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=40, gamma=0.1)

    def run_epoch(dataloader, training: bool) -> float:
        model.train(training)
        total, count = 0.0, 0
        for xb, yb in dataloader:
            if training:
                optimizer.zero_grad()
            out = model(xb)
            loss = criterion(out, yb)
            if training:
                loss.backward()
                optimizer.step()
            total += loss.item() * len(xb)
            count += len(xb)
        return total / count

    history = {"train_loss": [], "val_loss": []}
    for epoch in range(epochs):
        tr = run_epoch(train_dl, training=True)
        va = run_epoch(val_dl, training=False)
        scheduler.step()
        history["train_loss"].append(tr)
        history["val_loss"].append(va)
        if verbose and (epoch + 1) % 20 == 0:
            print(f"epoch {epoch + 1}/{epochs} | train MSE {tr:.6f} | val MSE {va:.6f}")

    def predict(dataloader) -> np.ndarray:
        model.eval()
        preds = []
        with torch.no_grad():
            for xb, _ in dataloader:
                preds.append(model(xb).numpy())
        return scaler.inverse(np.concatenate(preds))

    # NOTE: the training loader shuffles, so predictions must be made with
    # unshuffled loaders or the predictions misalign with the targets
    # (that bug produced a meaningless $51.76 train RMSE in the first run).
    train_eval_dl = DataLoader(train_ds, batch_size=BATCH_SIZE)
    results = {}
    for name, dl, y_true in [
        ("train", train_eval_dl, y_train),
        ("val", val_dl, y_val),
        ("test", test_dl, y_test),
    ]:
        pred = predict(dl)
        last_close = dl.dataset.tensors[0][:, -1, 0].numpy()
        last_close = scaler.inverse(last_close)
        naive = last_close  # predict the last close in the window
        results[name] = {
            "n": int(len(y_true)),
            "rmse_usd": round(float(np.sqrt(mean_squared_error(y_true, pred))), 4),
            "mae_usd": round(float(mean_absolute_error(y_true, pred)), 4),
            "directional_accuracy": round(
                float(
                    np.mean(
                        ((pred > last_close) & (y_true > last_close))
                        | ((pred < last_close) & (y_true < last_close))
                    )
                ),
                4,
            ),
            "naive_rmse_usd": round(float(np.sqrt(mean_squared_error(y_true, naive))), 4),
        }
    # next-day prediction: the window ending on the last available close
    last_window = scaler.transform(series[-WINDOW:])[None, :, None]
    model.eval()
    with torch.no_grad():
        next_pred = float(scaler.inverse(model(to_t(last_window)).numpy())[0])
    results["next_day_prediction_usd"] = round(next_pred, 2)
    results["last_close_usd"] = round(float(series[-1]), 2)
    results["history"] = {
        "train_loss": [round(v, 6) for v in history["train_loss"]],
        "val_loss": [round(v, 6) for v in history["val_loss"]],
    }
    # save test-set predictions for the plot (actual vs predicted, dollars)
    test_pred = predict(test_dl)
    results["_test_predictions"] = {
        "actual": [round(float(v), 2) for v in y_test],
        "predicted": [round(float(v), 2) for v in test_pred],
    }
    return results


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default=str(DATA))
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--out", default=str(ROOT / "results" / "lstm.json"))
    args = parser.parse_args(argv)
    series = load_series(Path(args.data))
    print(f"QCOM closes from {START_DATE}: {len(series)} trading days")
    results = train_and_evaluate(series, epochs=args.epochs)
    for split in ("train", "val", "test"):
        r = results[split]
        print(
            f"{split}: n={r['n']} RMSE ${r['rmse_usd']:.2f} "
            f"(naive ${r['naive_rmse_usd']:.2f}), "
            f"directional {r['directional_accuracy']:.1%}"
        )
    print(
        f"next-day prediction: ${results['next_day_prediction_usd']:.2f} "
        f"(last close ${results['last_close_usd']:.2f})"
    )
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    test_preds = results.pop("_test_predictions")
    out.write_text(json.dumps(results, indent=2) + "\n")
    print(f"saved {out}")
    # test-set actual vs predicted, for the README/notebook plot
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    pred_csv = out.parent / "lstm_test_predictions.csv"
    pd.DataFrame(test_preds).to_csv(pred_csv, index=False)
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(test_preds["actual"], label="actual close", linewidth=1)
    ax.plot(test_preds["predicted"], label="LSTM predicted", linewidth=1)
    ax.set_xlabel("test day (chronological)")
    ax.set_ylabel("QCOM close ($)")
    ax.set_title("LSTM next-day predictions vs actual (test set, 409 days)")
    ax.legend()
    ax.grid(True, linestyle="--", alpha=0.4)
    fig.tight_layout()
    plot_path = out.parent / "lstm_test_plot.png"
    fig.savefig(plot_path, dpi=150)
    plt.close(fig)
    print(f"saved {pred_csv} and {plot_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
