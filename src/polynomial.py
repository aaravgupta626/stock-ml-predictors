"""Notebook 058: polynomial regression on QCOM's price history - and why it fails.

The original fit a degree-10 polynomial in the *time index* to QCOM's full
price history and reported in-sample R² 0.906, then extrapolated the curve
past the data. Two problems:

1. No train/test split - degree 10 on 7,535 points can memorise the curve.
   In-sample R² says nothing about prediction.
2. The time index is not a feature. A polynomial in t is a trend line, not a
   model of price: it cannot know about earnings, rates, or anything else
   that moves the stock.

This module re-runs the fit for degrees 1..10 on a time-based 80/20 split
(first 80% train, last 20% test - no shuffling, because shuffling time
series leaks the future into training) and reports out-of-sample R², RMSE
and MAE in dollars, against a naive baseline (predict the last training
price forever).

One fix to the original's numerics: the raw time index runs to ~8,805, so
x**10 is ~1e39 and the design matrix is numerically unusable. The index is
scaled to [0, 1) first. With the scaled index the 2021 snapshot reproduces
the original's in-sample degree-10 R² of 0.906 exactly (0.9068).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import PolynomialFeatures

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "qcom_daily_full.csv"


def load_qcom(path: Path = DATA) -> np.ndarray:
    df = pd.read_csv(path, index_col=0, parse_dates=True)
    closes = df["Close"] if "Close" in df.columns else df.iloc[:, 0]
    return closes.to_numpy(dtype=float).flatten()


def degree_table(closes: np.ndarray, train_frac: float = 0.8) -> pd.DataFrame:
    """Train/test metrics for polynomial degrees 1..10 (scaled time index)."""
    n = len(closes)
    t = np.arange(n, dtype=float) / n  # scaled time index in [0, 1)
    split = int(n * train_frac)
    rows = []
    for degree in range(1, 11):
        poly = PolynomialFeatures(degree=degree, include_bias=False)
        x_train = poly.fit_transform(t[:split].reshape(-1, 1))
        x_test = poly.transform(t[split:].reshape(-1, 1))
        model = LinearRegression().fit(x_train, closes[:split])
        pred = model.predict(x_test)
        rows.append(
            {
                "degree": degree,
                "train_r2": model.score(x_train, closes[:split]),
                "test_r2": r2_score(closes[split:], pred),
                "test_rmse": float(np.sqrt(mean_squared_error(closes[split:], pred))),
                "test_mae": float(mean_absolute_error(closes[split:], pred)),
            }
        )
    return pd.DataFrame(rows)


def naive_baseline(closes: np.ndarray, train_frac: float = 0.8) -> dict:
    """Predict the last training price for the whole test period."""
    split = int(len(closes) * train_frac)
    pred = np.full(len(closes) - split, closes[split - 1])
    actual = closes[split:]
    return {
        "test_r2": float(r2_score(actual, pred)),
        "test_rmse": float(np.sqrt(mean_squared_error(actual, pred))),
        "test_mae": float(mean_absolute_error(actual, pred)),
    }


def in_sample_r2(closes: np.ndarray, degree: int = 10) -> float:
    """In-sample R² for a degree on the full series (what the original reported)."""
    n = len(closes)
    t = (np.arange(n, dtype=float) / n).reshape(-1, 1)
    poly = PolynomialFeatures(degree=degree, include_bias=False)
    model = LinearRegression().fit(poly.fit_transform(t), closes)
    return float(model.score(poly.transform(t), closes))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default=str(DATA), help="QCOM daily closes CSV")
    parser.add_argument("--train-frac", type=float, default=0.8)
    parser.add_argument("--out", default=str(ROOT / "results" / "polynomial_degrees.csv"))
    args = parser.parse_args(argv)
    closes = load_qcom(Path(args.data))
    table = degree_table(closes, args.train_frac)
    naive = naive_baseline(closes, args.train_frac)
    print(f"QCOM closes: {len(closes)} rows")
    print(table.to_string(index=False, float_format=lambda v: f"{v:,.4f}"))
    print(
        f"\nnaive baseline (last train price): test R² {naive['test_r2']:.4f}, "
        f"RMSE ${naive['test_rmse']:.2f}, MAE ${naive['test_mae']:.2f}"
    )
    print(f"in-sample degree-10 R² (full series): {in_sample_r2(closes):.4f}")
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(out, index=False)
    print(f"saved {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
