"""Notebook 020: does IBM's quarterly EPS explain its monthly stock price?

The original fetched IBM quarterly EPS estimates and monthly prices from
Alpha Vantage, merged them into 88 rows, and drew a scatter plot - then
stopped. The dataset was built, but the DNN the notebook was *for* was
never built: the last cell is a stray `layers.Dense` snippet with no
`layers`/`tf` import. It also carried a hard-coded Alpha Vantage key.

This module finishes the job:

- **Dataset** (no key needed): month-end closes + analyst EPS *estimates*
  at each earnings date, both from Yahoo Finance - the same concept as the
  original's Alpha Vantage `estimatedEPS`, fetched without a key. 99 rows,
  2002-04 -> 2026-10. Cached in `data/ibm_eps_price.csv`.
- **Models**: a linear-regression baseline and the small MLP the notebook
  intended (2 hidden layers, 16 + 8 units, ReLU, Adam), both predicting
  month-end close from the EPS estimate alone.
- **Split**: chronological - the last 20% of months are the test set, so the
  model is always predicting the future, never the past.

Two things the original got wrong, fixed here:

- The original's price column came from `iloc[2]` of the Alpha Vantage
  monthly frame (the row it labelled "low") - but its saved values match
  neither the monthly low nor the monthly close exactly (Oct 2021: original
  124.62 vs Yahoo close 119.60 / low 119.14; Sep 2021 matches to 4 cents).
  The rebuild uses month-end closes explicitly and documents the gap.
- The original rounded EPS to 1 decimal in one cell but merged the
  unrounded values - cosmetic, but the rebuild keeps one consistent series.

An Alpha Vantage fetch path is kept (`fetch_from_alpha_vantage`) for anyone
with a key: it reads `ALPHA_VANTAGE_API_KEY` from the environment and never
contains a key in code.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "ibm_eps_price.csv"


def fetch_from_alpha_vantage(symbol: str = "IBM") -> pd.DataFrame:
    """Rebuild the original's dataset from Alpha Vantage (needs a key).

    Reads the key from the ALPHA_VANTAGE_API_KEY environment variable.
    Raises if it is not set. Kept for parity with the original notebook;
    the default path uses the Yahoo data in data/ibm_eps_price.csv.
    """
    import requests

    key = os.environ.get("ALPHA_VANTAGE_API_KEY")
    if not key:
        raise RuntimeError(
            "set ALPHA_VANTAGE_API_KEY to fetch from Alpha Vantage "
            "(or use the bundled data/ibm_eps_price.csv instead)"
        )
    base = "https://www.alphavantage.co/query"
    eps = requests.get(
        base,
        params={"function": "EARNINGS", "symbol": symbol, "apikey": key},
        timeout=60,
    ).json()["quarterlyEarnings"]
    eps_df = pd.DataFrame(eps)[["reportedDate", "estimatedEPS"]].rename(
        columns={"reportedDate": "date", "estimatedEPS": "eps_estimate"}
    )
    eps_df["month"] = pd.to_datetime(eps_df["date"]).dt.to_period("M")
    monthly = requests.get(
        base,
        params={"function": "TIME_SERIES_MONTHLY", "symbol": symbol, "apikey": key},
        timeout=60,
    ).json()["Monthly Time Series"]
    prices = pd.DataFrame(
        {
            "month": pd.to_datetime(list(monthly.keys())).to_period("M"),
            "price": [float(v["4. close"]) for v in monthly.values()],
        }
    )
    return (
        prices.merge(eps_df[["month", "eps_estimate"]], on="month", how="inner")
        .sort_values("month")
        .reset_index(drop=True)
    )


def load_data(path: Path = DATA) -> pd.DataFrame:
    df = pd.read_csv(path)
    df["month"] = pd.to_datetime(df["month"]).dt.to_period("M")
    return df.sort_values("month").reset_index(drop=True)


def chronological_split(
    df: pd.DataFrame, test_frac: float = 0.2
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    split = int(len(df) * (1 - test_frac))
    x = df[["eps_estimate"]].to_numpy(dtype=float)
    y = df["price"].to_numpy(dtype=float)
    return x[:split], y[:split], x[split:], y[split:]


def fit_linear(x_train, y_train, x_test, y_test) -> dict:
    from sklearn.linear_model import LinearRegression
    from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

    model = LinearRegression().fit(x_train, y_train)
    pred = model.predict(x_test)
    train_pred = model.predict(x_train)
    return {
        "model": "linear regression",
        "coef_usd_per_eps_dollar": round(float(model.coef_[0]), 2),
        "intercept_usd": round(float(model.intercept_), 2),
        "train_r2": round(float(r2_score(y_train, train_pred)), 4),
        "test_r2": round(float(r2_score(y_test, pred)), 4),
        "test_rmse_usd": round(float(np.sqrt(mean_squared_error(y_test, pred))), 2),
        "test_mae_usd": round(float(mean_absolute_error(y_test, pred)), 2),
    }


def fit_mlp(x_train, y_train, x_test, y_test, seed: int = 42) -> dict:
    import keras
    import tensorflow as tf
    from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
    from sklearn.preprocessing import StandardScaler

    tf.random.set_seed(seed)
    np.random.seed(seed)
    x_scaler = StandardScaler().fit(x_train)
    y_scaler = StandardScaler().fit(y_train.reshape(-1, 1))
    model = keras.Sequential(
        [
            keras.Input(shape=(1,)),
            keras.layers.Dense(16, activation="relu"),
            keras.layers.Dense(8, activation="relu"),
            keras.layers.Dense(1, activation="linear"),
        ]
    )
    model.compile(loss="mse", optimizer=keras.optimizers.Adam(learning_rate=0.01))
    model.fit(
        x_scaler.transform(x_train),
        y_scaler.transform(y_train.reshape(-1, 1)),
        epochs=300,
        batch_size=16,
        verbose=0,
    )
    pred = y_scaler.inverse_transform(
        model.predict(x_scaler.transform(x_test), verbose=0)
    ).flatten()
    train_pred = y_scaler.inverse_transform(
        model.predict(x_scaler.transform(x_train), verbose=0)
    ).flatten()
    return {
        "model": "MLP (16-8, ReLU, Adam lr 0.01, 300 epochs)",
        "train_r2": round(float(r2_score(y_train, train_pred)), 4),
        "test_r2": round(float(r2_score(y_test, pred)), 4),
        "test_rmse_usd": round(float(np.sqrt(mean_squared_error(y_test, pred))), 2),
        "test_mae_usd": round(float(mean_absolute_error(y_test, pred)), 2),
    }


def scatter_plot(df: pd.DataFrame, out_path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8, 6))
    ax.scatter(df["eps_estimate"], df["price"], s=18, alpha=0.7)
    ax.set_xlabel("Analyst EPS estimate at earnings date ($)")
    ax.set_ylabel("IBM month-end close ($)")
    ax.set_title("IBM: EPS estimate vs month-end close (99 earnings months, 2002-2026)")
    ax.grid(True, linestyle="--", alpha=0.4)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default=str(DATA))
    parser.add_argument("--out", default=str(ROOT / "results" / "eps_price.json"))
    parser.add_argument("--plot", default=str(ROOT / "results" / "eps_price_scatter.png"))
    args = parser.parse_args(argv)
    df = load_data(Path(args.data))
    print(f"rows: {len(df)} ({df['month'].iloc[0]} -> {df['month'].iloc[-1]})")
    print(f"Pearson corr(EPS estimate, price): {df['eps_estimate'].corr(df['price']):.4f}")
    x_train, y_train, x_test, y_test = chronological_split(df)
    print(f"train {len(x_train)} / test {len(x_test)} (chronological)")
    results = [fit_linear(x_train, y_train, x_test, y_test), fit_mlp(x_train, y_train, x_test, y_test)]
    for r in results:
        print(r)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, indent=2) + "\n")
    scatter_plot(df, Path(args.plot))
    print(f"saved {out} and {args.plot}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
