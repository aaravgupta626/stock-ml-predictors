"""Build notebooks/stock_ml_predictors.ipynb (executed).

Four notebooks became one repo, so the notebook is a guided tour of the
three analyses rather than four separate files:

1. QCOM polynomial regression (058) — run live, fast.
2. IBM EPS -> price (020) — run live, fast (linear + small MLP).
3. Multi-ticker MLP (061) — loads results/multi_ticker_mlp.json (the
   1,000-epoch Keras run takes ~50 min on CPU; it is not re-run here).
4. QCOM LSTM (052) — loads results/lstm.json (same reason: 100 epochs
   of PyTorch LSTM training is not a notebook-time job).

`CONCLUSIONS` below is filled in from the real results at build time.
"""

from __future__ import annotations

import json
import sys
import textwrap
from pathlib import Path

import nbformat as nbf

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
NB_PATH = ROOT / "notebooks" / "stock_ml_predictors.ipynb"

CONCLUSIONS = """
## Conclusions — what actually predicts a stock price here?

- **A polynomial in time** fits QCOM's past (in-sample R² 0.94) and fails
  its future completely (test R² −1,370). Time is not a feature.
- **EPS explains IBM's price in-sample** (corr 0.49, train R² 0.53) but not
  across the 2023 regime break (test R² −1.31). One feature cannot carry a
  re-rating.
- **The MLP** (4 closes → 5th close, 5 tickers, 1,000 epochs) loses to
  "tomorrow = today" on every ticker; directional accuracy 45–53%.
- **The LSTM** (QCOM, 100 epochs) barely beats naive in-sample ($2.17 vs
  $2.21) and loses 2.6x out of sample ($14.81 vs $5.66); directional
  accuracy 49.6% on test.

The common thread: price-only next-day prediction is a random walk with
extra steps. The naive baseline — predict no change — is the bar, and none
of these four approaches clears it out of sample. That is the result, and
it is why the repo reports the baseline next to every model.
"""


def md(text: str):
    return nbf.v4.new_markdown_cell(textwrap.dedent(text).strip())


def code(text: str):
    return nbf.v4.new_code_cell(textwrap.dedent(text).strip())


def build() -> nbf.NotebookNode:
    nb = nbf.v4.new_notebook()
    nb.metadata = {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.12.3"},
    }
    nb.cells = [
        md(
            """
            # Stock ML Predictors

            Four attempts at predicting stock prices with machine learning,
            rebuilt from four 2020-2021 notebooks. The honest headline, up
            front: **none of these beats a naive baseline out of sample.**
            The value is in showing exactly where and why each approach
            fails — in-sample fit is not prediction.

            | # | Approach | Source | Verdict |
            | --- | --- | --- | --- |
            | 1 | Degree-10 polynomial in time, QCOM | notebook 058 | In-sample R² 0.94; out-of-sample R² hugely negative |
            | 2 | EPS → price, IBM (linear + MLP) | notebook 020 | Works in-sample (R² 0.53); breaks after 2022 |
            | 3 | 4 closes → 5th close, MLP, 5 tickers | notebook 061 | Worse than "tomorrow = today" on every ticker |
            | 4 | LSTM next-day close, QCOM | notebook 052 (rebuilt) | See `results/lstm.json` |

            All data is Yahoo Finance (no API key). The original notebooks
            used Alpha Vantage; two of them carried hard-coded keys (one
            someone else's). No key appears anywhere in this repo.
            """
        ),
        md(
            """
            ## 1. Polynomial regression on QCOM (notebook 058)

            The original fit a degree-10 polynomial in the *time index* to
            QCOM's full history and reported in-sample R² 0.906, then
            extrapolated the curve past the data. Two fixes here: the time
            index is scaled to [0, 1) (raw powers of ~8,805 make the design
            matrix numerically unusable), and every degree is scored on a
            chronological 80/20 split — no shuffling, because shuffling a
            time series leaks the future into training.
            """
        ),
        code(
            """
            import sys
            sys.path.insert(0, "..")
            from src import polynomial
            import pandas as pd

            closes = polynomial.load_qcom()
            table = polynomial.degree_table(closes)
            naive = polynomial.naive_baseline(closes)
            print(f"QCOM closes: {len(closes)} rows")
            print(table.to_string(index=False))
            print(f"\\nnaive (last train price): test R² {naive['test_r2']:.2f}, RMSE ${naive['test_rmse']:.2f}")
            print(f"in-sample degree-10 R² (full series): {polynomial.in_sample_r2(closes):.4f}")
            """
        ),
        code(
            """
            import matplotlib.pyplot as plt

            fig, ax = plt.subplots(figsize=(9, 4))
            ax.plot(table["degree"], table["train_r2"], marker="o", label="train R² (in-sample)")
            ax.plot(table["degree"], table["test_r2"], marker="s", label="test R² (out-of-sample)")
            ax.axhline(0, color="grey", linestyle="--", linewidth=0.8)
            ax.set_xlabel("polynomial degree")
            ax.set_ylabel("R²")
            ax.set_title("QCOM: a polynomial in time fits the past and fails the future")
            ax.legend()
            ax.grid(True, linestyle="--", alpha=0.4)
            plt.tight_layout()
            plt.show()
            """
        ),
        md(
            """
            The pattern is the textbook overfitting curve — except it starts
            below zero: even a straight line (degree 1) scores test R² −4.54,
            and degree 10 reaches −1,369.94 with a $1,215 test RMSE. The
            naive baseline (predict the last training price forever) is
            *better* than every polynomial. A polynomial in time is a trend
            line, not a model of price: the time index carries no information
            about future returns.
            """
        ),
        md(
            """
            ## 2. IBM: does EPS explain the price? (notebook 020)

            The original built this dataset (88 rows) and drew a scatter plot
            — then never built the DNN it was for. The dataset is rebuilt
            here from Yahoo (month-end closes + analyst EPS estimates at
            earnings dates, 99 rows, 2002–2026) and both models are actually
            fit: a linear baseline and the small MLP the notebook intended.
            """
        ),
        code(
            """
            from src import eps_price

            df = eps_price.load_data()
            print(f"rows: {len(df)} ({df['month'].iloc[0]} -> {df['month'].iloc[-1]})")
            print(f"Pearson corr(EPS estimate, price): {df['eps_estimate'].corr(df['price']):.4f}")
            x_train, y_train, x_test, y_test = eps_price.chronological_split(df)
            print(f"train {len(x_train)} / test {len(x_test)} (chronological, last 20% held out)")
            for result in (eps_price.fit_linear(x_train, y_train, x_test, y_test),
                           eps_price.fit_mlp(x_train, y_train, x_test, y_test)):
                print(result)
            """
        ),
        code(
            """
            import matplotlib.pyplot as plt

            fig, ax = plt.subplots(figsize=(8, 5))
            ax.scatter(df["eps_estimate"], df["price"], s=18, alpha=0.7)
            ax.set_xlabel("Analyst EPS estimate at earnings date ($)")
            ax.set_ylabel("IBM month-end close ($)")
            ax.set_title("IBM: EPS estimate vs month-end close (99 earnings months)")
            ax.grid(True, linestyle="--", alpha=0.4)
            plt.tight_layout()
            plt.show()
            """
        ),
        md(
            """
            In-sample the relationship is real (correlation 0.49, train R²
            0.53 linear / 0.65 MLP). Out of sample it collapses: test R² is
            **negative** for both models. The test set is 2023–2026, when
            IBM re-rated from ~$130 to ~$258 while EPS estimates barely
            moved — the EPS→price relationship estimated on 2002–2022 does
            not transfer across that regime break. One feature cannot carry
            a valuation regime change.
            """
        ),
        md(
            """
            ## 3. Multi-ticker MLP: 4 closes → 5th close (notebook 061)

            The original never ran (`import quandl` killed its single giant
            cell). The rebuild keeps its architecture — 4 inputs, four
            Dense(10, ReLU) layers, 1 linear output, Adam lr 0.01, MSE,
            1,000 epochs — fixes the scaler leakage (it fit a separate
            scaler on the test set), replaces the weekend-gap duplication
            hack with sliding windows, and evaluates against a naive
            baseline. The full run takes ~50 min on CPU, so the notebook
            loads its saved results instead of retraining.
            """
        ),
        code(
            """
            import json

            with open("../results/multi_ticker_mlp.json") as f:
                mlp = json.load(f)
            rows = [
                [r["symbol"], r["n_train_windows"], r["n_test_windows"],
                 r["test_rmse_usd"], r["naive_rmse_usd"],
                 r["directional_accuracy"], r["mean_relative_accuracy"]]
                for r in mlp
            ]
            print(pd.DataFrame(rows, columns=[
                "ticker", "train windows", "test windows", "test RMSE $",
                "naive RMSE $", "directional acc.", "rel. accuracy",
            ]).to_string(index=False))
            """
        ),
        code(
            """
            import matplotlib.pyplot as plt
            import numpy as np

            labels = [r["symbol"] for r in mlp]
            model_rmse = [r["test_rmse_usd"] for r in mlp]
            naive_rmse = [r["naive_rmse_usd"] for r in mlp]
            x = np.arange(len(labels))
            fig, ax = plt.subplots(figsize=(9, 4))
            ax.bar(x - 0.2, model_rmse, 0.4, label="MLP test RMSE")
            ax.bar(x + 0.2, naive_rmse, 0.4, label="Naive (tomorrow = today)")
            ax.set_xticks(x)
            ax.set_xticklabels(labels)
            ax.set_ylabel("test RMSE ($)")
            ax.set_title("Next-day close: the MLP loses to 'no change' on every ticker")
            ax.legend()
            ax.grid(True, axis="y", linestyle="--", alpha=0.4)
            plt.tight_layout()
            plt.show()
            """
        ),
        md(
            """
            ## 4. LSTM next-day close, QCOM (notebook 052 — rebuilt)

            The original was a copied tutorial demo with someone else's
            Alpha Vantage key, so it is not reproduced here — this is a
            from-scratch rebuild of the same idea (2-layer LSTM, 20-day
            window, next-day close) with original code, no key, a real
            held-out test set (the demo had none), and a scaler fit on
            train only (the demo fit on all data). Full training takes a
            while on CPU, so the notebook loads the saved results.
            """
        ),
        code(
            """
            with open("../results/lstm.json") as f:
                lstm_results = json.load(f)
            for split in ("train", "val", "test"):
                r = lstm_results[split]
                print(f"{split}: n={r['n']} RMSE ${r['rmse_usd']:.2f} "
                      f"(naive ${r['naive_rmse_usd']:.2f}), "
                      f"directional {r['directional_accuracy']:.1%}")
            print(f"next-day prediction: ${lstm_results['next_day_prediction_usd']:.2f} "
                  f"(last close ${lstm_results['last_close_usd']:.2f})")
            """
        ),
        code(
            """
            from IPython.display import Image
            Image(filename="../results/lstm_test_plot.png")
            """
        ),
        md(CONCLUSIONS),
    ]
    return nb


def main() -> int:
    NB_PATH.parent.mkdir(parents=True, exist_ok=True)
    nb = build()
    nbf.write(nb, NB_PATH)
    print(f"wrote {NB_PATH}")
    from nbclient import NotebookClient

    client = NotebookClient(
        nb, timeout=600, kernel_name="python3",
        resources={"metadata": {"path": str(ROOT / "notebooks")}},
    )
    client.execute()
    nbf.write(nb, NB_PATH)
    errors = [
        (i, o.get("ename"), o.get("evalue"))
        for i, c in enumerate(nb.cells)
        for o in c.get("outputs", [])
        if o.get("output_type") == "error"
    ]
    if errors:
        print(f"ERRORS: {errors}", file=sys.stderr)
        return 1
    print(f"executed {NB_PATH}: {len(nb.cells)} cells, 0 errors")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
