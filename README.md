# Stock ML Predictors

Four attempts at predicting stock prices with machine learning, rebuilt from
four 2020–2021 notebooks. The honest headline, up front: **none of these
beats a naive baseline out of sample.** The value is in showing exactly
where and why each approach fails — in-sample fit is not prediction.

| # | Approach | Tickers | Verdict |
| --- | --- | --- | --- |
| 1 | Degree-10 polynomial in time | QCOM | In-sample R² 0.94; out-of-sample R² −1,370 |
| 2 | EPS → price (linear + MLP) | IBM | Works in-sample (R² 0.53); breaks after 2022 |
| 3 | 4 closes → 5th close, MLP | GIS, NKE, GS, IBM, AAPL | Worse than "tomorrow = today" on every ticker |
| 4 | LSTM next-day close | QCOM | In-sample RMSE $2.17 (≈ naive); test RMSE $14.81 vs naive $5.66 |

All data is Yahoo Finance (no API key). The original notebooks used Alpha
Vantage; two of them carried hard-coded keys — notebook 020 had Aarav's own
key, notebook 052 had *someone else's* (a tutorial author's). Both keys are
gone; nothing in this repo needs one.

## Quick start

```bash
pip install -r requirements.txt
python -m src.data            # re-fetch all datasets into data/
python -m src.polynomial      # QCOM polynomial degrees 1..10
python -m src.eps_price       # IBM EPS -> price (linear + MLP)
python -m src.multi_ticker_mlp  # 5-ticker MLP, 1,000 epochs (~50 min CPU)
python -m src.lstm            # QCOM LSTM, 100 epochs
python -m pytest tests/ -q    # 11 tests, no network
```

Or run the notebook: `notebooks/stock_ml_predictors.ipynb` (executed; the
two long training runs load their saved results instead of retraining).

## 1. Polynomial regression on QCOM — a polynomial in time is not a predictor

The original fit a degree-10 polynomial in the *time index* to QCOM's full
price history, reported in-sample R² 0.906, and extrapolated the curve past
the data. No train/test split, so the number said nothing about prediction.

Re-run here on a chronological 80/20 split (first 80% train, last 20% test
— no shuffling, because shuffling a time series leaks the future into
training), degrees 1–10, time index scaled to [0, 1):

| Degree | Train R² | Test R² | Test RMSE |
| ---: | ---: | ---: | ---: |
| 1 | 0.869 | −4.54 | $77.22 |
| 2 | 0.872 | −3.94 | $72.92 |
| 3 | 0.872 | −4.42 | $76.41 |
| 4 | 0.872 | −3.72 | $71.34 |
| 5 | 0.873 | −7.10 | $93.40 |
| 6 | 0.885 | −22.57 | $159.33 |
| 7 | 0.900 | −619.34 | $817.43 |
| 8 | 0.901 | −1,024.64 | $1,051.08 |
| 9 | 0.901 | −1,225.77 | $1,149.53 |
| 10 | 0.901 | −1,369.94 | $1,215.20 |

Naive baseline (predict the last training price forever): test R² −3.57,
RMSE $70.16 — **better than every polynomial**. Even a straight line
scores test R² −4.54. The time index carries no information about future
returns; a polynomial in time is a trend line, not a model of price.

Two fixes to the original's numerics: the raw time index runs to ~8,805,
so x¹⁰ is ~10³⁹ and the design matrix is numerically unusable — the index
is scaled first. And the series uses split-adjusted closes (the original's
unadjusted closes contain QCOM's 2004 4:1 split as a fake 4x price drop);
the original's in-sample 0.906 was reproduced during the build on raw
closes (0.9068 on the 2021 snapshot), while the adjusted series gives
0.9377 on the same snapshot and 0.9402 on the full series. The variable
was also misnamed (`tsla = yf.Ticker("QCOM")`) — fixed.

## 2. IBM: does EPS explain the price? — yes in-sample, no after 2022

The original built this dataset (88 rows: quarterly EPS estimates + monthly
prices from Alpha Vantage) and drew a scatter plot — then never built the
DNN it was for. The last cell is a stray `layers.Dense` snippet with no
`layers`/`tf` import.

Rebuilt here from Yahoo (month-end closes + analyst EPS estimates at
earnings dates, 99 rows, 2002–2026), with both models actually fit:

| Model | Train R² | Test R² | Test RMSE |
| --- | ---: | ---: | ---: |
| Linear regression | 0.534 | −1.31 | $90.00 |
| MLP (16–8, ReLU, Adam, 300 epochs) | 0.646 | −1.13 | $86.46 |

Correlation between EPS estimate and price is 0.49, and the linear fit is
$20.90 of price per $1 of EPS (intercept $72.24). But the test set is the
last 20 months (2023–2026), when IBM re-rated from ~$130 to ~$258 while
EPS estimates barely moved — the EPS→price relationship estimated on
2002–2022 does not transfer across that regime break. One feature cannot
carry a valuation regime change. The MLP is barely better than linear.

Also fixed: the original's price column came from `iloc[2]` of the Alpha
Vantage monthly frame (the row it labelled "low"), but its saved values
match neither the monthly low nor the monthly close exactly (Oct 2021:
original 124.62 vs Yahoo close 119.60 / low 119.14; Sep 2021 matches to 4
cents). The rebuild uses month-end closes explicitly.

## 3. Multi-ticker MLP: 4 closes → 5th close (notebook 061)

The original never ran (`import quandl` killed its single 6,113-character
cell), so there are no original numbers to compare against — everything
below is from the rebuild's own run. Architecture kept from the original:
4 inputs, four Dense(10, ReLU) layers, 1 linear output, Adam lr 0.01, MSE,
1,000 epochs, per ticker. Train 2016-06-13 → 2018-06-08 (498 windows),
test 2018-06-11 → 2018-11-30 (122 windows).

| Ticker | Test RMSE | Naive RMSE | Directional acc. | Mean rel. acc. | Final train loss | Final val loss |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| GIS | $0.56 | $0.52 | 53.3% | 0.988 | 0.00070 | 0.00083 |
| NKE | $1.35 | $1.17 | 49.2% | 0.986 | 0.00092 | 0.00340 |
| GS | $2.97 | $2.78 | 45.1% | 0.989 | 0.00057 | 0.00069 |
| IBM | $4.42 | $1.36 | 51.6% | 0.968 | 0.00197 | 0.02722 |
| AAPL | $0.99 | $0.87 | 53.3% | 0.985 | 0.00037 | 0.00162 |

The model loses to the naive baseline ("tomorrow's close = today's close")
on **every ticker**, and directional accuracy is 45–53% — a coin flip.
The "mean relative accuracy" (~0.97–0.99) looks good only because daily
moves are small relative to price; it flatters any model that predicts
close to yesterday's price, including the naive one. IBM is the worst case:
test RMSE 3.2x the naive baseline, with a 14x train/val loss gap — the
1,000-epoch run memorised the training period (which includes IBM's 2018
slide) and failed hardest out of sample. Four closes contain almost no
signal about the fifth; this is the expected result for price-only
next-day prediction, and it is reported as such.

## 4. LSTM next-day close, QCOM (notebook 052 — rebuilt, not copied)

The original was a copied tutorial demo ("Copy of Demo — Predicting Stock
Prices with LSTM") with someone else's hard-coded Alpha Vantage key, so it
is **not reproduced here**. This is a from-scratch rebuild of the same idea
(2-layer LSTM, 20-day window, next-day close) with original code, Yahoo
data (no key), and the tutorial's weaknesses fixed: a real 70/15/15
chronological test set (the demo had none), a scaler fit on train only
(the demo fit on all data), and dollar metrics instead of normalised MSE.

Data: QCOM adjusted closes from 2016-01-01 (2,746 trading days; 2,726
windows). Architecture: 2-layer LSTM, hidden 32, dropout 0.2, last
timestep's output through a linear head; Adam lr 0.01, StepLR(40, 0.1),
MSE, batch 64, 100 epochs, seed 42.

| Split | n | Test RMSE | Naive RMSE | Directional acc. |
| --- | ---: | ---: | ---: | ---: |
| Train | 1,908 | $2.17 | $2.21 | 53.6% |
| Validation | 409 | $8.72 | $3.72 | 52.8% |
| Test | 409 | $14.81 | $5.66 | 49.6% |

Same story as the MLP, sharper: in-sample the LSTM barely beats "tomorrow
= today" ($2.17 vs $2.21), and out of sample it loses by 2.3–2.6x, with
directional accuracy at a coin flip (49.6% on test). Final train MSE
0.0039 vs validation MSE 0.0563 — a 14x gap: the model memorised the
training regime (2016–2022) and cannot extrapolate to 2023–2026, where
QCOM's level and volatility regime differ and the train-fitted scaler puts
inputs outside the range it was fit on. Next-day prediction for the day
after the data ends: **$165.77** (last close $169.03) — a prediction to
treat as illustrative, not actionable, given the test RMSE of $14.81.

![LSTM test predictions vs actual](results/lstm_test_plot.png)

## What was wrong with the originals — and what changed

| Notebook | Problem | Fix |
| --- | --- | --- |
| 061 | Never ran: `import quandl` kills the single 6,113-char cell; also used dead `pandas_datareader` Yahoo | quandl/pandas_datareader → yfinance; cell split into load/window/scale/model/evaluate |
| 061 | `fit_transform` on the test set (separate scaler fit to test data) | Scalers fit on train only; test is transformed |
| 061 | Weekend gaps patched by duplicating closes (`test_close.insert(60, …)`) | Sliding windows over consecutive trading days |
| 058 | No train/test split; degree-10 in-sample R² presented as a result | Chronological 80/20 split, degrees 1–10, naive baseline |
| 058 | Raw time index to ~8,805 (x¹⁰ ≈ 10³⁹) | Index scaled to [0, 1) |
| 058 | Variable named `tsla` for QCOM; hard-coded extrapolation range | Renamed; extrapolation dropped (it is meaningless — see §1) |
| 020 | DNN never built (stray `Dense` snippet, no import) | Linear baseline + MLP actually fit and evaluated |
| 020 | Hard-coded Alpha Vantage key | Key removed; Yahoo data, no key; Alpha Vantage path kept behind `ALPHA_VANTAGE_API_KEY` |
| 020 | Price column from `iloc[2]` ("low") but values match neither low nor close | Month-end closes, discrepancy documented |
| 052 | Copied tutorial demo with a stranger's Alpha Vantage key | Rebuilt from scratch: original code, yfinance data, no key |
| 052 | No test set; scaler fit on all data (leakage) | 70/15/15 chronological split; scaler fit on train only |
| 052 | Only normalised MSE reported (no dollar meaning) | RMSE/MAE in dollars, directional accuracy, naive baseline |

## Files

| Path | What it is |
| --- | --- |
| `src/data.py` | Yahoo fetchers + CSV caching for every dataset |
| `src/polynomial.py` | QCOM polynomial degrees 1–10 (058) |
| `src/eps_price.py` | IBM EPS → price dataset, linear + MLP (020) |
| `src/multi_ticker_mlp.py` | 5-ticker Keras MLP (061) |
| `src/lstm.py` | QCOM LSTM next-day predictor (052, rebuilt) |
| `notebooks/stock_ml_predictors.ipynb` | Guided tour of all four analyses, executed |
| `scripts/download_data.py` | Re-fetch + verify all datasets |
| `scripts/build_notebook.py` | Rebuilds + executes the notebook |
| `data/` | Cached Yahoo data (7 CSVs) + `data/README.md` |
| `results/` | Degree table, EPS results + scatter, MLP + LSTM results |
| `tests/test_stock_ml.py` | 11 tests (no network, no training) |

## What I'd do next

- The honest next step for all four approaches is **features that are not
  price itself**: returns, volatility, volume, earnings surprises, rates.
  Price-only next-day prediction is a random walk with extra steps.
- Walk-forward validation instead of a single split, for the MLP and LSTM.
- For the EPS model: add buybacks, revenue growth, and a regime indicator,
  or model *returns* around earnings instead of price levels.
