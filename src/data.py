"""Data fetching for stock-ml-predictors.

All data comes from Yahoo Finance via yfinance — no API key needed. (The
original notebooks used Alpha Vantage: 020 and 052 carried hard-coded keys,
one of them someone else's. Those keys are gone; nothing in this repo needs
one. The Alpha Vantage fetch path is kept in `src/eps_price.py` as an
opt-in alternative that reads the key from the ALPHA_VANTAGE_API_KEY
environment variable.)

Downloaded data is cached as CSVs in data/ so the analysis runs offline.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import yfinance as yf

DATA_DIR = Path(__file__).resolve().parent.parent / "data"

# Notebook 061: five tickers, train 2016-06-13 -> 2018-06-08,
# test 2018-06-11 -> 2018-11-30 (same windows as the original).
MULTI_TICKER_SYMBOLS = ["GIS", "NKE", "GS", "IBM", "AAPL"]
MULTI_TICKER_TRAIN_END = "2018-06-08"
MULTI_TICKER_TEST_END = "2018-11-30"


def fetch_daily_closes(symbol: str, start: str, end: str) -> pd.Series:
    """Daily adjusted closes for one symbol (index: date)."""
    df = yf.download(symbol, start=start, end=end, progress=False, auto_adjust=True)
    if df.empty:
        raise ValueError(f"no data returned for {symbol} {start}..{end}")
    closes = df["Close"]
    if isinstance(closes, pd.DataFrame):  # multi-ticker download shape
        closes = closes[symbol]
    closes = closes.dropna()
    closes.name = "close"
    return closes


def fetch_multi_ticker() -> dict[str, pd.Series]:
    """Daily closes for the five 061 tickers over the original's window."""
    out = {}
    for symbol in MULTI_TICKER_SYMBOLS:
        out[symbol] = fetch_daily_closes(symbol, "2016-06-13", "2018-12-01")
    return out


def fetch_qcom_history() -> pd.Series:
    """QCOM daily closes, full history (notebook 058)."""
    df = yf.download("QCOM", period="max", progress=False, auto_adjust=True)
    closes = df["Close"]
    if isinstance(closes, pd.DataFrame):
        closes = closes["QCOM"]
    closes = closes.dropna()
    closes.name = "close"
    return closes


def fetch_ibm_monthly() -> pd.DataFrame:
    """IBM month-end closes plus quarterly EPS estimates (notebook 020).

    Prices: month-end closes from Yahoo. EPS: analyst EPS *estimates* at
    each earnings date from Yahoo's earnings calendar — the same concept as
    the original's Alpha Vantage `estimatedEPS`, but fetched without a key.
    Yahoo caps the earnings calendar at 100 entries, so the series runs
    2002-04 -> 2026-10 (99 earnings months).
    """
    ibm = yf.Ticker("IBM")
    hist = ibm.history(period="max", interval="1mo", auto_adjust=False)
    monthly = pd.DataFrame(
        {
            "month": hist.index.tz_localize(None).to_period("M"),
            "price": hist["Close"].to_numpy().flatten(),
        }
    )
    earnings = ibm.get_earnings_dates(limit=100).reset_index()
    earnings = earnings.rename(columns={"Earnings Date": "date"})
    earnings["date"] = pd.to_datetime(earnings["date"]).dt.tz_localize(None)
    earnings = earnings.dropna(subset=["EPS Estimate"])
    earnings["month"] = earnings["date"].dt.to_period("M")
    merged = monthly.merge(
        earnings[["month", "EPS Estimate"]].rename(
            columns={"EPS Estimate": "eps_estimate"}
        ),
        on="month",
        how="inner",
    )
    return merged.sort_values("month").reset_index(drop=True)


def save_all(data_dir: Path = DATA_DIR) -> dict[str, Path]:
    """Fetch every dataset and cache it under data/. Returns paths written."""
    data_dir.mkdir(parents=True, exist_ok=True)
    written = {}
    for symbol, closes in fetch_multi_ticker().items():
        path = data_dir / f"{symbol.lower()}_daily_2016_2018.csv"
        closes.to_csv(path, header=True)
        written[symbol] = path
    qcom = fetch_qcom_history()
    path = data_dir / "qcom_daily_full.csv"
    qcom.to_csv(path, header=True)
    written["QCOM"] = path
    ibm = fetch_ibm_monthly()
    path = data_dir / "ibm_eps_price.csv"
    ibm["month"] = ibm["month"].astype(str)
    ibm.to_csv(path, index=False)
    written["IBM"] = path
    return written


if __name__ == "__main__":
    for name, path in save_all().items():
        print(f"{name}: {path}")
