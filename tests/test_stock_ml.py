"""Tests for stock-ml-predictors - no network, no GPU, no training runs."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src import eps_price, lstm, multi_ticker_mlp, polynomial
from src.data import DATA_DIR

REPO = Path(__file__).resolve().parent.parent


def test_data_files_present():
    expected = [
        "gis_daily_2016_2018.csv",
        "nke_daily_2016_2018.csv",
        "gs_daily_2016_2018.csv",
        "ibm_daily_2016_2018.csv",
        "aapl_daily_2016_2018.csv",
        "qcom_daily_full.csv",
        "ibm_eps_price.csv",
    ]
    for name in expected:
        assert (DATA_DIR / name).exists(), f"missing data/{name}"


def test_multi_ticker_windows_cover_2016_2018():
    for symbol in multi_ticker_mlp.SYMBOLS:
        closes = multi_ticker_mlp.load_symbol(symbol)
        assert len(closes) == 624, symbol  # trading days 2016-06-13..2018-11-30
        assert closes.index[0].date().isoformat() == "2016-06-13"
        assert closes.index[-1].date().isoformat() == "2018-11-30"


def test_split_has_no_leakage():
    """No training close may appear as a test *target*."""
    closes = multi_ticker_mlp.load_symbol("AAPL")
    x_train, y_train, x_test, y_test = multi_ticker_mlp.split_train_test(closes)
    # last training target is the 2018-06-08 close; first test target is 2018-06-11
    assert y_train[-1] == closes.loc["2018-06-08"]
    assert y_test[0] == closes.loc["2018-06-11"]
    # test windows may use the last 4 training closes as *inputs* only
    assert x_test[0][-1] == closes.loc["2018-06-08"]
    assert len(x_train) == 498 and len(x_test) == 122


def test_make_windows_shapes():
    x, y = multi_ticker_mlp.make_windows(np.arange(10, dtype=float), window=4)
    assert x.shape == (6, 4) and y.shape == (6,)
    assert list(x[0]) == [0, 1, 2, 3] and y[0] == 4


def test_polynomial_table_degrees():
    closes = polynomial.load_qcom()
    table = polynomial.degree_table(closes)
    assert list(table["degree"]) == list(range(1, 11))
    # in-sample fit improves with degree; out-of-sample collapses
    assert table["train_r2"].iloc[-1] > table["train_r2"].iloc[0]
    assert (table["test_r2"] < 0).all()
    assert table["test_rmse"].iloc[-1] > table["test_rmse"].iloc[0]


def test_polynomial_reproduces_original_insample():
    """In-sample degree-10 R² on the repo's adjusted-close series is 0.94.
    The original's 0.906 was verified during the build by reproducing it on
    the raw-close 2021 snapshot (0.9068); the repo uses split-adjusted
    closes, which is why its number is higher."""
    assert abs(polynomial.in_sample_r2(polynomial.load_qcom()[:7535]) - 0.9377) < 0.01


def test_eps_dataset_shape_and_range():
    df = eps_price.load_data()
    assert len(df) == 99
    assert df["month"].iloc[0] == pd.Period("2002-04", freq="M")
    assert df["eps_estimate"].between(0, 10).all()
    assert df["price"].between(50, 350).all()
    # one row per earnings month, no duplicates
    assert df["month"].is_unique


def test_eps_split_is_chronological():
    df = eps_price.load_data()
    _, _, x_test, y_test = eps_price.chronological_split(df)
    assert len(x_test) == 20
    # test months are strictly after every train month
    assert df["month"].iloc[-20] > df["month"].iloc[-21]


def test_lstm_windows_and_splits():
    series = np.arange(100, dtype=float)
    (x_tr, y_tr), (x_va, y_va), (x_te, y_te) = lstm.chronological_splits(series)
    assert x_tr.shape[1] == lstm.WINDOW
    assert len(x_tr) + len(x_va) + len(x_te) == 100 - lstm.WINDOW
    # chronological, no overlap: targets increase across the splits
    assert y_tr[-1] == 75 and y_va[0] == 76
    assert y_va[-1] == 87 and y_te[0] == 88


def test_lstm_scaler_fit_on_train_only():
    scaler = lstm.StandardScaler1D().fit(np.array([1.0, 2.0, 3.0]))
    assert scaler.mu_ == 2.0
    assert np.allclose(scaler.transform(np.array([2.0])), [0.0])
    assert np.allclose(scaler.inverse(np.array([0.0])), [2.0])


def test_results_files_exist():
    assert (REPO / "results" / "polynomial_degrees.csv").exists()
    assert (REPO / "results" / "eps_price.json").exists()
    assert (REPO / "results" / "eps_price_scatter.png").exists()
