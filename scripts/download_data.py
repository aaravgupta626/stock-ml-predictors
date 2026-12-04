"""Re-download all stock-ml-predictors datasets from Yahoo Finance and verify them.

Caches go to data/ (see src/data.py for what each file is). Verification is
by row count and date range - Yahoo history grows over time, so the checks
are "at least as many rows as the bundled copy, same first date", not an
exact md5 (the bundled files are snapshots, not frozen).
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src import data as data_mod

EXPECTED = {
    "gis_daily_2016_2018.csv": (624, "2016-06-13", "2018-11-30"),
    "nke_daily_2016_2018.csv": (624, "2016-06-13", "2018-11-30"),
    "gs_daily_2016_2018.csv": (624, "2016-06-13", "2018-11-30"),
    "ibm_daily_2016_2018.csv": (624, "2016-06-13", "2018-11-30"),
    "aapl_daily_2016_2018.csv": (624, "2016-06-13", "2018-11-30"),
    "qcom_daily_full.csv": (8805, "1991-12-13", None),  # grows: only check minimum
    "ibm_eps_price.csv": (99, "2002-04", "2026-10"),
}


def main() -> int:
    print("fetching from Yahoo Finance (no API key needed)...")
    try:
        written = data_mod.save_all()
    except Exception as exc:  # noqa: BLE001 - report and keep old files
        print(f"download failed: {exc}", file=sys.stderr)
        return 1
    ok = True
    for name, (min_rows, first, last) in EXPECTED.items():
        import pandas as pd

        path = data_mod.DATA_DIR / name
        df = pd.read_csv(path, index_col=0)
        n = len(df)
        first_ok = str(df.index[0])[:10] == first
        last_ok = last is None or str(df.index[-1])[:10] == last
        good = n >= min_rows and first_ok and last_ok
        ok &= good
        print(f"  {'OK ' if good else 'FAIL'} {name}: {n} rows, "
              f"{str(df.index[0])[:10]} -> {str(df.index[-1])[:10]}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
