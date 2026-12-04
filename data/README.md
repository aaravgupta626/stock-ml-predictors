# Data

All data is Yahoo Finance, fetched with yfinance (no API key). Re-fetch with
`scripts/download_data.py`.

## Files

| File | Source | Rows | Range |
| --- | --- | --- | --- |
| `gis_daily_2016_2018.csv` | GIS daily closes, 2016–2018 | 624 | 2016-06-13 → 2018-11-30 |
| `nke_daily_2016_2018.csv` | NKE daily closes, 2016–2018 | 624 | 2016-06-13 → 2018-11-30 |
| `gs_daily_2016_2018.csv` | GS daily closes, 2016–2018 | 624 | 2016-06-13 → 2018-11-30 |
| `ibm_daily_2016_2018.csv` | IBM daily closes, 2016–2018 | 624 | 2016-06-13 → 2018-11-30 |
| `aapl_daily_2016_2018.csv` | AAPL daily closes, 2016–2018 | 624 | 2016-06-13 → 2018-11-30 |
| `qcom_daily_full.csv` | QCOM daily closes, full history | 8,805 | 1991-12-13 → 2026-12-03 |
| `ibm_eps_price.csv` | IBM month-end close + EPS estimate | 99 | 2002-04 → 2026-10 |

## Notes

- **Adjusted closes.** Every price series uses split- and dividend-adjusted
  closes (yfinance `auto_adjust=True`), so the series are continuous
  across splits. The original notebooks used unadjusted closes: notebook
  058's in-sample degree-10 R² of 0.906 was reproduced on raw closes
  (0.9068 on the 2021 snapshot) during the build, but the repo uses
  adjusted closes - on the adjusted 2021 snapshot the same fit gives
  0.9377, and on the full adjusted series 0.9402. The difference is the
  split adjustment (QCOM's 2004 4:1 split makes pre-2004 raw prices ~4x
  too high); adjusted closes are the correct series for modelling.
- **IBM EPS file.** `ibm_eps_price.csv` merges month-end closes with the
  analyst EPS *estimate* at each earnings date (Yahoo's earnings
  calendar, capped at 100 entries - hence 99 rows back to 2002). One row
  per earnings month; months without earnings are not in the file. See
  `src/eps_price.py` for the Alpha Vantage equivalent (needs a key from
  the environment).
- **QCOM history grows.** The QCOM file ends at the download date
  (2026-12-03); re-running `scripts/download_data.py` extends it. The
  polynomial degree table in `results/` was computed on the 8,805-row
  snapshot.
