# isem-da-forecasting-algos

While working on my thesis on imbalance price forecasting, I experimented with different forecasting methods for the I-SEM day-ahead (DA) price, from simple benchmarks to transformers, on one leak-free set-up and one test year.

## The forecasting problem

- **Target:** the I-SEM DA price for each half-hour of trading day D (23:00 D-1 to 23:00 D).
- **Decision point:** 10:15 D-1, 45 minutes before the 11:00 DA gate closure. Every
  input is something known at that time.
- **Test period:** 1 Oct 2025 to 30 Sep 2026, the first year of the 30-minute DA
  (it was hourly before). Models are retrained on a rolling basis through the test
  year, using only trading days before the one being forecast.

## Data

The data is not included in this repo. The code reads a processed dataset of
half-hourly market data (`master.parquet`), whose location is set in
`config/paths.py` or through the `THESIS_DATA` environment variable.

Inputs (`config/market.py`):

| Group | Inputs | Known at 10:15 D-1 because |
|---|---|---|
| Lagged prices | I-SEM DA for D-1, D-2, D-7; GB DA for D-1 | Those auctions cleared on D-2 or earlier |
| Forecasts for D | Wind (probabilistic p10/p50/p90 and TSO), demand, interconnector import/export availability, capacity by fuel | The latest forecast issued before 10:15 D-1 is used |
| Derived | Residual load, wind spread, daily summaries | Built from the above |
| Daily | Gas day-ahead and week-ahead, GBP/EUR | Value at 10:00 on D-2 (safe until publication times are checked) |
| Calendar | Day of week, ROI/NI holidays, season | |

Not yet included: carbon (EUA) prices, and GB DA prices for day D itself
(`USE_GB_DA_SAME_DAY`, off until the GB auction publication time is confirmed
against the 10:15 decision point).

## Models

| Notebook | Model | Notes |
|---|---|---|
| `00_data_check` | - | Target, inputs, leakage checks |
| `01_naive` | Naive (Lago et al.), naive D-7 | Reference for rMAE |
| `02_lear` | LEAR | One LASSO per slot; the standard benchmark |
| `03_lightgbm` | LightGBM | Trees on one row per day and slot |
| `04_dnn` | DNN | Lago et al.'s two-layer network |
| `05_nbeatsx_tft` | NBEATSx, TFT | Through `neuralforecast`; best run on a GPU |
| `06_transformer` | Transformer | After Llorente & Portela (2024); `concat` and `cross` modes |
| `07_comparison` | All | Metrics, Diebold-Mariano tests, error by slot and month, ensemble |

Each notebook saves its test-year forecast to `results/<name>.parquet`
(gitignored); `07_comparison` reads them all.

## Layout

    config/
      paths.py        where the data is on each machine
      market.py       timing, target, test period, inputs
    src/
      data.py         half-hourly data -> trading days x 48 slots, leak-free inputs
      scaling.py      asinh price transform
      evaluation.py   rolling backtest, metrics, Diebold-Mariano test
      plots.py
      models/         naive, lear, lgbm, dnn, transformer, neural (shared training loop), nf_models
    notebooks/        one per model, then the comparison
    results/          saved forecasts (gitignored)

## Setup (Windows)

    setup.bat
    .venv\Scripts\activate
    jupyter lab

For a GPU, install the CUDA build of PyTorch afterwards (see pytorch.org).
`neuralforecast` (notebook 05 only) pulls in a lot. If it fails to install, remove
it from `requirements.txt`; everything else works without it.

## References
