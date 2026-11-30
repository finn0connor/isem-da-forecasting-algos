# da-forecasting-algos

While conducting my thesis on imbalance price forecasting, I decided to experiment with a few different forecasting methods for the I-SEM day-ahead (DA) price, from simple benchmarks to transformers, on one leak-free set-up and one test year.

## The forecasting problem

- **Target:** the I-SEM DA price for each half-hour of trading day D (23:00 D-1 to 23:00 D).
- **Decision point:** 10:15 D-1, 45 minutes before the 11:00 DA gate closure. Every
  input is something known at that time.
- **Test period:** 1 Oct 2025 to 30 Sep 2026, the first year of the 30-minute DA
  (it was hourly before). Models are retrained on a rolling basis through the test
  year, using only trading days before the one being forecast.

## Data

Reads `thesis-data/processed/master.parquet`, built by `foc-masters-thesis`
(`python -m src.data_prep` there). The data folder is found the same way as in the
thesis repo (`config/paths.py`): by Windows username, or from the `THESIS_DATA`
environment variable.

Inputs (`config/market.py`):

| Group | Inputs | Known at 10:15 D-1 because |
|---|---|---|
| Lagged prices | I-SEM DA for D-1, D-2, D-7; GB DA (N2EX) for D-1 | Those auctions cleared on D-2 or earlier |
| Forecasts for D | Wind (Meteologica p10/p50/p90, EirGrid), demand (Meteologica), interconnector import/export availability, capacity by fuel | `forecasts/fc_da` holds the latest version issued before 10:15 D-1 |
| Derived | Residual load, wind spread, daily summaries | Built from the above |
| Daily | NBP gas day-ahead and week-ahead, GBP/EUR | Value at 10:00 on D-2 (safe until publication times are checked) |
| Calendar | Day of week, ROI/NI holidays, season | |

Not yet included: EUA carbon (to add in `config/market.py` once pulled), and GB DA
prices for day D itself (`USE_GB_DA_SAME_DAY`, off until the GB auction publication
time is confirmed against the 10:15 decision point).

## Models

| Notebook | Model | Notes |
|---|---|---|
| `00_data_check` | - | Target, inputs, leakage checks |
| `01_naive` | Naive (Lago et al.), naive D-7 | Reference for rMAE |
| `02_lear` | LEAR | One LASSO per slot; the standard benchmark |
| `03_lightgbm` | LightGBM | Trees on one row per day and slot |
| `04_dnn` | DNN | Lago et al.'s two-layer network |
| `05_nbeatsx_tft` | NBEATSx, TFT | Through `neuralforecast`; slow on CPU |
| `06_transformer` | Transformer | After Llorente & Portela (2024); `concat` and `cross` modes |
| `07_comparison` | All | Metrics, Diebold-Mariano tests, error by slot and month, ensemble |

Each notebook saves its test-year forecast to `results/<name>.parquet`
(gitignored); `07_comparison` reads them all.

## Layout

```
config/
  paths.py        where thesis-data is on each machine
  market.py       timing, target, test period, inputs
src/
  data.py         master.parquet -> trading days x 48 slots, leak-free inputs
  scaling.py      asinh price transform
  evaluation.py   rolling backtest, metrics, Diebold-Mariano test
  plots.py
  models/         naive, lear, lgbm, dnn, transformer, neural (shared training loop), nf_models
notebooks/        one per model, then the comparison
results/          saved forecasts (gitignored)
```

## Setup (Windows)

```
setup.bat
.venv\Scripts\activate
jupyter lab
```

`neuralforecast` (notebook 05 only) pulls in a lot. If it fails to install, remove
it from `requirements.txt`; everything else works without it.

## References

- Lago, Marcjasz, De Schutter & Weron (2021). Forecasting day-ahead electricity prices: a review of state-of-the-art algorithms, best practices and an open-access benchmark. *Applied Energy* 293.
- Uniejewski, Weron & Ziel (2018). Variance stabilizing transformations for electricity spot price forecasting. *IEEE Trans. Power Systems* 33(2).
- Olivares, Challu, Marcjasz, Weron & Dubrawski (2023). Neural basis expansion analysis with exogenous variables: forecasting electricity prices with NBEATSx. *Int. J. Forecasting* 39(2).
- Llorente & Portela (2024). A Transformer approach for electricity price forecasting. arXiv:2403.16108.
- Lim, Arik, Loeff & Pfister (2021). Temporal Fusion Transformers for interpretable multi-horizon time series forecasting. *Int. J. Forecasting* 37(4).
- Harkin & Liu (2024). Forecasting day-ahead electricity prices in the Integrated Single Electricity Market. arXiv:2408.05628.
- O'Connor, Collins, Prestwich & Visentin (2024). Electricity price forecasting in the Irish balancing market. *Energy Strategy Reviews* 54.
