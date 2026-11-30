"""NBEATSx and the Temporal Fusion Transformer (TFT) through Nixtla's neuralforecast.

neuralforecast works on one long, evenly spaced series, so the trading days are
laid end to end as 48 slots each on a stand-in 30-minute clock (clock-change days
then line up like any other day). The horizon is 48 slots = one trading day, and
cross_validation() forecasts each test day from the history before it, refitting
every `refit_every` days.

Inputs known for day D at the decision point go in as future exogenous inputs:
the day-ahead forecasts per slot and the day-level inputs repeated on every slot.
The lagged prices are not needed as inputs: the models see the price history itself.

These models are heavier to install (torch, pytorch-lightning, ray); this file is
only imported by notebook 05.
"""

import numpy as np
import pandas as pd

from config import market as M

CLOCK_START = pd.Timestamp("2000-01-01")


def long_frame(data, end=M.TEST_END):
    """unique_id / ds / y plus future inputs, one row per slot, up to `end`."""
    days = data.days[data.days <= pd.Timestamp(end)]
    n = len(days)
    df = pd.DataFrame({
        "unique_id": "isem_da",
        "ds": CLOCK_START + pd.to_timedelta(np.arange(n * 48) * 30, unit="min"),
        "y": data.y_filled.loc[days].to_numpy().ravel(),
    })
    futr = [k for k in data.period if "_lag" not in k]
    for k in futr:
        df[k] = data.period[k].loc[days].to_numpy().ravel()
    for c in data.daily.columns:
        df[c] = data.daily.loc[days, c].to_numpy().repeat(48)
    df["slot"] = np.tile(np.arange(48), n)
    exog = futr + list(data.daily.columns) + ["slot"]
    return df, exog, days


def run(model_name, data, start=M.TEST_START, end=M.TEST_END, refit_every=30,
        input_days=7, max_steps=1000, seed=0, **model_kwargs):
    """Forecasts for every test day as days x 48 (EUR/MWh)."""
    from neuralforecast import NeuralForecast
    from neuralforecast.models import NBEATSx, TFT

    df, exog, days = long_frame(data, end)
    test_days = data.select(start, end)
    n_windows = len(test_days)

    common = dict(h=48, input_size=input_days * 48, futr_exog_list=exog,
                  scaler_type="robust", max_steps=max_steps, random_seed=seed,
                  early_stop_patience_steps=10, val_check_steps=50,
                  enable_progress_bar=False, enable_model_summary=False)
    common.update(model_kwargs)
    if model_name == "nbeatsx":
        model = NBEATSx(**common)
    elif model_name == "tft":
        model = TFT(**common)
    else:
        raise ValueError("model_name must be 'nbeatsx' or 'tft'")

    nf = NeuralForecast(models=[model], freq="30min")
    # refit=k retrains every k windows; each window is one trading day (step 48)
    cv = nf.cross_validation(df, n_windows=n_windows, step_size=48,
                             val_size=48 * 60, refit=refit_every)
    col = [c for c in cv.columns if c not in ("unique_id", "ds", "cutoff", "y")][0]
    pred = cv[col].to_numpy().reshape(n_windows, 48)
    return pd.DataFrame(pred, index=test_days, columns=data.y.columns)
