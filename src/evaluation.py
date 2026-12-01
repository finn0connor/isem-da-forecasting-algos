"""Rolling backtest, error metrics and the Diebold-Mariano test.

Every model follows the same interface (src/models/base.py):

    model.fit(data, train_days)     train on these trading days only
    model.predict(data, days)       -> array (len(days), 48) in EUR/MWh

backtest() walks through the test period. On a refit day D it trains on every
trading day before D (all of which have cleared by the decision point for D),
then forecasts D and the following days up to the next refit with that model.
"""

import time

import numpy as np
import pandas as pd
from scipy import stats

from config import market as M
from config.paths import RESULTS_DIR


# ============================================================================
# Backtest
# ============================================================================
def backtest(model, data, start=M.TEST_START, end=M.TEST_END, refit_every=None,
             window=None, verbose=True):
    """Forecasts for every trading day from start to end, as days x 48 (EUR/MWh).

    refit_every  retrain every N test days (default: the model's own setting)
    window       train on the last N days only (default: the model's own; None = all history)
    """
    refit_every = refit_every or getattr(model, "refit_every", 1)
    window = window if window is not None else getattr(model, "window", None)
    test_days = data.select(start, end)
    preds, t0, next_report = [], time.time(), 0.25

    for i in range(0, len(test_days), refit_every):
        block = test_days[i:i + refit_every]
        first = block[0]
        train = data.days[data.days < first]
        if window:
            train = train[train >= first - pd.Timedelta(days=window)]
        model.fit(data, train)
        preds.append(model.predict(data, block))
        # progress at 25%, 50%, 75% and 100% only (one line each)
        done = i + len(block)
        if verbose and done / len(test_days) >= next_report - 1e-9:
            print(f"  {model.name}: {done}/{len(test_days)} days "
                  f"({time.time() - t0:.0f} s)", flush=True)
            while next_report <= done / len(test_days) + 1e-9:
                next_report += 0.25
    return pd.DataFrame(np.vstack(preds), index=test_days, columns=data.y.columns)


# ============================================================================
# Saving forecasts (so the comparison notebook can read every model's output)
# ============================================================================
def save_forecast(name, forecast):
    RESULTS_DIR.mkdir(exist_ok=True)
    f = forecast.copy()
    f.columns = [str(c) for c in f.columns]
    f.to_parquet(RESULTS_DIR / f"{name}.parquet")


def load_forecasts(names=None):
    out = {}
    for path in sorted(RESULTS_DIR.glob("*.parquet")):
        if names is None or path.stem in names:
            f = pd.read_parquet(path)
            f.columns = [int(c) for c in f.columns]
            out[path.stem] = f
    return out


# ============================================================================
# Metrics
# ============================================================================
def _align(y, pred):
    y = y.loc[pred.index]
    mask = y.notna().to_numpy()  # the missing March hour is not scored
    return y.to_numpy()[mask], pred.to_numpy()[mask], mask


def peak_mask(columns):
    """Slots whose local start time falls in PEAK_HOURS."""
    start = [((M.DAY_START_HOUR + s // 2) % 24) for s in columns]
    lo, hi = M.PEAK_HOURS
    return np.array([lo <= h < hi for h in start])


def metrics(y, pred, naive=None):
    """Point-forecast errors in EUR/MWh.

    rMAE        MAE relative to the naive forecast over the same days (< 1 beats it)
    peak MAE    17:00-20:00 local
    top 5% MAE  periods where the actual price is in the top 5% of the test period
    bottom 5%   periods where it is in the bottom 5% (low / negative prices)
    """
    yt, pt, mask = _align(y, pred)
    err = pt - yt
    out = {
        "MAE": np.mean(np.abs(err)),
        "RMSE": np.sqrt(np.mean(err ** 2)),
        "sMAPE %": 100 * np.mean(2 * np.abs(err) / (np.abs(yt) + np.abs(pt) + 1e-9)),
        "bias": np.mean(err),
    }
    if naive is not None:
        _, nt, _ = _align(y, naive.loc[pred.index])
        out["rMAE"] = out["MAE"] / np.mean(np.abs(nt - yt))

    peak = np.broadcast_to(peak_mask(pred.columns), mask.shape)[mask]
    out["peak MAE"] = np.mean(np.abs(err[peak]))
    hi, lo = np.quantile(yt, [0.95, 0.05])
    out["top 5% MAE"] = np.mean(np.abs(err[yt >= hi]))
    out["bottom 5% MAE"] = np.mean(np.abs(err[yt <= lo]))
    return out


def summary(y, forecasts, naive="01_naive"):
    """Metrics table for a dict {name: forecast}, best MAE first."""
    ref = forecasts.get(naive)
    rows = {name: metrics(y, f, ref) for name, f in forecasts.items()}
    return pd.DataFrame(rows).T.sort_values("MAE").round(3)


def error_by_slot(y, forecasts):
    """MAE per half-hour slot, one column per model."""
    out = {}
    for name, f in forecasts.items():
        out[name] = (f - y.loc[f.index]).abs().mean()
    return pd.DataFrame(out)


# ============================================================================
# Diebold-Mariano test (multivariate version, Ziel & Weron 2018 / Lago et al. 2021)
# ============================================================================
def dm_test(y, pred_a, pred_b, norm=1):
    """p-value for H0: forecast B is not more accurate than forecast A.

    The daily loss differential is the mean over the day's slots of |e_A|^norm - |e_B|^norm.
    A small p-value (< 0.05) means B is significantly more accurate than A.
    """
    days = pred_a.index.intersection(pred_b.index)
    yy = y.loc[days].to_numpy()
    ea = np.abs(pred_a.loc[days].to_numpy() - yy) ** norm
    eb = np.abs(pred_b.loc[days].to_numpy() - yy) ** norm
    d = np.nanmean(ea, axis=1) - np.nanmean(eb, axis=1)
    stat = d.mean() / (d.std(ddof=1) / np.sqrt(len(d)))
    return 1 - stats.norm.cdf(stat)


def dm_matrix(y, forecasts, norm=1):
    """p-values for every pair: row = A, column = B. Small = column beats row."""
    names = list(forecasts)
    out = pd.DataFrame(np.nan, index=names, columns=names)
    for a in names:
        for b in names:
            if a != b:
                out.loc[a, b] = dm_test(y, forecasts[a], forecasts[b], norm)
    return out
