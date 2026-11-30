"""Plots used across the notebooks."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from config import market as M


def to_series(frame):
    """Trading days x 48 -> one series on local start times (slot 0 = 23:00 on D-1)."""
    times = [d - pd.Timedelta(hours=24 - M.DAY_START_HOUR) + pd.Timedelta(minutes=30 * s)
             for d in frame.index for s in frame.columns]
    return pd.Series(frame.to_numpy().ravel(), index=pd.DatetimeIndex(times))


def plot_days(y, forecasts, start, n_days=7, ax=None):
    """Actual DA price and each model's forecast over n_days from start."""
    days = y.index[(y.index >= pd.Timestamp(start))][:n_days]
    ax = ax or plt.subplots(figsize=(13, 4))[1]
    to_series(y.loc[days]).plot(ax=ax, color="black", lw=2, label="actual")
    for name, f in forecasts.items():
        to_series(f.loc[f.index.intersection(days)]).plot(ax=ax, lw=1.2, label=name)
    ax.set_ylabel("EUR/MWh")
    ax.set_title(f"I-SEM DA price, {days[0]:%d %b %Y} to {days[-1]:%d %b %Y}")
    ax.legend(ncol=4, fontsize=8)
    return ax


def plot_error_by_slot(table, ax=None):
    """MAE per half-hour slot (output of evaluation.error_by_slot)."""
    ax = ax or plt.subplots(figsize=(13, 4))[1]
    labels = [f"{(M.DAY_START_HOUR + s // 2) % 24:02d}:{30 * (s % 2):02d}" for s in table.index]
    for name in table.columns:
        ax.plot(range(len(table)), table[name], label=name)
    ax.set_xticks(range(0, len(table), 4))
    ax.set_xticklabels(labels[::4])
    ax.set_xlabel("delivery period (local start time)")
    ax.set_ylabel("MAE (EUR/MWh)")
    ax.legend(ncol=4, fontsize=8)
    return ax


def plot_monthly_mae(y, forecasts, ax=None):
    ax = ax or plt.subplots(figsize=(13, 4))[1]
    for name, f in forecasts.items():
        err = (f - y.loc[f.index]).abs().mean(axis=1)
        err.groupby(err.index.to_period("M")).mean().plot(ax=ax, marker="o", label=name)
    ax.set_ylabel("MAE (EUR/MWh)")
    ax.legend(ncol=4, fontsize=8)
    return ax


def plot_scatter(y, forecast, ax=None, title=None):
    ax = ax or plt.subplots(figsize=(5, 5))[1]
    a = y.loc[forecast.index].to_numpy().ravel()
    p = forecast.to_numpy().ravel()
    ok = np.isfinite(a)
    ax.scatter(a[ok], p[ok], s=2, alpha=0.3)
    lim = [min(a[ok].min(), p.min()), max(a[ok].max(), p.max())]
    ax.plot(lim, lim, color="black", lw=1)
    ax.set_xlabel("actual (EUR/MWh)")
    ax.set_ylabel("forecast (EUR/MWh)")
    ax.set_title(title or "")
    return ax
