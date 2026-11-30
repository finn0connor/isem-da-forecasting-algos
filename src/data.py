"""Load master.parquet and lay it out as one row per trading day.

Everything a model may use for trading day D is what was known at the DA decision
point, 10:15 D-1 (see config/market.py):

    data = load_data()
    data.y                  trading days x 48 slots, the DA price (NaN where the slot did not exist)
    data.period["wind_p50"] trading days x 48 slots, a period-level input
    data.daily              trading days x k, day-level inputs
    data.wide(days)         all inputs flattened to one row per day (LEAR, DNN)
    data.long(days)         one row per day and slot (LightGBM)
    data.tensors(days)      arrays shaped (days, 48, channels) and (days, k) (transformer)

Slot s covers local time 23:00 + 30*s minutes. Clock-change days: the missing
hour in March is NaN in y (and not scored), the repeated hour in October is averaged.
"""

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from config import market as M
from config.paths import MASTER

SLOTS = list(range(M.N_SLOTS))


# ============================================================================
# Reshaping
# ============================================================================
def slot_of(local_times):
    """Half-hour slot within the trading day (0 = 23:00-23:30 local)."""
    hour = (local_times.hour - M.DAY_START_HOUR) % 24
    return hour * 2 + local_times.minute // 30


def to_slots(master, column):
    """One column of master.parquet as trading days x 48 slots."""
    df = pd.DataFrame({
        "trading_day": pd.to_datetime(master["trading_day"]),
        "slot": slot_of(master["time_ist"].dt),
        "value": master[column].to_numpy(),
    })
    # groupby-mean averages October's repeated hour onto its slot
    wide = df.groupby(["trading_day", "slot"])["value"].mean().unstack("slot")
    return wide.reindex(columns=SLOTS)


def lag_days(frame, days, k):
    """Value of `frame` k trading days earlier, aligned to `days`."""
    out = frame.reindex(days - pd.Timedelta(days=k))
    out.index = days
    return out


def at_local_time(master, column, hour, minute=0):
    """A daily series: the value held at hh:mm local time on each calendar date."""
    t = master["time_ist"]
    pick = (t.dt.hour == hour) & (t.dt.minute == minute)
    s = pd.Series(master.loc[pick, column].to_numpy(),
                  index=pd.to_datetime(t[pick].dt.date))
    return s[~s.index.duplicated()]


def fill_within_day(frame):
    """Fill gaps along the slots of each day, then carry over from the day before."""
    return frame.interpolate(axis=1, limit_direction="both").ffill()


# ============================================================================
# The dataset
# ============================================================================
@dataclass
class DayData:
    y: pd.DataFrame                 # target, NaN where a slot did not exist
    period: dict                    # name -> trading days x 48
    daily: pd.DataFrame             # trading days x k
    binary: list = field(default_factory=list)  # daily columns that are 0/1 (not scaled)
    price_all: pd.DataFrame = None  # target over the whole master file, for history lookups

    @property
    def days(self):
        return self.y.index

    @property
    def y_filled(self):
        """Target with the missing March hour interpolated, for training only."""
        return self.y.interpolate(axis=1, limit_direction="both")

    def select(self, start=None, end=None):
        return self.days[(self.days >= pd.Timestamp(start or self.days[0]))
                         & (self.days <= pd.Timestamp(end or self.days[-1]))]

    # ---------------------------------------------------------------- layouts
    def wide(self, days):
        """One row per day: every period input as name_s0..name_s47, then daily inputs."""
        parts = []
        for name, frame in self.period.items():
            f = frame.loc[days]
            f.columns = [f"{name}_s{s}" for s in SLOTS]
            parts.append(f)
        parts.append(self.daily.loc[days])
        return pd.concat(parts, axis=1)

    def long(self, days):
        """One row per day and slot: that slot's period inputs plus the daily inputs."""
        cols = {name: frame.loc[days].to_numpy().ravel() for name, frame in self.period.items()}
        n = len(days)
        idx = pd.MultiIndex.from_product([days, SLOTS], names=["trading_day", "slot"])
        out = pd.DataFrame(cols, index=idx)
        out["slot"] = np.tile(SLOTS, n)
        daily = self.daily.loc[days].to_numpy().repeat(M.N_SLOTS, axis=0)
        out[list(self.daily.columns)] = daily
        return out

    def tensors(self, days):
        """(days, 48, channels) period inputs and (days, k) daily inputs, as float32."""
        period = np.stack([f.loc[days].to_numpy() for f in self.period.values()], axis=-1)
        return period.astype("float32"), self.daily.loc[days].to_numpy().astype("float32")

    def price_history(self, days, n_days):
        """DA prices of the n_days trading days before each day: (days, n_days * 48),
        oldest first. All of these have cleared by the decision point."""
        y = self.price_all
        lags = [lag_days(y, days, k).to_numpy() for k in range(n_days, 0, -1)]
        return np.concatenate(lags, axis=1).astype("float32")


def calendar(days):
    import holidays
    years = range(days.min().year, days.max().year + 1)
    hol = set(holidays.country_holidays("IE", years=years)) \
        | set(holidays.country_holidays("GB", subdiv="NIR", years=years))
    cal = pd.DataFrame(index=days)
    for d in range(7):
        cal[f"dow_{d}"] = (days.dayofweek == d).astype(float)
    cal["holiday"] = np.isin(days.date, list(hol)).astype(float)
    doy = 2 * np.pi * days.dayofyear / 365.25
    cal["season_sin"], cal["season_cos"] = np.sin(doy), np.cos(doy)
    return cal


def load_data(start=M.FIRST_DAY, end=M.TEST_END, master_path=MASTER):
    master = pd.read_parquet(master_path)
    if not isinstance(master["time_ist"].dtype, pd.DatetimeTZDtype):
        master["time_ist"] = pd.to_datetime(master["time_utc"], utc=True).dt.tz_convert(M.LOCAL_TZ)

    y = to_slots(master, M.TARGET)
    price_all = fill_within_day(y)
    days = y.index[(y.index >= pd.Timestamp(start)) & (y.index <= pd.Timestamp(end))]
    y = y.loc[days]

    period = {}
    # lagged prices (all cleared by the decision point)
    for name, (col, lags) in M.PRICE_LAGS.items():
        frame = fill_within_day(to_slots(master, col))
        for k in lags:
            period[f"{name}_lag{k}"] = lag_days(frame, days, k)
    if M.USE_GB_DA_SAME_DAY:
        period["gb_da_d"] = fill_within_day(to_slots(master, M.PRICE_LAGS["gb_da"][0])).loc[days]

    # day-ahead forecasts for day D (already cut at the decision point in master)
    for name, col in M.FORECASTS.items():
        period[name] = fill_within_day(to_slots(master, col)).reindex(days)
    imp = sum(to_slots(master, c).fillna(0) for c in M.IMPORT_AVAIL)
    exp = sum(to_slots(master, c).fillna(0) for c in M.EXPORT_AVAIL)
    period["import_avail"] = imp.reindex(days)
    period["export_avail"] = exp.reindex(days)
    period["residual_load"] = period["demand"] - period["wind_p50"]
    period["wind_spread"] = period["wind_p90"] - period["wind_p10"]
    period = {k: v.ffill().bfill() for k, v in period.items()}

    daily = pd.DataFrame(index=days)
    for name, col in M.CAPACITY_FORECASTS.items():
        daily[name] = to_slots(master, col).reindex(days).mean(axis=1)
    for name, col in M.DAILY.items():
        s = at_local_time(master, col, 10).sort_index().ffill()
        daily[name] = lag_days(s.to_frame(), days, M.DAILY_LAG_DAYS).iloc[:, 0]
    # day-level summaries of the period inputs (the shape of the day)
    daily["isem_da_lag1_mean"] = period["isem_da_lag1"].mean(axis=1)
    daily["isem_da_lag1_max"] = period["isem_da_lag1"].max(axis=1)
    daily["isem_da_lag1_min"] = period["isem_da_lag1"].min(axis=1)
    daily["wind_p50_mean"] = period["wind_p50"].mean(axis=1)
    daily["residual_load_max"] = period["residual_load"].max(axis=1)
    daily["residual_load_min"] = period["residual_load"].min(axis=1)
    daily = daily.ffill().bfill()
    cal = calendar(days)
    daily = pd.concat([daily, cal], axis=1)
    binary = [c for c in cal.columns if c.startswith("dow_") or c == "holiday"]

    return DayData(y=y, period=period, daily=daily, binary=binary, price_all=price_all)
