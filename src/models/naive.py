"""Naive benchmarks. Every other model should beat these."""

import numpy as np

from src.models.base import Model


class NaiveWeek(Model):
    """Same slot one week earlier (D-7)."""
    name = "naive_week"

    def fit(self, data, train_days):
        return self

    def predict(self, data, days):
        return data.period["isem_da_lag7"].loc[days].to_numpy()


class Naive(Model):
    """The naive benchmark of Lago et al. (2021): D-7 for Monday, Saturday and
    Sunday (trading days), D-1 for Tuesday to Friday."""
    name = "naive"

    def fit(self, data, train_days):
        return self

    def predict(self, data, days):
        lag1 = data.period["isem_da_lag1"].loc[days].to_numpy()
        lag7 = data.period["isem_da_lag7"].loc[days].to_numpy()
        weekly = np.isin(days.dayofweek, [0, 5, 6])[:, None]
        return np.where(weekly, lag7, lag1)
