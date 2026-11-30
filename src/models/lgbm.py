"""LightGBM: gradient-boosted trees on one row per (trading day, slot).

Each row holds that slot's period inputs (lagged prices, wind, demand, residual
load, interconnector availability), the day-level inputs and the slot number,
so a single model learns all 48 slots. The target is asinh-transformed so the
squared-error loss is not dominated by 2022 crisis prices.

Set objective="quantile" and alpha=0.1 / 0.9 for quantile forecasts later.
"""

import lightgbm as lgb
import numpy as np

from src.models.base import Model
from src.scaling import AsinhScaler

DEFAULT_PARAMS = {
    "objective": "regression",
    "learning_rate": 0.03,
    "num_leaves": 63,
    "min_data_in_leaf": 50,
    "feature_fraction": 0.8,
    "bagging_fraction": 0.8,
    "bagging_freq": 1,
    "lambda_l2": 1.0,
    "verbose": -1,
}


class LightGBM(Model):
    name = "lightgbm"

    def __init__(self, window=None, refit_every=7, n_rounds=1500, params=None):
        self.window = window
        self.refit_every = refit_every
        self.n_rounds = n_rounds
        self.params = {**DEFAULT_PARAMS, **(params or {})}

    def fit(self, data, train_days):
        X = data.long(train_days)
        y = data.y_filled.loc[train_days].to_numpy().ravel()
        self.scaler = AsinhScaler(columnwise=False).fit(y)
        train = lgb.Dataset(X, self.scaler.transform(y), categorical_feature=["slot"])
        self.model = lgb.train(self.params, train, num_boost_round=self.n_rounds)
        return self

    def predict(self, data, days):
        pred = self.model.predict(data.long(days))
        return self.scaler.inverse(pred).reshape(len(days), -1)

    def importance(self, top=20):
        import pandas as pd
        gain = self.model.feature_importance("gain")
        imp = pd.Series(gain, index=self.model.feature_name())
        return (imp / imp.sum()).sort_values(ascending=False).head(top)
