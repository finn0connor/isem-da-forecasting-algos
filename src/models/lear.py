"""LEAR: LASSO-Estimated AutoRegressive model (Uniejewski et al. 2016; Lago et al. 2021).

One linear model per half-hour slot. Every slot model sees every input (all 48
slots of the lagged prices and forecasts, plus the daily inputs), and the LASSO
penalty picks the few that matter. The penalty is chosen by AIC (LassoLarsIC)
and the coefficients fitted by coordinate-descent LASSO, as in Lago's epftoolbox. Inputs and target are asinh-transformed (src/scaling.py).

Why it matters: it is the standard benchmark in the literature and was the best
model in O'Connor et al.'s Irish balancing market study. If a neural net cannot
beat LEAR, it is not worth its cost.
"""

import warnings

import numpy as np
from joblib import Parallel, delayed
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import Lasso, LassoLarsIC, lasso_path

from src.models.base import Model
from src.scaling import AsinhScaler, InputScaler


def _fit_slot(X, y):
    # As in epftoolbox: LARS + AIC picks the penalty, then coordinate-descent LASSO
    # fits the coefficients. LARS alone blows up on perfectly collinear inputs, which
    # this data has (before Oct 2025 both half-hours of each DA hour are identical).
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        try:
            alpha = LassoLarsIC(criterion="aic", max_iter=2500).fit(X, y).alpha_
        except ValueError:
            # LARS occasionally fails on near-singular windows: pick alpha by AIC
            # along a coordinate-descent path instead
            alpha = _aic_alpha(X, y)
        return Lasso(alpha=alpha, max_iter=5000).fit(X, y)


def _aic_alpha(X, y, n_alphas=40):
    Xc, yc = X - X.mean(axis=0), y - y.mean()
    alphas, coefs, _ = lasso_path(Xc, yc, n_alphas=n_alphas, max_iter=2000)
    n = len(y)
    rss = ((yc[:, None] - Xc @ coefs) ** 2).sum(axis=0)
    aic = n * np.log(rss / n) + 2 * (coefs != 0).sum(axis=0)
    return alphas[np.argmin(aic)]


class LEAR(Model):
    name = "lear"

    def __init__(self, window=728, refit_every=7, n_jobs=-1):
        self.window = window            # Lago et al. use windows of 56 to 1092 days
        self.refit_every = refit_every  # 1 = daily, as in the literature (slower)
        self.n_jobs = n_jobs

    def fit(self, data, train_days):
        X = data.wide(train_days)
        self.x_scaler = InputScaler(data.binary).fit(X)
        Xs = self.x_scaler.transform(X)
        y = data.y_filled.loc[train_days].to_numpy()
        self.y_scaler = AsinhScaler(columnwise=False).fit(y)
        ys = self.y_scaler.transform(y)
        self.models = Parallel(n_jobs=self.n_jobs)(
            delayed(_fit_slot)(Xs, ys[:, s]) for s in range(ys.shape[1])
        )
        return self

    def predict(self, data, days):
        Xs = self.x_scaler.transform(data.wide(days))
        ys = np.column_stack([m.predict(Xs) for m in self.models])
        return self.y_scaler.inverse(ys)

    def selected_inputs(self, data, top=20):
        """How many slot models picked each input: a quick look at what LEAR uses."""
        import pandas as pd
        cols = self.x_scaler.cols
        used = np.vstack([m.coef_ != 0 for m in self.models]).sum(axis=0)
        return pd.Series(used, index=cols).sort_values(ascending=False).head(top)
