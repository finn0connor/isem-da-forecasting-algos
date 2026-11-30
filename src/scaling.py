"""Variance-stabilising transform for prices (Uniejewski, Weron & Ziel, 2018).

    z = (x - median) / MAD,   x' = asinh(z)

asinh behaves like a straight line near zero and like a log for large values, so
the 2022 gas-crisis prices and negative prices both stay in a range a model can
fit. The median and MAD come from the training window only.
"""

import numpy as np


class AsinhScaler:
    def __init__(self, columnwise=True):
        self.columnwise = columnwise

    def fit(self, x):
        x = np.asarray(x, dtype=float)
        axis = 0 if self.columnwise else None
        self.median = np.nanmedian(x, axis=axis)
        mad = np.nanmedian(np.abs(x - self.median), axis=axis) / 0.6745  # ~std for normal data
        self.mad = np.where(mad > 0, mad, 1.0)
        return self

    def transform(self, x):
        return np.arcsinh((np.asarray(x, dtype=float) - self.median) / self.mad)

    def inverse(self, x):
        return np.sinh(np.asarray(x, dtype=float)) * self.mad + self.median

    def fit_transform(self, x):
        return self.fit(x).transform(x)


class InputScaler:
    """asinh-MAD on every input column except 0/1 dummies, which pass through."""

    def __init__(self, binary_columns=()):
        self.binary_columns = set(binary_columns)

    def fit(self, X):
        self.cols = list(X.columns)
        self.mask = np.array([c not in self.binary_columns for c in self.cols])
        self.scaler = AsinhScaler().fit(X.loc[:, self.mask].to_numpy())
        return self

    def transform(self, X):
        out = X[self.cols].to_numpy(dtype=float).copy()
        out[:, self.mask] = self.scaler.transform(out[:, self.mask])
        return out

    def fit_transform(self, X):
        return self.fit(X).transform(X)
