"""Interface shared by every model, so src.evaluation.backtest can run any of them."""


class Model:
    name = "model"
    refit_every = 1      # retrain every N test days
    window = None        # train on the last N days only (None = all history)

    def fit(self, data, train_days):
        """Train on these trading days. Only data known before each day's decision
        point is in `data`, so any trading day before the forecast day is fair game."""
        raise NotImplementedError

    def predict(self, data, days):
        """Forecast for each day: array (len(days), 48) in EUR/MWh."""
        raise NotImplementedError
