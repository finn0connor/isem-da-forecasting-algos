"""DNN: a feed-forward network with two hidden layers (the Lago et al. 2021 benchmark).

Same inputs as LEAR (every slot of every input, flattened to one row per day),
48 outputs: one per half-hour of trading day D. Lago et al. tune the layer sizes,
dropout and inputs with Bayesian optimisation; here they are arguments to tune
by hand or with optuna.
"""

from torch import nn

from src.models.neural import TorchModel
from src.scaling import InputScaler


class MLP(nn.Module):
    def __init__(self, n_in, hidden, n_out, dropout):
        super().__init__()
        layers, prev = [], n_in
        for h in hidden:
            layers += [nn.Linear(prev, h), nn.ReLU(), nn.Dropout(dropout)]
            prev = h
        layers.append(nn.Linear(prev, n_out))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


class DNN(TorchModel):
    name = "dnn"

    def __init__(self, hidden=(256, 128), dropout=0.2, **kwargs):
        super().__init__(**kwargs)
        self.hidden, self.dropout = hidden, dropout

    def fit_inputs(self, data, train_days):
        self.x_scaler = InputScaler(data.binary).fit(data.wide(train_days))

    def inputs(self, data, days):
        return (self.x_scaler.transform(data.wide(days)).astype("float32"),)

    def build(self):
        return MLP(len(self.x_scaler.cols), self.hidden, 48, self.dropout)
