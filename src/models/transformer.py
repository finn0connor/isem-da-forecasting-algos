"""Transformer for day-ahead prices, after Llorente & Portela (2024).

Two streams, as in the paper:

  1. Price history. The DA prices of the last `history_days` trading days, cut
     into patches of `patch` consecutive half-hours (default 4 = 2 hours, as in
     PatchTST; patch=1 gives one token per half-hour as in the paper but is ~16x
     slower). Each patch token gets a learned time-of-day embedding and a
     days-back embedding. A Transformer encoder runs over these tokens.
  2. Inputs for day D. The day-ahead forecasts for each of D's 48 slots (wind,
     demand, residual load, interconnector availability ...) and the day-level
     inputs (gas, capacity, calendar), each through their own embedding.

mode="concat" (the paper): the encoder output (last token and mean over tokens)
is concatenated with the flattened day-D embeddings and an MLP outputs all 48
prices at once.

mode="cross": instead, one query token per slot of day D (built from that slot's
forecasts) attends to the encoded price history through a Transformer decoder,
and each query is read out as that slot's price. Same inputs, more structure;
worth comparing.
"""

import numpy as np
import torch
from torch import nn

from src.models.neural import TorchModel
from src.scaling import AsinhScaler, InputScaler

N_SLOTS = 48


class PriceTransformer(nn.Module):
    def __init__(self, history_days, n_future, n_daily, d_model=64, n_heads=4,
                 n_layers=2, d_ff=128, dropout=0.1, mode="concat", d_exog=16, patch=4):
        super().__init__()
        if N_SLOTS % patch:
            raise ValueError("patch must divide 48")
        self.mode, self.patch = mode, patch
        per_day = N_SLOTS // patch
        self.price_in = nn.Linear(patch, d_model)
        self.patch_emb = nn.Embedding(per_day, d_model)
        self.slot_emb = nn.Embedding(N_SLOTS, d_model)
        self.day_emb = nn.Embedding(history_days, d_model)
        layer = nn.TransformerEncoderLayer(d_model, n_heads, d_ff, dropout, batch_first=True)
        self.encoder = nn.TransformerEncoder(layer, n_layers)
        tokens = torch.arange(history_days * per_day)
        self.register_buffer("hist_pos", tokens % per_day)
        self.register_buffer("hist_day", tokens // per_day)

        if mode == "concat":
            self.future_in = nn.Linear(n_future, d_exog)
            self.daily_in = nn.Linear(n_daily, d_exog)
            n_head_in = 2 * d_model + N_SLOTS * d_exog + d_exog
            self.head = nn.Sequential(
                nn.Linear(n_head_in, 256), nn.ReLU(), nn.Dropout(dropout), nn.Linear(256, N_SLOTS)
            )
        elif mode == "cross":
            self.future_in = nn.Linear(n_future, d_model)
            self.daily_in = nn.Linear(n_daily, d_model)
            self.register_buffer("day_slots", torch.arange(N_SLOTS))
            dec = nn.TransformerDecoderLayer(d_model, n_heads, d_ff, dropout, batch_first=True)
            self.decoder = nn.TransformerDecoder(dec, n_layers)
            self.head = nn.Linear(d_model, 1)
        else:
            raise ValueError("mode must be 'concat' or 'cross'")

    def forward(self, history, future, daily):
        # history (B, T) ; future (B, 48, C) ; daily (B, k)
        patches = history.reshape(history.shape[0], -1, self.patch)   # (B, T/patch, patch)
        h = self.price_in(patches) + self.patch_emb(self.hist_pos) + self.day_emb(self.hist_day)
        memory = self.encoder(h)                                   # (B, T, d)

        if self.mode == "concat":
            summary = torch.cat([memory[:, -1], memory.mean(dim=1)], dim=-1)
            fut = self.future_in(future).flatten(1)                # (B, 48 * d_exog)
            return self.head(torch.cat([summary, fut, self.daily_in(daily)], dim=-1))

        q = self.future_in(future) + self.slot_emb(self.day_slots) \
            + self.daily_in(daily).unsqueeze(1)                    # (B, 48, d)
        return self.head(self.decoder(q, memory)).squeeze(-1)      # (B, 48)


class Transformer(TorchModel):
    name = "transformer"

    def __init__(self, history_days=7, mode="concat", patch=4, d_model=64, n_heads=4,
                 n_layers=2, d_ff=128, dropout=0.1, **kwargs):
        kwargs.setdefault("lr", 5e-4)
        kwargs.setdefault("max_epochs", 150)
        kwargs.setdefault("patience", 15)
        super().__init__(**kwargs)
        self.history_days, self.mode = history_days, mode
        self.arch = dict(d_model=d_model, n_heads=n_heads, n_layers=n_layers,
                         d_ff=d_ff, dropout=dropout, patch=patch)

    def _future_names(self, data):
        # lagged prices already enter through the history stream
        return [n for n in data.period if "_lag" not in n]

    def fit_inputs(self, data, train_days):
        self.future_names = self._future_names(data)
        fut = np.stack([data.period[n].loc[train_days].to_numpy() for n in self.future_names], -1)
        self.future_scaler = AsinhScaler().fit(fut.reshape(-1, fut.shape[-1]))
        self.daily_scaler = InputScaler(data.binary).fit(data.daily.loc[train_days])
        self.hist_scaler = AsinhScaler(columnwise=False).fit(
            data.y_filled.loc[train_days].to_numpy())

    def inputs(self, data, days):
        hist = self.hist_scaler.transform(data.price_history(days, self.history_days))
        fut = np.stack([data.period[n].loc[days].to_numpy() for n in self.future_names], -1)
        fut = self.future_scaler.transform(fut.reshape(-1, fut.shape[-1])).reshape(fut.shape)
        daily = self.daily_scaler.transform(data.daily.loc[days])
        return tuple(a.astype("float32") for a in (hist, fut, daily))

    def build(self):
        return PriceTransformer(self.history_days, len(self.future_names),
                                len(self.daily_scaler.cols), mode=self.mode, **self.arch)
