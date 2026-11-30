"""Training loop shared by the PyTorch models (DNN, transformer).

- Inputs and target are asinh-transformed with statistics from the training days only.
- The last `val_share` of the training days (the most recent) is held out for early
  stopping; the model is then kept at its best validation epoch.
- Loss is L1 (MAE) on the transformed price, which is less driven by single spikes
  than squared error.
- n_seeds > 1 trains several copies with different seeds and averages them
  (ensembling usually helps neural EPF models, as in Lago et al. 2021).
- device="auto" trains on the NVIDIA GPU when PyTorch can see one (a CUDA build of
  torch is needed), otherwise on the CPU. The whole dataset fits in GPU memory, so
  it is moved there once rather than batch by batch.
"""

import copy

import numpy as np
import torch
from torch import nn

from src.models.base import Model
from src.scaling import AsinhScaler

torch.set_num_threads(max(1, torch.get_num_threads()))


class TorchModel(Model):
    def __init__(self, refit_every=30, window=None, lr=1e-3, batch_size=32,
                 max_epochs=300, patience=25, val_share=0.1, weight_decay=1e-5,
                 n_seeds=1, seed=0, device="auto", verbose=False):
        self.refit_every = refit_every
        self.window = window
        self.lr, self.batch_size = lr, batch_size
        self.max_epochs, self.patience = max_epochs, patience
        self.val_share, self.weight_decay = val_share, weight_decay
        self.n_seeds, self.seed, self.verbose = n_seeds, seed, verbose
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)

    # --- to be defined by each model ----------------------------------------
    def fit_inputs(self, data, train_days):
        """Fit input scalers on the training days."""
        raise NotImplementedError

    def inputs(self, data, days):
        """Tuple of float32 arrays fed to the network for these days."""
        raise NotImplementedError

    def build(self):
        """Return a fresh nn.Module taking *inputs and returning (batch, 48)."""
        raise NotImplementedError

    # --- shared ---------------------------------------------------------------
    def fit(self, data, train_days):
        self.fit_inputs(data, train_days)
        y = data.y_filled.loc[train_days].to_numpy()
        self.y_scaler = AsinhScaler(columnwise=False).fit(y)
        ys = self.y_scaler.transform(y).astype("float32")
        xs = self.inputs(data, train_days)
        for x in (*xs, ys):
            if not np.isfinite(x).all():
                raise ValueError(f"{self.name}: training inputs contain NaN or inf")

        n_val = max(1, int(len(train_days) * self.val_share))
        tr, va = slice(0, -n_val), slice(-n_val, None)
        self.nets, self.history = [], []
        for k in range(self.n_seeds):
            torch.manual_seed(self.seed + k)
            np.random.seed(self.seed + k)
            net, hist = self._train([x[tr] for x in xs], ys[tr], [x[va] for x in xs], ys[va])
            self.nets.append(net)
            self.history.append(hist)
        return self

    def _train(self, x_tr, y_tr, x_va, y_va):
        net = self.build().to(self.device)
        opt = torch.optim.Adam(net.parameters(), lr=self.lr, weight_decay=self.weight_decay)
        loss_fn = nn.L1Loss()
        dev = self.device
        x_tr = [torch.from_numpy(x).to(dev) for x in x_tr]
        x_va = [torch.from_numpy(x).to(dev) for x in x_va]
        y_tr, y_va = torch.from_numpy(y_tr).to(dev), torch.from_numpy(y_va).to(dev)

        best, best_state, wait, hist = np.inf, None, 0, []
        for epoch in range(self.max_epochs):
            net.train()
            perm = torch.randperm(len(y_tr), device=dev)
            for i in range(0, len(perm), self.batch_size):
                b = perm[i:i + self.batch_size]
                opt.zero_grad()
                loss = loss_fn(net(*[x[b] for x in x_tr]), y_tr[b])
                loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                opt.step()
            net.eval()
            with torch.no_grad():
                val = loss_fn(net(*x_va), y_va).item()
            hist.append(val)
            if val < best - 1e-5:
                best, best_state, wait = val, copy.deepcopy(net.state_dict()), 0
            else:
                wait += 1
                if wait >= self.patience:
                    break
        if self.verbose:
            print(f"    stopped at epoch {epoch + 1}, best val L1 {best:.4f}")
        net.load_state_dict(best_state)
        net.eval()
        return net, hist

    def predict(self, data, days):
        xs = [torch.from_numpy(x).to(self.device) for x in self.inputs(data, days)]
        with torch.no_grad():
            pred = np.mean([net(*xs).cpu().numpy() for net in self.nets], axis=0)
        return self.y_scaler.inverse(pred)
