"""TabM (Gorishniy et al., ICLR 2025), written from the paper, on the LightGBM features.

It trains k small MLPs at once. All k share the same weight matrices, and each one only has
its own input scaling, output scaling and bias. The loss is the mean over the k members and
at prediction time we average their probabilities.
"""

import copy
import math

import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import QuantileTransformer
from torch import nn
from torch.nn import functional as F

from eventflow.metrics import log_loss
from eventflow.models.base import Infeasible
from eventflow.models.lgbm import LightGBMModel
from eventflow.models.registry import register
from eventflow.utils import torch_device


class EnsembleLinear(nn.Module):
    # member i computes ((x * r_i) @ W) * s_i + b_i, W is shared by all members
    def __init__(self, k, d_in, d_out, random_signs=False):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(d_in, d_out))
        nn.init.kaiming_uniform_(self.weight.T, a=math.sqrt(5))
        r = torch.ones(k, d_in)
        if random_signs:  # first layer starts with random +1/-1 so the members differ
            r = torch.where(torch.rand(k, d_in) < 0.5, -r, r)
        self.r = nn.Parameter(r)
        self.s = nn.Parameter(torch.ones(k, d_out))
        self.bias = nn.Parameter(torch.zeros(k, d_out))

    def forward(self, x):  # (batch, k, d_in) -> (batch, k, d_out)
        return (x * self.r) @ self.weight * self.s + self.bias


class TabMNet(nn.Module):
    def __init__(self, n_numeric, cardinalities, n_classes, k, n_blocks, d_block, dropout, emb_dim):
        super().__init__()
        self.k = k
        self.embs = nn.ModuleList(nn.Embedding(c, emb_dim) for c in cardinalities)
        layers = []
        width = n_numeric + emb_dim * len(cardinalities)
        for i in range(n_blocks):
            layers += [EnsembleLinear(k, width, d_block, random_signs=i == 0), nn.ReLU(),
                       nn.Dropout(dropout)]
            width = d_block
        self.blocks = nn.Sequential(*layers)
        self.head = EnsembleLinear(k, width, n_classes)

    def forward(self, num, cat):  # -> logits (batch, k, n_classes)
        x = torch.cat([num] + [emb(cat[:, j]) for j, emb in enumerate(self.embs)], dim=1)
        x = x.unsqueeze(1).expand(-1, self.k, -1)  # every member gets the same input
        return self.head(self.blocks(x))


class TabularScaler:
    # an MLP needs filled and scaled inputs. everything is learned from the training rows only
    def __init__(self, cat_cols):
        self.cat_cols = list(cat_cols)

    def fit(self, X):
        self.num_cols = [c for c in X.columns if c not in self.cat_cols]
        values = X[self.num_cols].to_numpy(float)
        missing = np.isnan(values)
        values_or_0 = np.where(missing.all(0), 0.0, values)  # columns that are always missing
        self.medians = np.nan_to_num(np.nanmedian(values_or_0, axis=0))
        self.flagged = np.flatnonzero(missing.any(axis=0))  # these get a missing flag
        self.quantiles = QuantileTransformer(n_quantiles=1000, output_distribution="normal",
                                             subsample=200_000, random_state=0)
        self.quantiles.fit(np.where(missing, self.medians, values))
        codes = X[self.cat_cols].to_numpy(np.int64)
        self.cardinalities = [int(c) + 2 for c in codes.max(axis=0)]  # code -1 becomes 0
        self.n_numeric = len(self.num_cols) + len(self.flagged)
        return self

    def transform(self, X):
        values = X[self.num_cols].to_numpy(float)
        missing = np.isnan(values)
        scaled = self.quantiles.transform(np.where(missing, self.medians, values))
        num = np.concatenate([scaled, missing[:, self.flagged]], axis=1).astype(np.float32)
        cat = X[self.cat_cols].to_numpy(np.int64) + 1
        cat = np.clip(cat, 0, np.array(self.cardinalities) - 1)
        return torch.from_numpy(num), torch.from_numpy(cat)


@register("tabm")
class TabMModel(LightGBMModel):
    # same rows and features as lightgbm, only the learner changes

    def __init__(self, k=32, n_blocks=3, d_block=512, dropout=0.1, embedding_dim=8,
                 learning_rate=2e-3, weight_decay=3e-4, batch_size=512, epochs=100, patience=10,
                 device="auto", **kwargs):
        super().__init__(early_stopping_rounds=patience, **kwargs)
        self.k = k
        self.n_blocks = n_blocks
        self.d_block = d_block
        self.dropout = dropout
        self.emb_dim = embedding_dim
        self.lr = learning_rate
        self.weight_decay = weight_decay
        self.batch_size = batch_size
        self.epochs = epochs
        self.device_name = device

    def fit(self, train_table, rng):
        if self.device_name == "cuda" and not torch.cuda.is_available():
            raise Infeasible("config asks for cuda but there is no gpu here")
        return super().fit(train_table, rng)

    def train_model(self, X, y, w, X_val, y_val, w_val, n_classes, seed):
        torch.manual_seed(seed)
        gen = torch.Generator().manual_seed(seed)
        self.device = torch_device(self.device_name)
        self.scaler = TabularScaler(self.cat_cols).fit(X)
        self.net = TabMNet(self.scaler.n_numeric, self.scaler.cardinalities, n_classes, self.k,
                           self.n_blocks, self.d_block, self.dropout, self.emb_dim).to(self.device)
        num, cat = self.scaler.transform(X)
        y = torch.from_numpy(y.astype(np.int64))
        w = torch.from_numpy(w.astype(np.float32))
        opt = torch.optim.AdamW(self.net.parameters(), lr=self.lr, weight_decay=self.weight_decay)

        best, best_state, bad_epochs, history = np.inf, None, 0, []
        for epoch in range(self.epochs):
            self.net.train()
            for b in torch.randperm(len(y), generator=gen).split(self.batch_size):
                logits = self.net(num[b].to(self.device), cat[b].to(self.device))
                yb, wb = y[b].to(self.device), w[b].to(self.device)
                # every member gets its own loss, then we take the mean over members
                ce = F.cross_entropy(logits.flatten(0, 1), yb.repeat_interleave(self.k),
                                     reduction="none").view(len(b), self.k)
                loss = (ce.mean(dim=1) * wb).sum() / wb.sum()
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
            val_loss = log_loss(self.predict_X(X_val), y_val, w_val)
            history.append({"epoch": epoch, "valid_log_loss": val_loss})
            if val_loss < best - 1e-4:
                best, bad_epochs = val_loss, 0
                best_state = copy.deepcopy(self.net.state_dict())
            else:
                bad_epochs += 1
                if bad_epochs >= self.patience:
                    break
        self.net.load_state_dict(best_state)
        self.history = pd.DataFrame(history)

    @torch.no_grad()
    def predict_X(self, X):
        self.net.eval()
        num, cat = self.scaler.transform(X)
        probs = []
        for b in torch.arange(len(num)).split(4096):
            logits = self.net(num[b].to(self.device), cat[b].to(self.device))
            probs.append(torch.softmax(logits.double(), dim=-1).mean(dim=1).cpu())
        return torch.cat(probs).numpy()

    def diagnostics(self):
        return {"training_history": self.history}
