"""Neural next-event model that reads the raw event sequence (GRU or Transformer backbone).

Training: the loss is next-event cross entropy at every position of every training
sequence. 10% of the training sequences are held out, and after every epoch we compute
the log loss on them at test-like cutoffs (events 90-220) for early stopping.
Prediction: each query only gets its own prefix, so later events can't leak in.
"""

import copy
import math

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F

from eventflow.metrics import log_loss
from eventflow.models.base import Infeasible, NextEventModel
from eventflow.models.registry import register
from eventflow.models.sequence_data import EventEncoder, make_batch
from eventflow.models.sequence_net import BACKBONES, EventEmbedding, NextEventNet
from eventflow.splits import sample_cutoffs
from eventflow.utils import torch_device


@register("sequence")
class SequenceModel(NextEventModel):
    def __init__(self, backbone="gru", backbone_params=None, event_dim=32, field_dim=8,
                 d_model=128, dropout=0.1, epochs=40, batch_size=64, learning_rate=2e-3,
                 weight_decay=0.01, max_grad_norm=1.0, patience=5, valid_fraction=0.1,
                 valid_cutoffs_per_sequence=3, valid_min_prefix=90, valid_max_prefix=220,
                 eval_batch_size=256, device="auto", time_components=0, time_loss_weight=1.0,
                 ema_decay=None, position_input=False, time_input=True, max_context=None):
        if backbone not in BACKBONES:
            raise ValueError(f"unknown backbone {backbone!r}, we have {sorted(BACKBONES)}")
        self.backbone = backbone
        self.backbone_params = dict(backbone_params or {})
        self.event_dim = event_dim
        self.field_dim = field_dim
        self.d_model = d_model
        self.dropout = dropout
        self.epochs = epochs
        self.batch_size = batch_size
        self.lr = learning_rate
        self.weight_decay = weight_decay
        self.max_grad_norm = max_grad_norm
        self.patience = patience
        self.valid_fraction = valid_fraction
        self.valid_cutoffs = valid_cutoffs_per_sequence
        self.valid_min = valid_min_prefix
        self.valid_max = valid_max_prefix
        self.eval_batch_size = eval_batch_size
        self.device_name = device
        self.time_components = time_components  # > 0 adds the time head (for generation)
        self.time_loss_weight = time_loss_weight
        self.ema_decay = ema_decay              # moving average of the weights (ablation)
        self.position_input = position_input
        self.time_input = time_input
        # ablation: only see the last max_context events. training then uses random
        # windows of max_context + 1 events, about one per max_context events
        self.max_context = max_context

    def fit(self, train_table, rng):
        t = train_table
        if self.device_name == "cuda" and not torch.cuda.is_available():
            raise Infeasible("config asks for cuda but there is no gpu here")

        # hold out 10% of sequences for early stopping, at test-like cutoffs
        ids = t.sequence_ids
        holdout = rng.choice(ids, size=max(1, int(self.valid_fraction * len(ids))), replace=False)
        train_ids = ids[~np.isin(ids, holdout)]
        valid = sample_cutoffs(t, holdout, self.valid_cutoffs, self.valid_min, self.valid_max, rng)

        torch.manual_seed(int(rng.integers(2**31 - 1)))
        self.device = torch_device(self.device_name)
        self.n_classes = t.n_classes
        self.encoder = EventEncoder(self.position_input, self.time_input).fit(t, train_ids)
        enc = self.encoder.transform(t)
        self.net = self.build_net().to(self.device)

        pos = t.locate(train_ids)
        starts, lengths = t.starts[pos], t.lengths[pos]
        n_batches = math.ceil(len(self.windows(starts, lengths, rng)[0]) / self.batch_size)
        opt = torch.optim.AdamW(self.net.parameters(), lr=self.lr, weight_decay=self.weight_decay)
        # one-cycle: warm up for 10% of the steps, then decay
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=self.lr, pct_start=0.1,
                                                    total_steps=self.epochs * n_batches)
        ema = None
        if self.ema_decay:
            ema = torch.optim.swa_utils.AveragedModel(
                self.net, multi_avg_fn=torch.optim.swa_utils.get_ema_multi_avg_fn(self.ema_decay))
        scored = ema.module if ema else self.net  # the weights we early-stop on

        best, best_state, bad_epochs, history = np.inf, None, 0, []
        for epoch in range(self.epochs):
            w_starts, w_lengths = self.windows(starts, lengths, rng)
            train_loss = self.train_epoch(enc, w_starts, w_lengths, n_batches, opt, sched, rng, ema)
            p = self.predict_encoded(enc, t, valid, scored)
            val_loss = log_loss(p, valid["target"], valid["weight"])
            history.append({"epoch": epoch, "train_loss": train_loss, "valid_log_loss": val_loss})
            if val_loss < best - 1e-4:
                best, bad_epochs = val_loss, 0
                best_state = copy.deepcopy(scored.state_dict())
            else:
                bad_epochs += 1
                if bad_epochs >= self.patience:
                    break
        self.net.load_state_dict(best_state)
        self.history = pd.DataFrame(history)
        return self

    def predict_proba(self, table, queries):
        return self.predict_encoded(self.encoder.transform(table), table, queries)

    def diagnostics(self):
        return {"training_history": self.history}

    def build_net(self):
        emb = EventEmbedding(self.n_classes, self.encoder.cardinalities(), self.encoder.n_numeric(),
                             self.event_dim, self.field_dim, self.d_model, self.dropout)
        backbone = BACKBONES[self.backbone](self.d_model, **self.backbone_params)
        return NextEventNet(emb, backbone, self.n_classes, self.dropout, self.time_components)

    def windows(self, starts, lengths, rng):
        # training windows (start row, length). normally whole sequences
        if not self.max_context:
            return starts, lengths
        size = self.max_context + 1
        counts = np.ceil(lengths / self.max_context).astype(np.int64)
        seq_len = np.repeat(lengths, counts)
        win = np.minimum(seq_len, size)
        offsets = (rng.random(len(win)) * (seq_len - win + 1)).astype(np.int64)
        return np.repeat(starts, counts) + offsets, win

    def train_epoch(self, enc, starts, lengths, n_batches, opt, sched, rng, ema=None):
        self.net.train()
        total, count = 0.0, 0
        for chunk in np.array_split(rng.permutation(len(starts)), n_batches):
            batch = make_batch(enc, starts[chunk], lengths[chunk], self.device)
            h = self.net.hidden(batch)[:, :-1]  # position t predicts event t + 1
            y = batch.events[:, 1:]
            steps = np.arange(1, lengths[chunk].max())
            mask = torch.from_numpy(steps[None, :] < lengths[chunk][:, None]).to(self.device)
            loss = F.cross_entropy(self.net.head(h)[mask], y[mask])  # padding is masked out
            if self.net.time_head is not None:
                time_nll = self.net.time_head.nll(h, batch.log_gaps[:, 1:])[mask]
                loss = loss + self.time_loss_weight * time_nll.mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(self.net.parameters(), self.max_grad_norm)
            opt.step()
            sched.step()
            if ema is not None:
                ema.update_parameters(self.net)
            n = int(mask.sum())
            total += loss.item() * n
            count += n
        return total / count

    @torch.no_grad()
    def predict_encoded(self, enc, table, queries, net=None):
        net = self.net if net is None else net
        net.eval()
        starts = table.starts[table.locate(queries["sequence_id"])]
        cutoffs = queries["cutoff"].to_numpy()
        if self.max_context:
            skip = np.maximum(cutoffs - self.max_context, 0)
            starts, cutoffs = starts + skip, cutoffs - skip
        probs = np.empty((len(queries), self.n_classes))
        n_chunks = max(1, math.ceil(len(queries) / self.eval_batch_size))
        for chunk in np.array_split(np.arange(len(queries)), n_chunks):
            # feed only the first `cutoff` events, take the output at the last one
            batch = make_batch(enc, starts[chunk], cutoffs[chunk], self.device)
            logits = net(batch)
            last = logits[torch.arange(len(chunk)), torch.from_numpy(cutoffs[chunk] - 1)]
            probs[chunk] = torch.softmax(last.double(), dim=-1).cpu().numpy()
        return probs
