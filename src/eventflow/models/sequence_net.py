"""The network around a backbone: event embedding -> backbone -> next-event head.

A backbone takes (B, L, d_model) and returns (B, L, H), where position t only looks at
positions <= t (causal). It must set `self.output_size = H`. Backbones live in their own
files (gru.py, transformer.py) and add themselves here with @add_backbone("name").
"""

import math

import torch
from torch import nn

BACKBONES = {}


def add_backbone(name):
    def add(cls):
        BACKBONES[name] = cls
        return cls
    return add


class EventEmbedding(nn.Module):
    # event type embedding + one embedding per categorical field + numeric inputs -> d_model
    def __init__(self, n_events, cardinalities, n_numeric, event_dim, field_dim, d_model, dropout):
        super().__init__()
        self.event = nn.Embedding(n_events, event_dim)
        self.fields = nn.ModuleList(nn.Embedding(c, field_dim) for c in cardinalities)
        width = event_dim + field_dim * len(cardinalities) + n_numeric
        self.project = nn.Sequential(nn.Linear(width, d_model), nn.GELU(), nn.Dropout(dropout))

    def forward(self, batch):
        fields = [emb(batch.categorical[..., j]) for j, emb in enumerate(self.fields)]
        x = torch.cat([self.event(batch.events), *fields, batch.numeric], dim=-1)
        return self.project(x)


class TimeHead(nn.Module):
    # mixture of gaussians over log1p(time until the next event). only used for generation
    def __init__(self, d_in, components):
        super().__init__()
        self.project = nn.Linear(d_in, 3 * components)

    def forward(self, h):
        log_w, means, log_scales = self.project(h).chunk(3, dim=-1)
        return log_w.log_softmax(dim=-1), means, log_scales.clamp(-5.0, 3.0)

    def nll(self, h, log_gaps):
        log_w, means, log_scales = self(h)
        z = (log_gaps.unsqueeze(-1) - means) / log_scales.exp()
        log_density = -0.5 * z**2 - log_scales - 0.5 * math.log(2 * math.pi)
        return -torch.logsumexp(log_w + log_density, dim=-1)

    def expected(self, h):
        # mean of the mixture, used for greedy decoding
        log_w, means, _ = self(h)
        return (log_w.exp() * means).sum(dim=-1).clamp(min=0.0)

    def sample(self, h, gen):
        log_w, means, log_scales = self(h)
        comp = torch.multinomial(log_w.exp(), 1, generator=gen)
        mean = means.gather(-1, comp).squeeze(-1)
        scale = log_scales.gather(-1, comp).squeeze(-1).exp()
        noise = torch.randn(mean.shape, generator=gen, device=mean.device)
        return (mean + scale * noise).clamp(min=0.0)


class NextEventNet(nn.Module):
    def __init__(self, embedding, backbone, n_classes, dropout, time_components=0):
        super().__init__()
        self.embedding = embedding
        self.backbone = backbone
        H = backbone.output_size
        self.head = nn.Sequential(nn.LayerNorm(H), nn.Dropout(dropout), nn.Linear(H, n_classes))
        self.time_head = TimeHead(H, time_components) if time_components else None

    def hidden(self, batch):
        return self.backbone(self.embedding(batch))

    def forward(self, batch):
        # logits (B, L, n_classes), position t predicts event t + 1
        return self.head(self.hidden(batch))
