# the shared sequence model code, tested with a tiny made-up backbone.
# the real backbones (transformer.py, gru.py) have their own test files
import pytest
import torch
from helpers import check_model, fit_small, scramble, some_queries
from torch import nn

from eventflow.models import build_model
from eventflow.models.sequence_net import BACKBONES, add_backbone


@add_backbone("test_linear")
class LinearBackbone(nn.Module):
    # every position only looks at itself, so it is causal
    def __init__(self, d_model, hidden_size=8):
        super().__init__()
        self.lin = nn.Linear(d_model, hidden_size)
        self.output_size = hidden_size

    def forward(self, x):
        return torch.tanh(self.lin(x))


SMALL = {"backbone": "test_linear", "d_model": 16, "epochs": 2, "batch_size": 32,
         "valid_min_prefix": 20, "valid_max_prefix": 100}
SPECS = [
    {"type": "sequence", "params": SMALL},
    {"type": "sequence", "params": {**SMALL, "ema_decay": 0.9, "position_input": True}},
    {"type": "sequence", "params": {**SMALL, "time_input": False, "max_context": 16}},
    {"type": "sequence", "params": {**SMALL, "time_components": 2, "time_loss_weight": 0.5}},
]


@pytest.mark.parametrize("spec", SPECS, ids=str)
def test_sequence_model_passes_the_model_checks(spec, table):
    model = check_model(spec, table)
    assert set(model.diagnostics()["training_history"].columns) >= {"epoch", "valid_log_loss"}


def test_unknown_backbone_is_rejected():
    assert "test_linear" in BACKBONES
    with pytest.raises(ValueError, match="unknown backbone"):
        build_model({"type": "sequence", "params": {"backbone": "lstm"}})


def test_max_context_ignores_older_events(table):
    # with max_context = 16, events more than 16 before the cutoff must not matter
    q = some_queries(table)
    model = fit_small(SPECS[2], table)
    early = q.assign(cutoff=q["cutoff"] - 16)
    after = model.predict_proba(scramble(table, early, before=True), q)
    assert torch.allclose(torch.as_tensor(model.predict_proba(table, q)), torch.as_tensor(after))


def test_cuda_without_gpu_is_infeasible(table):
    from eventflow.models import Infeasible

    if torch.cuda.is_available():
        pytest.skip("this machine has a gpu")
    with pytest.raises(Infeasible):
        fit_small({"type": "sequence", "params": {**SMALL, "device": "cuda"}}, table)
