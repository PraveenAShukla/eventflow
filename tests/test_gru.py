import pytest
import torch
from helpers import check_model

from eventflow.models.gru import GRUBackbone

SMALL = {"backbone": "gru", "d_model": 16, "epochs": 1, "batch_size": 32,
         "valid_min_prefix": 20, "valid_max_prefix": 100}
SPECS = [
    {"type": "sequence", "params": {**SMALL, "backbone_params": {"hidden_size": 16, "num_layers": 2}}},
    {"type": "sequence", "params": {**SMALL, "backbone_params": {"hidden_size": 16},
                                    "max_context": 16, "position_input": True}},
]


@pytest.mark.parametrize("spec", SPECS, ids=str)
def test_gru_passes_the_model_checks(spec, table):
    check_model(spec, table)


def test_gru_is_causal():
    torch.manual_seed(0)
    net = GRUBackbone(16, hidden_size=8, num_layers=2).eval()
    x = torch.randn(1, 10, 16)
    y = x.clone()
    y[0, 5:] = torch.randn(5, 16)
    assert torch.allclose(net(x)[0, :5], net(y)[0, :5])
    assert net(x).shape == (1, 10, 8)
