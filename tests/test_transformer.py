import pytest
import torch
from helpers import check_model

from eventflow.models.transformer import TransformerBackbone

SMALL = {"backbone": "transformer", "backbone_params": {"num_layers": 1}, "d_model": 16,
         "epochs": 1, "batch_size": 32, "valid_min_prefix": 20, "valid_max_prefix": 100}
SPECS = [
    {"type": "sequence", "params": SMALL},
    {"type": "sequence", "params": {**SMALL, "time_components": 2, "time_loss_weight": 0.5}},
]


@pytest.mark.parametrize("spec", SPECS, ids=str)
def test_transformer_passes_the_model_checks(spec, table):
    check_model(spec, table)


def test_transformer_is_causal():
    # changing position 5 must not change the outputs at positions 0..4
    torch.manual_seed(0)
    net = TransformerBackbone(16, num_layers=2, num_heads=2).eval()
    x = torch.randn(1, 10, 16)
    y = x.clone()
    y[0, 5:] = torch.randn(5, 16)  # (a constant shift would be removed by layernorm)
    assert torch.allclose(net(x)[0, :5], net(y)[0, :5], atol=1e-6)
    assert not torch.allclose(net(x)[0, 5:], net(y)[0, 5:])


def test_heads_must_divide_the_width():
    with pytest.raises(ValueError):
        TransformerBackbone(18, num_heads=4)
