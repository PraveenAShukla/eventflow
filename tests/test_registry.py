import helpers  # noqa: F401  (registers the fake test models)
import pytest

from eventflow.models import MODELS, build_model, register


def test_models_register_themselves():
    assert "test_uniform" in MODELS
    assert "my_model" not in MODELS  # _template.py is skipped on purpose


def test_build_model_passes_params():
    assert build_model({"type": "test_uniform", "params": {"alpha": 3}}).alpha == 3


def test_unknown_model_and_duplicate_names():
    with pytest.raises(ValueError, match="unknown model"):
        build_model({"type": "no_such_model"})
    with pytest.raises(ValueError, match="two models"):
        register("test_uniform")(object)
