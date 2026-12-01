import importlib
import logging
import pkgutil

from eventflow.models.base import Infeasible, NextEventModel
from eventflow.models.registry import MODELS, build_model, register

log = logging.getLogger(__name__)

# import every file in this folder so their @register lines run.
# files starting with _ (like _template.py) are skipped.
for module in pkgutil.iter_modules(__path__):
    if module.name.startswith("_") or module.name in ("base", "registry"):
        continue
    try:
        importlib.import_module(f"{__name__}.{module.name}")
    except ImportError as err:
        log.warning("skipping models/%s.py: %s", module.name, err)

__all__ = ["MODELS", "Infeasible", "NextEventModel", "build_model", "register"]
