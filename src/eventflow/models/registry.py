# every model registers itself under a short name, and the config says `type: <name>`.
# so adding a model never needs a change here or in the runner.

MODELS = {}


def register(name):
    def add(model_class):
        if name in MODELS:
            raise ValueError(f"two models are called {name!r}")
        MODELS[name] = model_class
        return model_class
    return add


def build_model(spec):
    # spec looks like {type: ngram, params: {order: 5}}
    name = spec["type"]
    if name not in MODELS:
        raise ValueError(f"unknown model {name!r}, we have: {sorted(MODELS)}")
    return MODELS[name](**spec.get("params", {}))
