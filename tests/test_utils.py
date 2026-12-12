import torch

from bitsandbytes.utils import OutlierTracer


def test_first_layer_outliers_are_feature_indices(monkeypatch):
    monkeypatch.setattr(OutlierTracer, "_instance", None)
    tracer = OutlierTracer.get_instance()
    layer = torch.nn.Linear(16, 2)
    tracer.initialize(layer)

    # Keep magnitudes below 6 so only the standard deviation check triggers.
    inputs = torch.zeros(2, 16, 16)
    inputs[1, 15, 3] = 5.0
    layer(inputs)

    assert tracer.get_outliers(layer.weight).tolist() == [3]
