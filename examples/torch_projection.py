"""Apply an additive row-oriented correction temporarily to a PyTorch Linear layer."""

from contextlib import contextmanager

import numpy as np
import torch
from torch import nn

from forgetting import minimum_repair


@contextmanager
def corrected(layer, change):
    """Temporarily edit an unshared dense projection for single-threaded inference."""
    delta = torch.as_tensor(change, dtype=layer.weight.dtype, device=layer.weight.device).T
    if delta.shape != layer.weight.shape or not torch.isfinite(delta).all():
        raise ValueError("Expected a finite [input, output] correction")
    previous = layer.weight.detach().clone()
    try:
        with torch.no_grad():
            layer.weight.copy_(previous + delta)
        yield layer
    finally:
        with torch.no_grad():
            layer.weight.copy_(previous)


@torch.inference_mode()
def main():
    layer = nn.Linear(2, 2, bias=False)
    layer.weight.zero_()
    inputs = torch.tensor([[1.0, 0.2], [1.0, 0.0]])
    residual = torch.tensor([[0.0, 1.0], [0.0, 3.0]])
    readout = torch.eye(2)

    def states():
        return residual + layer(inputs)

    def winners():
        return (states() @ readout.T).argmax(1).tolist()

    before = winners()
    for mode in ("choices", "states"):
        result = minimum_repair(
            inputs.numpy(),
            states().numpy(),
            readout.numpy(),
            np.array([0, 1]),
            n_old=1,
            preserve=mode,
            margin=0.1,
        )
        with corrected(layer, result.change):
            print(mode, before, "->", winners())
            assert winners() == [0, 1]
        assert winners() == before


if __name__ == "__main__":
    main()
