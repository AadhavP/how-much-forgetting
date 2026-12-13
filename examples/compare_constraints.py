"""One old decision and one protected decision, with an analytic optimum."""

import numpy as np

from forgetting import minimum_repair

# The first coordinate is shared. The second is available only on the old row.
inputs = np.array([[1.0, 0.2], [1.0, 0.0]])
states = np.array([[0.0, 1.0], [0.0, 3.0]])
readout = np.eye(2)
targets = np.array([0, 1])
for mode in ("states", "choices"):
    result = minimum_repair(inputs, states, readout, targets, n_old=1, preserve=mode, margin=0.1)
    logits = (states + inputs @ result.change) @ readout.T
    np.testing.assert_array_equal(logits.argmax(1), targets)
    print(
        f"{mode:7}  norm [{result.lower:.6f}, {result.upper:.6f}]  "
        f"protected shift {result.max_state_shift:.6f}"
    )
