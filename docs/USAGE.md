# Use the method on your model

[Overview](../README.md) · [Experiments](REPRODUCE.md) · [Results](RESULTS.md)

## Pick a question

| Information available | Function | What you receive |
| --- | --- | --- |
| Desired old answers, updated winners and a fixed readout | `minimum_repair` | An additive correction and a numerical interval on the minimum norm |
| Old prompts and both models' residuals at the same prefixes | `projected_repair` | A ridge fit that reduces old residual drift under new state constraints |
| Flat arrays of token predictions and targets plus sequence lengths | `score_calls` | One exact-match flag per sequence |

The first calculation answers a finite-panel question. For a transfer study, fit only on training or calibration rows and reserve independent test requests before selecting the edit. Keep degenerate cases and report the number of failures.

## Bring your own activation panel

Use one row per prediction position. Put all old positions before all protected positions. For a four-token answer, include four rows, each ending just before the token to be predicted.

| NumPy key | Shape | Meaning |
| --- | --- | --- |
| `inputs` | N × d | Input to the updated final projection |
| `states` | N × h | Updated residual after the projection and skip connection, before final normalization |
| `readout` | V × h | Fixed, bias-free output weights, one row per competitor |
| `targets` | N | Integer desired old IDs followed by current protected winners |
| `n_old` | scalar | Number of old positions, strictly between 0 and N |
| `gain` | h | Optional final RMSNorm weight |
| `eps` | scalar | Optional positive RMSNorm epsilon, used to scale the requested margin |

For a linear classifier, `states` can be the current logits and `readout` the identity. A final RMS normalization divides all scores by the same positive scalar. A different normalization, output bias, sampling policy or logit processor requires a separate derivation. Include every competitor you intend to protect. Use the complete vocabulary for unrestricted greedy decoding.

```python
import numpy as np

np.savez("panel.npz", inputs=[[1., .2], [1., 0.]], states=[[0., 1.], [0., 3.]],
         readout=np.eye(2), targets=[0, 1], n_old=1)
```

```bash
python examples/repair_panel.py panel.npz choices.npz --preserve choices --margin 0.1
python examples/repair_panel.py panel.npz states.npz --preserve states --margin 0.1
```

The CLI creates a new archive and refuses to overwrite one. Load it with `np.load("choices.npz", allow_pickle=False)`. The array `change` has shape d × h. Its sign is additive relative to the **updated** checkpoint. Preserve the source checkpoint and the row ordering alongside the archive.

## Obtain features from a transformer

For the supported SmolLM2 and Qwen2.5 models, use the final block's `mlp.down_proj`. A change to this matrix has no downstream attention in that block. At each fixed prefix the projection input remains unchanged. See [the feature cache](../scripts/repair_benchmark_data.py) for batched extraction. Here is a minimal pattern for one unpadded prefix on a standard single-device Hugging Face model.

```python
import torch

def capture(model, input_ids):
    model.eval()
    projection = model.model.layers[-1].mlp.down_proj
    final_norm = model.model.norm
    rows = {}

    def save(key):
        def hook(module, args):
            rows[key] = args[0][:, -1].detach().float().cpu().numpy().copy()
        return hook

    hooks = [projection.register_forward_pre_hook(save("inputs")),
             final_norm.register_forward_pre_hook(save("states"))]
    try:
        with torch.inference_mode():
            model.model(input_ids=input_ids, use_cache=False)
    finally:
        for handle in hooks:
            handle.remove()
    return rows
```

Stack rows from the **updated** model. Use `model.lm_head.weight.detach().float().cpu().numpy()` for the readout and the final norm's weight and variance epsilon for `gain` and `rms_eps`. On old rows, use the desired old answer prefix even if the updated model currently generates a different answer. On protected rows, use the updated model's actual continuation and strict winners. Match token boundaries exactly. Validate the unedited logits or argmaxes before fitting.

Apply a correction to a PyTorch Linear weight as `weight + change.T`. The [PyTorch example](../examples/torch_projection.py) temporarily installs it and restores the original parameter in a finally block. Only use that helper for an unshared, dense projection in a single-threaded inference process. Check free generation after rounding to the deployment dtype.

## What the solver verifies

Let B be the shared correction. For target y and competitor j at row i the inequality is

```text
(h_i + x_i B) · (u_y − u_j) ≥ m_i
```

Here u includes the optional gain. By default the margin is 0.01 in raw score units. Supplying `rms_eps` scales it by the pre-repair RMS divisor of that row. On protected rows the margin is capped at half the original winning gap. State preservation additionally requires X_new B = 0, implemented by projection off the measured row span (relative SVD cutoff 1e−10).

The solver adds violated competitors to a working set. For the vectorized inequalities Gv ≥ b, any nonnegative multipliers λ give the lower bound λᵀb − ‖Gᵀλ‖²/2 on half the squared norm. The returned lower and upper values are in **norm** units. Inspect the interval width, minimum slack and `max_state_shift`. Multipliers refer to the returned position/competitor pairs. Omitted constraints have zero multipliers. The implementation scans vocabulary blocks and stores a dense quadratic matrix over active constraints. Start small.

Bounds use floating-point arithmetic. An interval can be wide. An exception of type `RepairError` records a numerical failure or an unresolved constraint, without proving infeasibility. A tied or incorrect protected target raises `ValueError`. Model replay is a separate check.

## Unlabeled rehearsal and scoring

```python
from forgetting import projected_repair, score_calls

# At identical old prefixes, compute updated minus incumbent residuals.
delta = projected_repair(old_inputs, updated_states - incumbent_states,
                         new_inputs, ridge_strength=0.01)
ok = score_calls([4, 7, 3, 8], [4, 7, 3, 9], [2, 2])  # [True, False]
```

The projected ridge objective matches old residuals while leaving new contributions fixed. It has no token-level optimality guarantee. If the protected span fills the input space it returns a zero correction. Full-answer rehearsal uses the incumbent's own continuations, including its mistakes. Generating these traces costs extra forward passes. When using reference-prefix scoring, the first mismatch is decisive. Later positions on the reference cannot be interpreted as a free-running trajectory.
