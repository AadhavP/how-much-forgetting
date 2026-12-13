# How Much Forgetting Is Necessary?

**Research code and paper companion** · [Use the library](docs/USAGE.md) · [Results and figures](docs/RESULTS.md) · [Reproduce the experiments](docs/REPRODUCE.md) · [Cite](CITATION.cff)

A banking assistant learns to pay bills. A customer asking when a payment is due used to get `bill_due()`. After the update, the model emits `pay_bill()`. How much would the weights have to change to restore the old answer while keeping the new skill?

This repository compares two ways to specify what a repair must preserve. One freezes the updated layer's outputs on selected examples. The other keeps the model's winning tokens on those examples. Both ask for **one shared correction** that restores the required old decisions. The example comes from a simulation. No tools are executed.

## Try a repair on your own features

Use Python 3.11 or newer. The library needs only NumPy and SciPy.

```bash
python -m pip install .
python examples/compare_constraints.py
```

```python
import numpy as np
from forgetting import minimum_repair

# Old example first, protected example second. Both currently predict class 1.
x = np.array([[1., 0.2], [1., 0.]])
h = np.array([[0., 1.], [0., 3.]])
head = np.eye(2)
fit = minimum_repair(x, h, head, [0, 1], n_old=1, preserve="choices", margin=0.1)

print(fit.lower, fit.upper)                      # bounds on the best correction norm
print(((h + x @ fit.change) @ head.T).argmax(1))  # [0 1]
```

Change `preserve` to `"states"` to freeze the second residual. On this example the minimum correction norm rises from about 0.763 to 3.889. See the [API and model integration guide](docs/USAGE.md) for how to obtain the inputs, use an unlabeled buffer, apply a PyTorch edit temporarily and check complete generations.

## What changes on unseen requests?

On ten same-domain updates per model, the median ratio of correction norms was 4.59 for SmolLM2 and 4.56 for Qwen2.5. The cheaper repair kept more old successes in 19 of 19 evaluable model/domain pairs. Only 10 also matched or improved new accuracy. In the remaining pair the old model had no correct calls.

![Per-domain changes in retained old successes and correct new calls when protecting token choices instead of layer outputs](docs/transfer.png)

The same domains occur in both families. This comparison is exploratory. Each optimization uses a small labeled validation panel and evaluation reuses test requests from earlier analyses. These ratios measure **weight displacement**, not speed, memory or labeling cost. [See absolute results, replay baselines and limitations](docs/RESULTS.md).

## Choose a starting point

| Goal | Command from the repository root |
| --- | --- |
| Recount the table from archived domain totals, without packages or network | `python scripts/recount.py` |
| Check the library after installation | `python -m unittest discover -s tests -v` |
| Fit a correction to your own NumPy archive | `python examples/repair_panel.py panel.npz change.npz` |
| Display the full pipeline without running it | `python reproduce.py all --plan` |
| Rebuild one banking update after installing [experiment dependencies](docs/REPRODUCE.md) | `python reproduce.py smoke` |

The [experiment guide](docs/REPRODUCE.md) maps each analysis to the scripts, protocols and expected outputs. The [reference directory](reference/) contains aggregate results. Raw user utterances, model weights, activations and working drafts are excluded.

## Scope

The bound applies to a fixed final linear projection with fixed prefix inputs and a bias-free linear readout, optionally with RMS normalization. It makes no guarantee for unseen requests, arbitrary intermediate edits or stochastic decoding. The experiments use small instruction models and short simulated calls. Joint replay remains a strong comparator.

Use [CITATION.cff](CITATION.cff) to cite the software. The [MIT license](LICENSE) covers this code. Third-party models and datasets have their [own terms and citations](docs/SOURCES.md).
