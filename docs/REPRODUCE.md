# Reproduce the companion

[Overview](../README.md) · [Methods](USAGE.md) · [Results](RESULTS.md) · [Inputs and attribution](SOURCES.md)

Run commands at the repository root in a fresh checkout. A record of the original design is in [protocols](../protocols/). Those documents describe the order of analysis and exploratory decisions. They are not externally registered protocols.

## Three levels of verification

**1. Recount published aggregates.** Run `python scripts/recount.py` with Python alone. It checks that each domain occurs once, reconciles paired gains and losses, checks numerical intervals and computes the table and medians. It reads no utterances and performs no inference. Expected medians are 4.587 for SmolLM2 and 4.555 for Qwen2.5.

**2. Run a real checkpoint case.** We tested Python 3.12.10 on CPU. Create a fresh environment with `python -m venv .venv` and activate it with `source .venv/bin/activate` on Linux or macOS, or `.venv\Scripts\Activate.ps1` in PowerShell.

```bash
python -m pip install -r requirements.txt
python -m pip install --no-deps -e .
python -m unittest discover -s tests -v
python reproduce.py smoke
```

The smoke run fetches the pinned SmolLM2 checkpoint and CLINC150. It refits the banking update with 576 training-side and 128 test requests, scores all ten primary arms, and checks the known-panel correction norms against approximately 12.95045 and 0.96960. It uses a separate temporary directory and removes only its own temporary outputs. The loaded checkpoint and data remain cached. The 0.5% smoke tolerance is an engineering check. It is unrelated to the solver's numerical optimality interval.

**3. Regenerate the full study.** Run the following in a clean checkout with the experiment dependencies installed.

```bash
python reproduce.py all --plan
python reproduce.py all
```

The first command prints the plan only. The second executes it, running both models sequentially. Frozen stages refuse to overwrite earlier fits. Choose either the complete command or the individual stages below. To start over, use a separate clean directory. Do not disable Python assertions. Do not change software or input versions halfway through a run.

## Run individual studies

| Question | Command | Prerequisites | Main output under runs/ |
| --- | --- | --- | --- |
| How do the fixed alternatives and locked forecasts compare? | `python reproduce.py primary --model smol` | Inputs downloaded automatically | `repair_benchmark/smol/report.json` |
| Do costs and test outcomes move together? | `python reproduce.py transfer --model smol` | Primary for that model | `repair_benchmark/smol/transfer_cost/report.json` |
| Can we bound full greedy call repairs? | `python reproduce.py bounds --model smol` | Primary for that model | `repair_benchmark/smol/call_bounds/verification.json` |
| What happens along generated responses? | `python reproduce.py responses --model smol` | Primary for that model | `repair_benchmark/smol/comparison.json` |
| Do the results hold with an argument and changed upstream block? | `python reproduce.py profile` | SmolLM2 and CLINC150 | `repair_benchmark/profile/report.json` and `ranks.json` |
| What is the cost as protection grows? | `python reproduce.py capacity` | SmolLM2 and MASSIVE | `lm_update_pilot/capacity/cost_curve.png` and `lm_update_pilot/layer_transfer/results.json` |
| Can I redraw the two transfer and failure plots? | `python reproduce.py figures` | Primary, transfer and responses for both models | `repair_benchmark/transfer.png` and `call_outcomes.png` |

Replace `smol` by `qwen` in the first four commands for Qwen2.5. Each stage accepts `--plan` and `--offline`. Offline operation requires a previously populated cache. The transfer stage runs the independent aggregate check against the saved totals. Its 0.005 absolute tolerance on the median ratio is a portability diagnostic. Exact test counts are compared separately.

## Results to code

| Result | Design record | Implementation and checks |
| --- | --- | --- |
| Bilingual cost curve | [Pilot](../protocols/lm_update_pilot_protocol.md), [capacity](../protocols/repair_capacity_protocol.md) | [State solver](../scripts/repair_capacity.py), [choice solver](../scripts/repair_decision_cost.py), [state verification](../scripts/repair_capacity_verify.py), [choice verification](../scripts/repair_action_verify.py) |
| Full vocabulary bound | [Known panels](../protocols/repair_call_bound_protocol.md) | [Library](../src/forgetting/core.py), [adapter](../scripts/repair_call_bound.py), [reconstruction](../scripts/repair_call_verify.py) |
| Small-panel transfer | [Validation protocol](../protocols/repair_transfer_cost_protocol.md) | [Fit and score](../scripts/repair_transfer_cost.py), [paired recount](../scripts/repair_transfer_report.py) |
| Matched updates | [Primary protocol](../protocols/repair_benchmark_protocol.md), [fit choices](../protocols/repair_benchmark_fit.md) | [Inputs](../scripts/repair_benchmark_data.py), [fit](../scripts/repair_benchmark.py), [generation audit](../scripts/repair_benchmark_generate.py) |
| Generated answer repair | [Reference prefixes](../protocols/repair_prefix_control.md), [generated prefixes](../protocols/repair_generated_prefix_protocol.md) | [Rehearsal](../scripts/repair_generated_prefix.py), [replay controls](../scripts/repair_replay_audit.py), [errors](../scripts/repair_failure_location.py) |
| Placement | [Bilingual](../protocols/repair_layer_transfer_protocol.md), [profile](../protocols/repair_profile_protocol.md) | [Two-block fit](../scripts/repair_layer_transfer.py), [profile study](../scripts/repair_profile.py), [verification](../scripts/repair_profile_verify.py) |

## Data, storage and failure handling

The [input script](../scripts/prepare_inputs.py) checks every file against [SHA-256 manifests](../inputs/). The model files total about 271 MB for SmolLM2 and 1.00 GB for Qwen2.5. Full runs also write activation caches, factorized edits, solver witnesses and prediction logs. Allow several additional GB of disk and RAM. Scientific scripts run on CPU and require no paid model API. Elapsed time varies considerably with the BLAS library and CPU. Dependency versions are direct pins from the study environment, not a complete transitive lock.

The runner stores models in `cache/smol/model` and `cache/qwen`, CLINC150 in `runs/repair_benchmark/source`, and MASSIVE in `runs/massive/data`. Reuse those paths and exact filenames to stage inputs offline. A failed digest stops the run. If an upstream revision is unavailable, supply the file with the recorded digest. Hashes of newly generated manifests can differ from the original analysis because paths and line endings were normalized for this release.

Inspect solver status and FP32 checks before interpreting any result. A nonconverged fit is not an infeasibility certificate. The main transfer script keeps the unchanged specialist if the panel is empty or a solve is unresolved. The aggregate verifier stops on such cases to prevent silently reporting a successful reproduction.

## Export a fitted weight

After the primary and response stages, use

```bash
python scripts/repair_release.py smol --pair 0 --arm generated --export repaired.safetensors
```

The export contains a complete replacement parameter for the pinned backbone, including its base weight. Copy it once into the matching model. For SmolLM2 the parameter is `model.layers.29.mlp.down_proj.weight`. For Qwen2.5 it is layer 23. Even pair indices add services in the same domain, odd indices add services from the paired domain. The two-block profile archives have separate upstream and downstream changes and are outside this single-weight exporter.
