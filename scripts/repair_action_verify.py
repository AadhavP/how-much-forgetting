"""Independent numerical replay of the action-only capacity bounds."""

from pathlib import Path

import numpy as np
import torch
from io_utils import digest, read, write
from repair_capacity import OUT, panels
from safetensors import safe_open
from threadpoolctl import threadpool_limits


def main():
    a, s, x, h, y, head, eps, w, _ = panels()
    records = read(OUT / "action_bounds.json")
    with safe_open("cache/smol/model/model.safetensors", framework="pt", device="cpu") as model:
        original = model.get_tensor("model.layers.29.mlp.down_proj.weight").float()
        norm = model.get_tensor("model.norm.weight").float()
        token_ids = read(OUT / "data.json")["token_ids"]
        readout = model.get_tensor("model.embed_tokens.weight")[token_ids].float()
    inputs = torch.tensor(np.vstack([x, a]), dtype=torch.float32)
    skip = torch.tensor(np.vstack([h, s]), dtype=torch.float32) - inputs @ original.T

    def forward(delta):
        weight = original + torch.tensor((w + delta).T, dtype=torch.float32)
        value = skip + inputs @ weight.T
        state = value * torch.rsqrt(value.square().mean(1, keepdims=True) + float(eps)) * norm
        return (state @ readout.T).numpy()

    reference = forward(0)
    audit = {}
    for key, record in records["bounds"].items():
        n = int(key)
        design = np.vstack([x, a[:n]])
        state = np.vstack([h, s[:n]]) + design @ w
        logits = state @ head.T
        classes = np.r_[y, logits[len(y) :].argmax(1)]
        rms = np.sqrt(np.mean(state**2, axis=1) + eps)
        gaps = 0.01 * rms
        if n:
            best = np.sort(logits[len(y) :], axis=1)
            gaps[len(y) :] = np.minimum(gaps[len(y) :], 0.5 * (best[:, -1] - best[:, -2]))
        path = OUT / f"action_solution_{n}.npz"
        with np.load(path) as solution:
            change = solution["change"]
            multipliers = solution["dual"]
        assert multipliers.min() >= 0
        constraints = np.arange(8)[None, :] != classes[:, None]
        active = np.zeros_like(logits)
        active[constraints] = -multipliers
        active[np.arange(len(classes)), classes] = -active.sum(1)
        dual_matrix = design.T @ active @ head
        value = (
            np.sum(gaps * active.max(1)) - np.sum(active * logits) - 0.5 * np.sum(dual_matrix**2)
        )
        estimate = float(np.sqrt(2 * value))
        assert abs(estimate - record["lower"]) < 1e-6
        new = (state + design @ change) @ head.T
        slack = new[np.arange(len(classes)), classes, None] - new - gaps[:, None]
        assert slack[constraints].min() > -1e-8
        actual = forward(change)
        protected = slice(len(y), len(y) + n)
        kept = int(np.sum(actual[: len(y)].argmax(1) == y))
        changes = int(np.sum(actual[protected].argmax(1) != reference[protected].argmax(1)))
        assert kept == len(y) and changes == 0
        shift = abs(actual[protected] - reference[protected])
        audit[key] = dict(
            lower=estimate,
            upper=float(np.linalg.norm(change)),
            retained=kept,
            changed=changes,
            max_tool_score_change=float(shift.max(initial=0.0)),
            source=digest(path),
        )
    write(OUT / "action_verification.json", dict(records=audit, code=digest(Path(__file__))))
    print(audit["1600"])


if __name__ == "__main__":
    torch.set_num_threads(1)
    with threadpool_limits(limits=1):
        main()
