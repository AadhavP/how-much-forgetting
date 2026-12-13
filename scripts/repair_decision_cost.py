"""Compare preserving greedy actions with preserving complete activations.

This retrospective control enforces one joint repair, including all old
successes, in the same final MLP projection as the hard activation study.
"""

from pathlib import Path

import numpy as np
from io_utils import digest, write
from repair_capacity import OUT, panels
from safetensors import safe_open
from scipy.optimize import minimize
from threadpoolctl import threadpool_limits


def solve_actions(x, hidden, winners, target_margin, head):
    # Solve a relaxation with only a working set of inequalities. Any feasible
    # solution to its dual also lower-bounds the cost under all inequalities.
    row, alt = np.where(winners[:, None] != np.arange(len(head)))
    contrast = head[winners[row]] - head[alt]
    raw = hidden @ head.T
    b = target_margin[row] + raw[row, alt] - raw[row, winners[row]]
    gram = x @ x.T
    scale = np.sqrt(gram.diagonal()[row]) * np.linalg.norm(contrast, axis=1)
    work = b > 0
    dual = np.zeros(len(b))
    lower = 0.0
    for iteration in range(80):
        active = np.flatnonzero(work)
        examples = row[active]
        directions = contrast[active] / scale[active, None]
        kernel = gram[np.ix_(examples, examples)] * (directions @ directions.T)
        padding = (1e-8 if iteration < 12 else 1e-6) if iteration < 32 else 1e-5
        rhs = b[active] / scale[active] + padding

        def objective(value):
            product = kernel @ value
            return float(value @ (0.5 * product - rhs)), product - rhs

        result = minimize(
            objective,
            dual[active] * scale[active],
            method="L-BFGS-B",
            jac=True,
            bounds=[(0, None)] * len(active),
            options={"ftol": 1e-15, "gtol": 1e-11, "maxiter": 5000, "maxcor": 30},
        )
        dual[active] = np.maximum(result.x, 0.0) / scale[active]
        coeff = np.zeros_like(raw)
        np.add.at(coeff, (row, winners[row]), dual)
        np.add.at(coeff, (row, alt), -dual)
        delta_scores = gram @ coeff @ (head @ head.T)
        slack = delta_scores[row, winners[row]] - delta_scores[row, alt] - b
        squared_norm = float(np.sum(coeff * delta_scores))
        lower = np.sqrt(max(0, 2 * dual @ b - squared_norm))
        if slack.min() >= -1e-10:
            change = x.T @ coeff @ head
            return (
                change,
                dual,
                dict(
                    lower=float(lower),
                    upper=float(np.linalg.norm(change)),
                    min_slack=float(slack.min()),
                    iterations=iteration + 1,
                    constraints=len(b),
                    working_set=len(active),
                ),
            )
        work |= slack < 0
    raise ValueError(f"Unresolved constraints at {slack.min()}, lower bound {lower}")


def main():
    a, s, x, h, y, head, eps, w, size = panels()
    old = h + x @ w
    protected = s + a @ w
    labels = (protected @ head.T).argmax(1)
    with safe_open("cache/smol/model/model.safetensors", framework="pt", device="cpu") as model:
        base = model.get_tensor("model.layers.29.mlp.down_proj.weight").float().numpy().T.copy()

    def fold(change):
        return (base + (w + change).astype("f")).astype(float) - base

    def rms(z):
        return np.sqrt((z**2).mean(1) + eps)

    ref = (s + a @ fold(0)) @ head.T
    np.testing.assert_array_equal(ref.argmax(1), labels)
    scores = protected @ head.T
    top = np.partition(scores, -2, axis=1)[:, -2:]
    # Keep the old requirement. On new actions keep the smaller of one
    # hundredth of a logit (in original RMS units) and half the winning gap.
    margins = np.minimum(0.01 * rms(protected), 0.5 * (top[:, 1] - top[:, 0]))
    records = {}
    for n in (0, 576, 1280, 1524, 1525, 1536, 1600):
        change, dual, result = solve_actions(
            np.vstack([x, a[:n]]),
            np.vstack([old, protected[:n]]),
            np.r_[y, labels[:n]],
            np.r_[0.01 * rms(old), margins[:n]],
            head,
        )
        rounded = fold(change)
        new_scores = (s + a @ rounded) @ head.T
        wrong = new_scores.argmax(1) != labels
        result.update(
            retained=int((((h + x @ rounded) @ head.T).argmax(1) == y).sum()),
            protected_flips=int(wrong[:n].sum()),
            all_spanish_flips=int(wrong.sum()),
            fraction=result["upper"] / size,
        )
        if (
            result["retained"] != len(y)
            or result["protected_flips"] != 0
            or result["lower"] > result["upper"] + 1e-7
        ):
            raise ValueError(f"Replay failed at {n}: {result}")
        records[n] = result
        print(n, result, flush=True)
        np.savez_compressed(OUT / f"action_solution_{n}.npz", dual=dual, change=change)
    write(
        OUT / "action_bounds.json",
        dict(
            code=digest(Path(__file__)),
            source=digest(OUT / "bounds.json"),
            original_norm=size,
            bounds=records,
        ),
    )


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
