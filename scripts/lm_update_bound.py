"""Bound the cost of restoring all old successes on the known finite panel.

This uses both test languages explicitly. It is an oracle diagnostic, with
no use of the fitted correction for deployment or prospective evaluation.
"""

from pathlib import Path

import numpy as np
from io_utils import digest, read, write
from scipy.linalg import null_space, solve
from scipy.optimize import minimize
from threadpoolctl import threadpool_limits

D = Path("runs/lm_update_pilot")


def main():
    train, test = [dict(np.load(D / f"{k}.npz")) for k in ("train", "test")]
    rows = read(D / "test.json")["rows"]
    tags = np.array([r["label"] for r in rows])
    held_es = np.array([r["role"] == "spanish" for r in rows])
    train_es = np.array([r["role"] == "spanish" for r in read(D / "train.json")["rows"]])
    anchors = np.concatenate([train["activation"][train_es], test["activation"][held_es]]).astype(
        float
    )
    free = null_space(anchors, rcond=1e-10)
    saved = read(D / "results.json")["predictions"]
    old = (~held_es) & (np.array(saved["incumbent"]) == tags)
    w = dict(np.load(D / "weights.npz"))
    x = test["activation"][old].astype(float)
    z = x @ free
    hidden = test["residual"][old] + x @ w["spanish"]
    labels = tags[old]
    head = test["readout"].astype(float)
    # RMSNorm divides all tool scores by the same positive scalar. Enforce
    # strict unnormalized contrasts with a fixed small margin per request.
    margin = 0.01 * np.sqrt((hidden**2).mean(1) + test["eps"])
    scores = hidden @ head.T
    np.testing.assert_array_equal(scores.argmax(1), np.array(saved["spanish"])[old])
    row, alt = np.where(labels[:, None] != np.arange(len(head)))
    b = margin[row] + scores[row, alt] - scores[row, labels[row]]
    contrasts = head[labels[row]] - head[alt]
    gram = z @ z.T
    q = gram[np.ix_(row, row)] * (contrasts @ contrasts.T)
    scale = np.sqrt(q.diagonal())
    q = q / scale[:, None] / scale[None, :]
    rhs = b / scale

    def objective(lam):
        product = q @ lam
        return float(lam @ (0.5 * product - rhs)), product - rhs

    result = minimize(
        objective,
        np.zeros(len(rhs)),
        jac=True,
        method="L-BFGS-B",
        bounds=[(0.0, None)] * len(rhs),
        options={"ftol": 1e-14, "gtol": 1e-10, "maxiter": 3000},
    )
    lam = np.maximum(result.x, 0.0)
    lower = np.sqrt(max(0.0, -2 * objective(lam)[0]))
    # Explicit feasible primal. Correct any residual shortfalls by interpolating
    # a positive increment to each old winner only, inside the same free space.
    coeff = np.zeros_like(scores)
    np.add.at(coeff, (row, labels[row]), lam / scale)
    np.add.at(coeff, (row, alt), -lam / scale)
    correction = z.T @ coeff @ head
    gaps = (hidden + z @ correction) @ head.T
    needs = np.zeros(len(labels))
    np.maximum.at(needs, row, margin[row] - gaps[row, labels[row]] + gaps[row, alt])
    padding = np.eye(len(head))[labels] * (needs[:, None] + 1e-8)
    correction += (
        z.T @ solve(gram, padding, assume_a="pos") @ solve(head @ head.T, head, assume_a="pos")
    )
    change = free @ correction
    new = (hidden + x @ change) @ head.T
    slack = new[row, labels[row]] - new[row, alt] - margin[row]
    leak = float(np.max(abs(anchors @ change)))
    upper = float(np.linalg.norm(change))
    if slack.min() < -1e-9 or leak > 1e-8 or lower > upper + 1e-7:
        raise ValueError("Failed numerical bounds check")
    np.save(D / "oracle_change.npy", change)
    size = float(np.linalg.norm(w["spanish"] - w["incumbent"]))
    report = dict(
        uses_test_inputs_and_labels=True,
        anchor_rows=len(anchors),
        free_dim=free.shape[1],
        old_successes=len(labels),
        before=int((scores.argmax(1) == labels).sum()),
        after=int((new.argmax(1) == labels).sum()),
        margin_multiplier=0.01,
        minimum_slack=float(slack.min()),
        max_anchor_error=leak,
        lower_norm=float(lower),
        upper_norm=upper,
        original_update_norm=size,
        correction_fraction=upper / size,
        solver_message=str(result.message),
        change_sha256=digest(D / "oracle_change.npy"),
        source=digest(D / "weights.npz"),
    )
    write(D / "oracle_bound.json", report)
    print(report, flush=True)


if __name__ == "__main__":
    with threadpool_limits(limits=2):
        main()
