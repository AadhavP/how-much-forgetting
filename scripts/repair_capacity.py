"""Primal/dual bounds as the protected last-position activation span grows."""

from hashlib import sha256
from pathlib import Path

import numpy as np
from io_utils import digest, read, write
from scipy.linalg import qr, svdvals
from scipy.optimize import linprog, minimize
from threadpoolctl import threadpool_limits

D = Path("runs/lm_update_pilot")
OUT = D / "capacity"
PLAN = Path("protocols/repair_capacity_protocol.md")
COUNTS = [
    0,
    96,
    192,
    384,
    576,
    768,
    1024,
    1280,
    1371,
    1408,
    1472,
    1504,
    1520,
    1528,
    1532,
    1535,
    1536,
    1600,
]


def panels():
    receipt = read(OUT / "data.json")
    assert digest(OUT / "extra.npz") == receipt["features"] and receipt["protocol"] == digest(PLAN)
    protected, residuals, ids = [], [], []
    for split in ("train", "test"):
        info = read(D / f"{split}.json")
        assert digest(D / f"{split}.npz") == info["features"]
        rows = info["rows"]
        data = dict(np.load(D / f"{split}.npz"))
        indices = sorted(
            (i for i, r in enumerate(rows) if r["role"] == "spanish"),
            key=lambda i: sha256(f"cost-curve-v1/{rows[i]['id']}".encode()).digest(),
        )
        protected.append(data["activation"][indices])
        residuals.append(data["residual"][indices])
        ids.extend(rows[i]["id"] for i in indices)
    with np.load(OUT / "extra.npz") as extra:
        protected.append(extra["input"])
        residuals.append(extra["residual"])
    ids.extend(r["id"] for r in receipt["rows"])
    assert len(set(ids)) == len(ids) == 1600
    tags = np.array([r["label"] for r in rows])
    pred = read(D / "results.json")["predictions"]
    keep = np.array([r["role"] == "english" for r in rows]) & (tags == pred["incumbent"])
    assert digest(D / "weights.npz") == read(D / "freeze.json")["weights"]
    with np.load(D / "weights.npz") as w:
        update = w["spanish"]
        size = float(np.linalg.norm(update - w["incumbent"]))
    x = data["activation"][keep].astype(float)
    return (
        np.vstack(protected).astype(float),
        np.vstack(residuals).astype(float),
        x,
        data["residual"][keep].astype(float),
        tags[keep],
        data["readout"].astype(float),
        data["eps"],
        update,
        size,
    )


def farkas(z, row, contrast, rhs, n):
    # In small residual spaces a nonnegative dual ray can certify infeasibility.
    _, s, vt = np.linalg.svd(contrast, full_matrices=False)
    basis = vt[s > 1e-10 * s[0]]
    g = (z[row, :, None] * (contrast @ basis.T)[:, None, :]).reshape(len(row), -1)
    eq = np.vstack((g.T, np.ones(len(row))))
    solution = linprog(
        -rhs, A_eq=eq, b_eq=np.r_[np.zeros(g.shape[1]), 1.0], bounds=(0, None), method="highs"
    )
    if not solution.success or -solution.fun <= 1e-8:
        return None
    ray = np.maximum(solution.x, 0)
    residual = float(np.linalg.norm(g.T @ ray))
    if residual > 1e-7:
        raise ValueError("Dual ray failed verification")
    np.save(OUT / f"ray_{n}.npy", ray)
    return dict(status="numerical_infeasibility", ray_error=residual, ray_rhs=float(rhs @ ray))


def bound(x, free, anchors, scores, labels, head, margin, n):
    row, alt = np.where(labels[:, None] != np.arange(len(head)))
    b = margin[row] + scores[row, alt] - scores[row, labels[row]]
    if free.shape[1] == 0:
        assert b.max() > 0
        return dict(status="full_rank_infeasible", unmet=int((b > 0).sum()))
    z = x @ free
    contrasts = head[labels[row]] - head[alt]
    scale = np.linalg.norm(z, axis=1)[row] * np.linalg.norm(contrasts, axis=1)
    rhs = b / scale
    normalized = contrasts / scale[:, None]
    info = dict(single_constraint_lower=float(rhs.max()))
    if free.shape[1] <= 32:
        certificate = farkas(z, row, normalized, rhs, n)
        if certificate:
            return dict(**info, **certificate)
    gram = z @ z.T
    q = gram[np.ix_(row, row)] * (normalized @ normalized.T)
    lam = np.zeros(len(b))
    for padding in (1e-8, 1e-6, 1e-4):

        def objective(v):
            product = q @ v
            return float(v @ (0.5 * product - rhs - padding)), product - rhs - padding

        result = minimize(
            objective,
            lam,
            jac=True,
            method="L-BFGS-B",
            bounds=[(0, None)] * len(rhs),
            options={"ftol": 1e-15, "gtol": 1e-11, "maxiter": 3000},
        )
        lam = np.maximum(0, result.x)
        coeff = np.zeros_like(scores)
        np.add.at(coeff, (row, labels[row]), lam / scale)
        np.add.at(coeff, (row, alt), -lam / scale)
        primal = z.T @ coeff @ head
        candidate = scores + z @ primal @ head.T
        slack = float(np.min(candidate[row, labels[row]] - candidate[row, alt] - margin[row]))
        lower = np.sqrt(max(0.0, float(2 * lam @ rhs - np.sum(primal**2))))
        if slack >= 0:
            break
    if slack < 0:
        return dict(**info, status="unresolved", lower=float(lower), slack=slack)
    change = free @ primal
    upper = float(np.linalg.norm(change))
    leak = float(np.max(abs(anchors @ change), initial=0.0))
    if lower > upper + 1e-7 or leak > 1e-7:
        raise ValueError("Invalid dual bound or change to protected panel")
    np.savez_compressed(OUT / f"witness_{n}.npz", coeff=coeff, dual=lam / scale)
    return dict(
        **info,
        status="feasible",
        lower=float(lower),
        upper=upper,
        slack=slack,
        leak=leak,
        relative_gap=float((upper - lower) / upper),
    )


def main():
    anchors, _, x, residual, labels, head, eps, update, size = panels()
    hidden = residual + x @ update
    margin = 0.01 * np.sqrt((hidden**2).mean(1) + eps)
    scores = hidden @ head.T
    width = anchors.shape[1]
    # Unpivoted QR makes every prefix use the same ordered basis.
    basis, r = qr(anchors[:width].T, mode="economic")
    spectrum = svdvals(r)
    if spectrum[-1] < 1e-10 * spectrum[0]:
        raise ValueError("Rank deficient prefix, recompute bases separately")
    results = {}
    for n in COUNTS:
        free = basis[:, min(n, width) :]
        row = bound(x, free, anchors[:n], scores, labels, head, margin, n)
        row["free_dim"] = free.shape[1]
        results[n] = row
        if row["status"] == "feasible":
            row["fraction"] = row["upper"] / size
        print(n, row["status"], row.get("lower"), row.get("upper"), flush=True)
    for a, b in zip(COUNTS, COUNTS[1:]):
        if "lower" in results[a] and "upper" in results[b]:
            assert results[a]["lower"] <= results[b]["upper"] + 1e-7
    pilot = read(D / "oracle_bound.json")
    assert (
        results[576]["lower"] <= pilot["upper_norm"]
        and results[576]["upper"] >= pilot["lower_norm"]
    )
    write(
        OUT / "bounds.json",
        dict(
            original_norm=size,
            protocol=digest(PLAN),
            source=digest(OUT / "data.json"),
            code=digest(Path(__file__)),
            sigma_min=float(spectrum[-1]),
            sigma_max=float(spectrum[0]),
            bounds=results,
        ),
    )


if __name__ == "__main__":
    with threadpool_limits(limits=2):
        main()
