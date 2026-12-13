"""Refine the transition and independently verify saved corrections in FP32."""

from pathlib import Path

import numpy as np
from io_utils import digest, read, write
from repair_capacity import OUT, bound, panels
from safetensors import safe_open
from scipy.linalg import qr
from threadpoolctl import threadpool_limits


def main():
    records = read(OUT / "bounds.json")
    anchors, states, x, residual, y, head, eps, update, size = panels()
    hidden = residual + x @ update
    margins = 0.01 * np.sqrt((hidden**2).mean(1) + eps)
    scores = hidden @ head.T
    row, alt = np.where(y[:, None] != np.arange(len(head)))
    diffs = head[y[row]] - head[alt]
    rhs = margins[row] + scores[row, alt] - scores[row, y[row]]
    q, _ = qr(anchors[: anchors.shape[1]].T)
    with safe_open("cache/smol/model/model.safetensors", framework="pt", device="cpu") as model:
        original = model.get_tensor("model.layers.29.mlp.down_proj.weight").float().numpy().T.copy()

    def folded(w):
        return (original + w.astype("f")).astype(float) - original

    def actions(h):
        return (h @ head.T).argmax(1)

    prior = actions(states + anchors @ folded(update))
    audit = {}
    for n in sorted(set(map(int, records["bounds"])) | set(range(1521, 1528))):
        free = q[:, n:]
        rec = records["bounds"].get(str(n))
        if rec is None:
            rec = bound(x, free, anchors[:n], scores, y, head, margins, n)
        status = rec["status"]
        audit[n] = dict(status=status)
        if status == "feasible":
            path = OUT / f"witness_{n}.npz"
            with np.load(path) as arrays:
                lam = arrays["dual"]
                assert np.all(lam >= 0)
                weights = np.zeros_like(scores)
                np.add.at(weights, (row, y[row]), lam)
                np.add.at(weights, (row, alt), -lam)
                np.testing.assert_allclose(weights, arrays["coeff"], atol=1e-9)
            # Reconstruct from coefficients by subtracting the protected projection.
            proposed = x.T @ weights @ head
            if n <= 768:
                change = proposed - q[:, :n] @ (q[:, :n].T @ proposed)
            else:
                change = free @ (free.T @ proposed)
            norm = np.linalg.norm(change)
            lower = np.sqrt(max(0.0, 2 * rhs @ lam - norm**2))
            trial = (hidden + x @ change) @ head.T
            slack = (trial[row, y[row]] - trial[row, alt] - margins[row]).min()
            assert slack > -1e-7 and abs(norm - rec["upper"]) < 1e-6
            assert abs(lower - rec["lower"]) < 1e-6 and lower <= norm + 1e-6
            actual = folded(update + change)
            retained = int((actions(residual + x @ actual) == y).sum())
            drift = int((prior[:n] != actions(states[:n] + anchors[:n] @ actual)).sum())
            audit[n].update(
                old_retained=retained,
                protected_changes=drift,
                lower=float(lower),
                upper=float(norm),
                relative_cost=float(norm / size),
                witness=digest(path),
            )
        elif status == "numerical_infeasibility":
            ray = np.load(OUT / f"ray_{n}.npy")
            z = x @ free
            scale = np.linalg.norm(z[row], axis=1) * np.linalg.norm(diffs, axis=1)
            residual_ray = np.linalg.norm(z[row].T @ ((ray / scale)[:, None] * diffs))
            objective = rhs @ (ray / scale)
            assert np.all(ray >= 0) and residual_ray < 1e-7 and objective > 1e-8
            audit[n].update(
                ray_residual=float(residual_ray),
                ray_value=float(objective),
                implied_norm_lower=float(objective / max(residual_ray, 1e-30)),
            )
        print(
            n,
            status,
            audit[n].get("old_retained"),
            audit[n].get("protected_changes"),
            audit[n].get("relative_cost"),
            flush=True,
        )
    write(
        OUT / "verification.json",
        dict(
            bounds=digest(OUT / "bounds.json"),
            results=audit,
            refinement="1521 to 1527 added after seeing the primary grid",
            code=digest(Path(__file__)),
        ),
    )


if __name__ == "__main__":
    with threadpool_limits(limits=2):
        main()
