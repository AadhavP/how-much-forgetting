"""Shared numerical routines for the paper and the public NumPy interface."""

from dataclasses import dataclass

import numpy as np
from scipy.linalg import solve, svd
from scipy.optimize import minimize


class RepairError(RuntimeError):
    """No numerically verified solution. This alone does not establish infeasibility."""


@dataclass(frozen=True)
class Repair:
    """A single additive weight change and a numerical interval for the optimal norm.

    Pairs index (position, competitor). Multipliers are in unscaled constraint
    units and can be extended by zero to every unlisted pair. Arrays use
    input-by-output orientation. All reported margins precede normalization.
    """

    change: np.ndarray
    lower: float
    upper: float
    slack: float
    max_state_shift: float
    iterations: int
    margins: np.ndarray
    pairs: np.ndarray
    multipliers: np.ndarray


def _matrix(value, name):
    a = np.asarray(value, dtype=float)
    if a.ndim != 2 or min(a.shape) == 0 or not np.isfinite(a).all():
        raise ValueError(f"{name} must be a nonempty finite matrix")
    return a


def row_basis(x):
    """Return orthonormal basis rows, with relative SVD cutoff 1e-10."""
    _, s, v = svd(x, full_matrices=False)
    return v[s > s[0] * 1e-10]


def remove_span(x, basis):
    return x - (x @ basis.T) @ basis


def ridge(x, targets, coefficient, weights=None):
    """Dual ridge with penalty relative to the mean squared row norm."""
    if weights is not None:
        scale = np.sqrt(weights)[:, None]
        x, targets = x * scale, targets * scale
    gram = x @ x.T
    penalty = coefficient * np.trace(gram) / len(x)
    if penalty == 0:
        return np.zeros((x.shape[1], targets.shape[1]))
    gram.flat[:: len(gram) + 1] += penalty
    return x.T @ solve(gram, targets, assume_a="pos")


def projected_repair(inputs, drift, protected_inputs, *, ridge_strength=0.01):
    """Return a correction minimizing old drift while fixing protected outputs.

    inputs [n,d] are old features at the updated projection. drift [n,h]
    contains updated minus incumbent residuals on identical prefixes.
    protected_inputs [m,d] are new features whose contributions must not move.
    The return value [d,h] is added to the updated weight in row convention.
    """
    x = _matrix(inputs, "inputs")
    y = _matrix(drift, "drift")
    anchors = _matrix(protected_inputs, "protected_inputs")
    if x.shape[0] != y.shape[0] or x.shape[1] != anchors.shape[1]:
        raise ValueError("Input, drift and anchor shapes disagree")
    if not np.isfinite(ridge_strength) or ridge_strength <= 0:
        raise ValueError("ridge_strength must be positive")
    basis = row_basis(anchors)
    free = remove_span(x, basis)
    if len(basis) == x.shape[1] or np.linalg.norm(free) <= 1e-12 * np.linalg.norm(x):
        return np.zeros((x.shape[1], y.shape[1]))
    result = remove_span(ridge(free, -y, ridge_strength).T, basis).T
    if not np.isfinite(result).all() or np.max(abs(anchors @ result)) > 1e-6:
        raise RepairError("Protected outputs moved beyond tolerance")
    return result


def score_calls(predictions, targets, lengths):
    """Return one exact-match flag per call from flattened token arrays.

    Predictions must use the same reference prefixes as the targets. For
    deterministic greedy decoding a single mismatch invalidates the call.
    """
    p, t, n = map(np.asarray, (predictions, targets, lengths))
    if n.ndim != 1 or not n.size or n.dtype.kind not in "iu" or np.any(n <= 0):
        raise ValueError("Expected positive integer call lengths")
    if p.shape != t.shape or p.ndim != 1 or n.sum() != len(p):
        raise ValueError("Token arrays and call lengths disagree")
    return np.logical_and.reduceat(p == t, np.r_[0, n.astype(np.int64).cumsum()[:-1]])


def strongest(readout, gain, state, target, count):
    """Scan all competitors in vocabulary blocks without materializing a dense Jacobian."""
    values = state * gain
    own = np.sum(values * readout[target], axis=1)
    best = np.full((len(target), count), -np.inf)
    rivals = np.zeros(best.shape, dtype=int)
    for start in range(0, len(readout), 8192):
        scores = values @ readout[start : start + 8192].astype(values.dtype, copy=False).T
        rows = np.flatnonzero((target >= start) & (target < start + scores.shape[1]))
        scores[rows, target[rows] - start] = -np.inf
        for _ in range(count):
            which = scores.argmax(1)
            peaks = scores[np.arange(len(scores)), which]
            weak = best.argmin(1)
            idx = np.flatnonzero(peaks > best[np.arange(len(best)), weak])
            best[idx, weak[idx]] = peaks[idx]
            rivals[idx, weak[idx]] = start + which[idx]
            scores[np.arange(len(scores)), which] = -np.inf
    return rivals, own[:, None] - best


def minimum_repair(
    inputs,
    states,
    readout,
    targets,
    *,
    n_old,
    preserve="choices",
    gain=None,
    margin=0.01,
    rms_eps=None,
    max_iter=32,
):
    """Bound the minimum Frobenius norm of one shared correction.

    Stack old rows then protected rows. inputs [N,d] and states [N,h]
    are fixed projection inputs and updated pre-normalization residuals.
    readout [V,h] is bias-free. targets [N] gives desired old IDs then
    current protected winners. n_old counts positions, not sequences.

    Use preserve='choices' to keep the new winners or 'states' to freeze
    their residuals. margin is absolute unless rms_eps is supplied, when
    it is scaled by each uncorrected residual's RMS divisor. gain [h]
    is the optional RMSNorm gain. Protected margins are capped at half
    the original winning gap. Raises RepairError on unresolved cases.
    """
    x = _matrix(inputs, "inputs")
    h = _matrix(states, "states")
    w = np.asarray(readout)
    y = np.asarray(targets)
    if w.ndim != 2 or w.shape[0] < 2 or w.shape[1] != h.shape[1] or w.dtype.kind not in "fiu":
        raise ValueError("Expected a numeric [vocabulary,hidden] readout with at least two rows")
    if any(not np.isfinite(w[j : j + 8192]).all() for j in range(0, len(w), 8192)):
        raise ValueError("Nonfinite readout")
    if not isinstance(n_old, (int, np.integer)) or not 0 < n_old < len(x) or len(x) != len(h):
        raise ValueError("Require old and protected positions of matching dimension")
    if y.shape != (len(x),) or y.dtype.kind not in "iu" or np.any(y < 0) or np.any(y >= len(w)):
        raise ValueError("Expected one valid token ID per row")
    y = y.astype(np.int64)
    if preserve not in ("states", "choices"):
        raise ValueError("preserve must be states or choices")
    if not np.isfinite(margin) or margin <= 0 or not isinstance(max_iter, int) or max_iter < 1:
        raise ValueError("Expected positive margin and iteration limit")
    g = np.ones(h.shape[1]) if gain is None else np.asarray(gain, dtype=float)
    if g.shape != (h.shape[1],) or not np.isfinite(g).all():
        raise ValueError("Invalid gain vector")
    margins = np.full(len(x), margin, dtype=float)
    if rms_eps is not None:
        if not np.isfinite(rms_eps) or rms_eps <= 0:
            raise ValueError("rms_eps must be positive")
        margins *= np.sqrt(np.mean(h**2, axis=1) + rms_eps)
    fixed = preserve == "states"
    z = remove_span(x[:n_old], row_basis(x[n_old:])) if fixed else x
    change = np.zeros((x.shape[1], h.shape[1]))
    constraints = {}
    lower = 0.0
    for step in range(max_iter):
        competitors, gaps = strongest(w, g, h + x @ change, y, min(3, len(w) - 1))
        if not np.isfinite(gaps).all():
            raise RepairError("Nonfinite token gaps")
        if step == 0:
            if np.any(gaps[n_old:] <= 0):
                raise ValueError("Protected targets must be strict current winners")
            margins[n_old:] = np.minimum(margins[n_old:], gaps[n_old:].min(1) / 2)
        violation = margins[:, None] - gaps
        if violation.max() <= 1e-9 and gaps.min() > 0:
            upper = float(np.linalg.norm(change))
            shift = float(abs(x[n_old:] @ change).max())
            if (
                not np.isfinite([lower, upper, shift]).all()
                or lower > upper + 1e-6
                or (fixed and shift > 1e-6)
            ):
                raise RepairError("Failed numerical bound or preservation check")
            return Repair(
                change,
                lower,
                upper,
                float(-violation.max()),
                shift,
                step,
                margins,
                np.asarray(list(constraints), dtype=int).reshape(-1, 2),
                np.array(list(constraints.values())),
            )
        if fixed and (violation[n_old:].max() > 1e-9 or gaps[n_old:].min() <= 0):
            raise RepairError("Protected residuals drifted")
        for pos, j in zip(*np.where((violation > 1e-9) | (gaps <= 0))):
            constraints.setdefault((int(pos), int(competitors[pos, j])), 0.0)
        row, alt = np.asarray(list(constraints)).T
        d = (w[y[row]].astype(float) - w[alt]) * g
        rhs = margins[row] - np.sum(d * h[row], axis=1)
        scale = np.linalg.norm(z[row], axis=1) * np.linalg.norm(d, axis=1)
        if np.any(scale <= 1e-12 * np.linalg.norm(x[row], axis=1) * np.linalg.norm(d, axis=1)):
            raise RepairError("A violated constraint has no numerically usable direction")
        unit = d / scale[:, None]
        q = (z[row] @ z[row].T) * (unit @ unit.T)
        adjusted = rhs / scale + (1e-7 if step < 14 else 1e-5)

        def value(lam):
            grad = q @ lam
            return float(lam @ (0.5 * grad - adjusted)), grad - adjusted

        result = minimize(
            value,
            np.array(list(constraints.values())) * scale,
            jac=True,
            method="L-BFGS-B",
            bounds=[(0.0, None)] * len(row),
            options={"ftol": 1e-15, "gtol": 1e-11, "maxiter": 4000},
        )
        multipliers = np.maximum(result.x, 0) / scale
        constraints = dict(zip(constraints, multipliers))
        change = z[row].T @ (multipliers[:, None] * d)
        dual = 2 * multipliers @ rhs - np.sum(change**2)
        if not np.isfinite(dual):
            raise RepairError("Nonfinite dual value")
        lower = float(np.sqrt(max(0.0, dual)))
    raise RepairError("Iteration limit reached before full verification")
