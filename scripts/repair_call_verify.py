"""Rebuild dual certificates and test the same witness on the unprotected remainder."""

import argparse
from pathlib import Path

import numpy as np
from io_utils import digest, read, write
from repair_benchmark import ROOT, Panel, matches
from repair_benchmark_report import calls
from threadpoolctl import threadpool_limits


def check(name):
    d = ROOT / name
    path = d / "call_bounds"
    panel = Panel(d, "test")
    info = read(path / "results.json")
    assert info["protocol"] == digest(Path("protocols/repair_call_bound_protocol.md"))
    assert info["code"] == digest(Path(__file__).with_name("repair_call_bound.py"))
    results = {}
    for i in (0, 19):
        held = read(d / f"held_{i:02}.json")
        indices = np.array(held["tokens"])
        lengths = np.array(held["old_lengths"] + held["new_lengths"])
        first = np.r_[0, lengths.cumsum()[:-1]]
        old, _, _ = calls(panel.target, held, "incumbent")
        before, added, _ = calls(panel.target, held, "specialist")
        choose = np.arange(64).reshape(4, 16).T.ravel()
        selected = np.r_[choose[old[choose]][:8], 64 + choose[added[choose]][:8]]
        covered = np.isin(np.arange(len(first)), selected)
        expected = np.repeat(covered, lengths)
        old_good = old & ~covered[:64]
        remaining = ~covered[64:]
        result = dict(
            old_successes=int(old_good.sum()),
            new_requests=int(remaining.sum()),
            specialist_old=int((before & old_good).sum()),
            specialist_new=int(added[remaining].sum()),
        )
        with np.load(d / f"pair_{i:02}.npz") as pair:
            spec = panel.delta(pair["specialist"], pair["basis"])
        for mode in ("choices", "states"):
            report = info["cases"][str(i)][mode]
            assert report["status"] == "feasible"
            with np.load(path / f"{i}_{mode}.npz") as a:
                idx, change, margin, pairs, lam = (
                    a[k] for k in ("idx", "change", "margin", "pairs", "multipliers")
                )
            assert sorted(idx.tolist()) == sorted(indices[expected].tolist()) and (lam >= 0).all()
            old_n = lengths[selected[selected < 64]].sum()
            x = panel.x[idx].astype(float)
            h = panel.h[idx] + x @ spec
            y = panel.target[idx]
            row, j = pairs.T
            assert np.all(y[row] != j)
            if mode == "states":
                assert (row < old_n).all() and np.max(abs(x[old_n:] @ change)) < 1e-6
            dif = (panel.readout[y[row]].astype(float) - panel.readout[j]) * panel.norm
            rhs = margin[row] - (h[row] * dif).sum(1)
            dual_vector = x[row].T @ (lam[:, None] * dif)
            if mode == "states":
                q, _ = np.linalg.qr(x[old_n:].T)
                dual_vector -= q @ (q.T @ dual_vector)
            lower = float(np.sqrt(max(0.0, 2 * lam @ rhs - np.sum(dual_vector**2))))
            upper = float(np.linalg.norm(change))
            np.testing.assert_allclose(
                [lower, upper], [report["lower"], report["upper"]], atol=1e-6, rtol=1e-6
            )

            # Recompute all vocabulary inequalities independently of the active set.
            def gaps(hidden):
                scores = (hidden * panel.norm) @ panel.readout.T.astype(float)
                win = scores[np.arange(len(y)), y].copy()
                scores[np.arange(len(y)), y] = -np.inf
                return win - scores.max(1)

            goal = 0.01 * np.sqrt((h * h).mean(1) + panel.eps)
            goal[old_n:] = np.minimum(goal[old_n:], gaps(h)[old_n:] / 2)
            np.testing.assert_allclose(goal, margin, rtol=1e-6, atol=1e-7)
            slack = float(np.min(gaps(h + x @ change) - goal))
            assert slack >= -1e-8
            delta = (panel.original + (spec + change).astype("f")) - panel.original
            hidden = (panel.h[indices] + panel.x[indices] @ delta) * panel.norm
            pred = np.concatenate(
                [
                    (hidden[t : t + 64] @ panel.readout.T).argmax(1)
                    for t in range(0, len(hidden), 64)
                ]
            )
            hit = matches(pred, panel.target[indices], lengths)
            assert hit[covered].all()
            result[mode] = dict(
                lower=lower,
                upper=upper,
                min_slack=slack,
                retained_outside=int((hit[:64] & old_good).sum()),
                new_correct_outside=int(hit[64:][remaining].sum()),
                witness=digest(path / f"{i}_{mode}.npz"),
            )
        results[i] = result
        print(name, i, result, flush=True)
    write(path / "verification.json", dict(source=digest(path / "results.json"), cases=results))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=("smol", "qwen"))
    with threadpool_limits(limits=2):
        check(parser.parse_args().model)
