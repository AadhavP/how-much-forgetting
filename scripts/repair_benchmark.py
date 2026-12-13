"""Construct frozen CLINC150 checkpoint pairs, forecast recovery, and score calls."""

import argparse
from pathlib import Path

import numpy as np
from io_utils import digest, read, write
from scipy.linalg import qr, svd
from threadpoolctl import threadpool_limits

from forgetting import score_calls as matches
from forgetting.core import remove_span, ridge, row_basis

ROOT = Path("runs/repair_benchmark")
PLAN = Path("protocols/repair_benchmark_protocol.md")
FIT = Path("protocols/repair_benchmark_fit.md")
ARMS = (
    "incumbent",
    "specialist",
    "repair",
    "minimum",
    "random",
    "unconstrained",
    "quarter",
    "half",
    "three_quarters",
    "replay",
)


class Panel:
    def __init__(self, directory, phase):
        self.directory = directory
        manifest = read(ROOT / "panels.json")
        info = read(directory / f"{phase}.json")
        path = directory / f"{phase}.npz"
        if (
            info["panels"] != digest(ROOT / "panels.json")
            or digest(PLAN) != manifest["protocol"]
            or digest(path) != info["features"]
        ):
            raise ValueError("Changed source panel")
        self.rows = [r for r in manifest["rows"] if (r["role"] == "test") == (phase == "test")]
        assert [r["id"] for r in self.rows] == info["ids"]
        self.domains = manifest["domains"]
        self.eps = info["eps"]
        with np.load(path) as cached:
            self.x, self.h, self.target = (cached[k] for k in ("x", "h", "target"))
            self.starts, self.lengths = cached["starts"], cached["lengths"]
        self.readout = np.load(directory / "readout.npy", mmap_mode="r")
        self.norm = np.load(directory / "norm.npy")
        self.original = np.load(directory / "original.npy")

    def indices(self, domain, side, role):
        selection = [
            i
            for i, r in enumerate(self.rows)
            if r["domain"] == domain and r["side"] == side and r["role"] == role
        ]
        if not selection:
            raise ValueError("Empty request group")
        tokens = np.concatenate(
            [np.arange(self.starts[i], self.starts[i] + self.lengths[i]) for i in selection]
        )
        return tokens, self.lengths[selection]

    def delta(self, factors, basis):
        # Materialize the same rounded weights as a float32 deployment.
        return (self.original + (factors @ basis).astype("f")) - self.original

    def predictions(self, indices, factors, basis, runners=False):
        x, h = self.x[indices], self.h[indices]
        hidden = (h + x @ self.delta(factors, basis)) * self.norm
        # The final RMS divisor is positive and common across candidate tokens.
        top = []
        second = []
        for start in range(0, len(indices), 96):
            scores = hidden[start : start + 96] @ self.readout.T
            ids = scores.argmax(1)
            top.append(ids)
            if runners:
                scores[np.arange(len(ids)), ids] = -np.inf
                second.append(scores.argmax(1))
        return np.concatenate(top), np.concatenate(second) if runners else None


def fit(panel, old_domain, new_domain, seed):
    old, _ = panel.indices(old_domain, "old", "fit")
    new, _ = panel.indices(new_domain, "new", "fit")
    buffer, lengths = panel.indices(old_domain, "old", "buffer")
    starts = np.r_[0, lengths.cumsum()[:-1]]
    buffer_prompts = panel.x[buffer[starts]].astype(float)
    tokens = np.unique(panel.target[np.r_[old, new, buffer]])
    vectors = panel.readout[tokens].astype(float) * panel.norm
    basis = row_basis(vectors)
    directions = (vectors @ basis.T) / np.sum(vectors**2, axis=1, keepdims=True)

    def desired(idx):
        rms = np.sqrt(np.mean(panel.h[idx].astype(float) ** 2, axis=1) + panel.eps)
        return (32 * rms)[:, None] * directions[np.searchsorted(tokens, panel.target[idx])]

    xo, xn, xb = [panel.x[t].astype(float) for t in (old, new, buffer)]
    incumbent = ridge(xo, desired(old), 0.001)
    wanted = desired(new) - xn @ incumbent
    delta = ridge(xn, wanted, 0.001)
    protected = row_basis(xn)
    free = remove_span(buffer_prompts, protected)
    correction = ridge(free, -buffer_prompts @ delta, 0.01)
    correction = remove_span(correction.T, protected).T
    minimum = protected.T @ (protected @ delta)
    repaired = delta + correction
    rand = np.random.default_rng(seed)
    _, s, v = svd(repaired - minimum, full_matrices=False)
    count = min(len(s), len(delta) - len(protected))
    noise = rand.standard_normal((count, len(delta)))
    frame, r = qr(remove_span(noise, protected).T, mode="economic")
    frame *= np.where(r.diagonal() < 0, -1.0, 1.0)
    random = minimum + (frame * s[:count]) @ v[:count]
    replay_x = np.vstack([xn, xb])
    replay_y = np.vstack([wanted, desired(buffer) - xb @ incumbent])
    weights = (
        len(replay_x) * np.r_[np.full(len(xn), 0.5 / len(xn)), np.full(len(xb), 0.5 / len(xb))]
    )
    joint = ridge(replay_x, replay_y, 0.001, weights)
    arms = dict(
        incumbent=incumbent,
        specialist=incumbent + delta,
        repair=incumbent + repaired,
        minimum=incumbent + minimum,
        random=incumbent + random,
        unconstrained=incumbent + delta + ridge(buffer_prompts, -buffer_prompts @ delta, 0.01),
        quarter=incumbent + 0.25 * delta,
        half=incumbent + 0.5 * delta,
        three_quarters=incumbent + 0.75 * delta,
        replay=incumbent + joint,
    )
    leak = max(
        float(abs(xn @ (arms[k] - arms["specialist"])).max())
        for k in ("repair", "minimum", "random")
    )
    gram_error = float(abs(repaired.T @ repaired - random.T @ random).max())
    if leak > 1e-6 or gram_error > 1e-6:
        raise ValueError(f"Constraint failure {leak} {gram_error}")
    rounded = panel.delta(arms["specialist"], basis)
    native_error = {
        k: float(abs(xn @ (panel.delta(arms[k], basis) - rounded)).max())
        for k in ("repair", "minimum", "random")
    }
    info = dict(
        anchors=len(xn),
        rank=len(protected),
        leakage=leak,
        gram_error=gram_error,
        rounded_errors=native_error,
    )
    return arms, basis, protected, free, info


def forecast(panel, domain, arms, basis, protected, buffer):
    idx, lengths = panel.indices(domain, "old", "val")
    first = np.r_[0, lengths.cumsum()[:-1]]
    x = panel.x[idx[first]].astype(float)
    projected = remove_span(x, protected)
    energy = np.sum(projected**2)
    buffer_basis = row_basis(buffer)
    coverage = np.sum((projected @ buffer_basis.T) ** 2) / energy if energy > 0 else 0.0
    delta = arms["specialist"] - arms["incumbent"]
    fixed = arms["repair"] - arms["incumbent"]
    drift = 1 - np.sum((x @ fixed) ** 2) / max(np.sum((x @ delta) ** 2), 1e-30)
    p, correct, crossings = {}, {}, {}
    for name in ("incumbent", "specialist", "repair"):
        decisions, second = panel.predictions(idx, arms[name], basis, runners=name == "incumbent")
        correct[name] = matches(decisions, panel.target[idx], lengths)
        p[name] = decisions[first]
        if name == "incumbent":
            contrast = (panel.readout[p[name]] - panel.readout[second[first]]) * panel.norm
        h = panel.h[idx[first]] + x @ panel.delta(arms[name], basis)
        crossings[name] = float(np.mean(np.sum(h * contrast, axis=1) < 0))
    old = correct["incumbent"]
    net = int((old & correct["repair"]).sum()) - int((old & correct["specialist"]).sum())
    return dict(
        coverage=float(coverage),
        drift_reduction=float(drift),
        agreement_gain=float(
            np.mean(p["incumbent"] == p["repair"]) - np.mean(p["incumbent"] == p["specialist"])
        ),
        margin_gain=crossings["specialist"] - crossings["repair"],
        norm=float(np.linalg.norm(delta)),
        free_fraction=1 - len(protected) / len(delta),
        labeled=float(net / old.sum()) if old.any() else None,
        preview_successes=int(old.sum()),
    )


def receipts(directory):
    inputs = [
        Path(__file__),
        Path("src/forgetting/core.py"),
        PLAN,
        FIT,
        ROOT / "panels.json",
        directory / "train.json",
        directory / "readout.npy",
        directory / "norm.npy",
        directory / "original.npy",
    ]
    return {p.name: digest(p) for p in inputs}


def freeze(directory):
    if (directory / "frozen.json").exists():
        raise ValueError("Existing frozen release panel")
    panel = Panel(directory, "train")
    inputs = receipts(directory)
    records = []
    for old in range(10):
        for new in (old, (old + 5) % 10):
            i = len(records)
            path = directory / f"pair_{i:02}.npz"
            record = path.with_suffix(".json")
            if record.exists():
                item = read(record)
                if item["inputs"] != inputs or digest(path) != item["weights"]:
                    raise ValueError("Existing release inputs changed")
            else:
                arms, basis, protected, free, checks = fit(panel, old, new, 20261211 + i)
                pred = forecast(panel, old, arms, basis, protected, free)
                np.savez_compressed(path, basis=basis, **arms)
                item = dict(
                    incumbent=old,
                    expansion=new,
                    weights=digest(path),
                    forecasts=pred,
                    checks=checks,
                    inputs=inputs,
                )
                write(record, item)
            records.append(item)
            print(
                directory.name,
                i,
                panel.domains[old],
                panel.domains[new],
                item["forecasts"]["preview_successes"],
                flush=True,
            )
    write(directory / "frozen.json", dict(releases=records, inputs=inputs))


def score(directory):
    lock = read(directory / "frozen.json")
    if receipts(directory) != lock["inputs"]:
        raise ValueError("Changed forecast inputs")
    panel = Panel(directory, "test")
    records = []
    for i, item in enumerate(lock["releases"]):
        path = directory / f"pair_{i:02}.npz"
        if digest(path) != item["weights"]:
            raise ValueError("Changed pair")
        record = directory / f"held_{i:02}.json"
        if record.exists():
            saved = read(record)
            if saved["lock"] != digest(directory / "frozen.json") or saved["test"] != digest(
                directory / "test.json"
            ):
                raise ValueError("Different held inputs")
        else:
            old, nold = panel.indices(item["incumbent"], "old", "test")
            new, nnew = panel.indices(item["expansion"], "new", "test")
            idx = np.r_[old, new]
            with np.load(path) as archive:
                predictions = {
                    k: panel.predictions(idx, archive[k], archive["basis"])[0].tolist()
                    for k in ARMS
                }
            saved = dict(
                lock=digest(directory / "frozen.json"),
                test=digest(directory / "test.json"),
                old_lengths=nold.tolist(),
                new_lengths=nnew.tolist(),
                tokens=idx.tolist(),
                predictions=predictions,
            )
            write(record, saved)
        records.append(digest(record))
        print(directory.name, "scored", i, flush=True)
    write(directory / "complete.json", dict(test=digest(directory / "test.json"), records=records))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("freeze", "score"))
    parser.add_argument("model", choices=("smol", "qwen"))
    args = parser.parse_args()
    with threadpool_limits(limits=3):
        (freeze if args.stage == "freeze" else score)(ROOT / args.model)
