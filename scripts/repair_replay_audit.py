"""Post-hoc replay comparisons on the same generated prompt buffer.

Fit a soft alternative with an equal average weight on old drift and new
regression targets. Also start from labeled joint replay, which is much less
destructive than new-only fitting, and apply the same projected repair.
"""

import argparse
from pathlib import Path

import numpy as np
from io_utils import digest, read, write
from repair_benchmark import ROOT, Panel, remove_span, ridge, row_basis
from repair_benchmark_report import calls
from threadpoolctl import threadpool_limits


def compare(directory):
    dest = directory / "replay_audit"
    dest.mkdir(exist_ok=True)
    train, test = Panel(directory, "train"), Panel(directory, "test")
    results = []
    frozen = read(directory / "frozen.json")
    for i, item in enumerate(frozen["releases"]):
        data = read(directory / f"held_{i:02}.json")
        assert data["lock"] == digest(directory / "frozen.json")
        src = directory / f"pair_{i:02}.npz"
        assert item["weights"] == digest(src)
        with np.load(src) as pair:
            basis = pair["basis"]
            incumbent, replay = pair["incumbent"], pair["replay"]
        idx, _ = train.indices(item["expansion"], "new", "fit")
        new = train.x[idx].astype(float)
        buffer = directory / "generated" / f"incumbent_{item['incumbent']}.npz"
        assert read(buffer.with_suffix(".json"))["data"] == digest(buffer)
        with np.load(buffer) as features:
            old = features["x"].astype(float)
        frozen_space = row_basis(new)
        correction = ridge(remove_span(old, frozen_space), -old @ (replay - incumbent), 0.01)
        correction = remove_span(correction.T, frozen_space).T
        if abs(new @ correction).max() > 1e-6:
            raise ValueError("Replay training constraints changed")
        vectors = train.readout[train.target[idx]].astype(float) * train.norm
        rms = np.sqrt(np.mean(train.h[idx].astype(float) ** 2, axis=1) + train.eps)
        wanted = (32 * rms / np.sum(vectors**2, axis=1))[:, None] * (
            vectors @ basis.T
        ) - new @ incumbent
        weights = (len(old) + len(new)) * np.r_[
            np.full(len(new), 0.5 / len(new)), np.full(len(old), 0.5 / len(old))
        ]
        soft = ridge(
            np.vstack([new, old]),
            np.vstack([wanted, np.zeros((len(old), len(basis)))]),
            0.001,
            weights,
        )
        arms = dict(soft_unlabeled=incumbent + soft, after_replay=replay + correction)
        np.savez_compressed(dest / f"pair_{i:02}.npz", **arms)
        pred = {
            key: test.predictions(np.asarray(data["tokens"]), value, basis)[0].tolist()
            for key, value in arms.items()
        }
        write(dest / f"held_{i:02}.json", pred)
        data["predictions"].update(pred)
        data["predictions"].update(read(directory / "generated" / f"held_{i:02}.json"))
        previous = calls(test.target, data, "incumbent")[0]
        paired = {}
        for name, baseline in (
            ("generated", "soft_unlabeled"),
            ("soft_unlabeled", "specialist"),
            ("after_replay", "replay"),
            ("replay", "specialist"),
        ):
            before, prior, _ = calls(test.target, data, baseline)
            output, extra, _ = calls(test.target, data, name)
            paired[name] = dict(
                old_correct=int(output.sum()),
                new_correct=int(extra.sum()),
                retained=int((previous & output).sum()),
                healed=int((previous & ~before & output).sum()),
                damaged=int((previous & before & ~output).sum()),
                new_lost=int((prior & ~extra).sum()),
                new_gained=int((~prior & extra).sum()),
            )
        results.append(paired)
        print(directory.name, "replay audit", i, flush=True)
    total = {
        a: {key: sum(r[a][key] for r in results) for key in metrics}
        for a, metrics in results[0].items()
    }
    write(
        dest / "results.json",
        dict(total=total, releases=results, source=digest(Path(__file__)), post_hoc=True),
    )
    print(total, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=("smol", "qwen"))
    with threadpool_limits(limits=2):
        compare(ROOT / parser.parse_args().model)
