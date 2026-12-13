"""Follow-up ablation using every labeled old answer prefix."""

import argparse
from pathlib import Path

import numpy as np
from io_utils import digest, read, write
from repair_benchmark import ROOT, Panel, remove_span, ridge, row_basis
from repair_benchmark_report import calls
from threadpoolctl import threadpool_limits

PLAN = Path("protocols/repair_prefix_control.md")


def fit(directory):
    dest = directory / "prefix"
    dest.mkdir(exist_ok=True)
    if (dest / "frozen.json").is_file():
        raise ValueError("Control choices already saved")
    panel = Panel(directory, "train")
    records = []
    for i, item in enumerate(read(directory / "frozen.json")["releases"]):
        path = directory / f"pair_{i:02}.npz"
        if digest(path) != item["weights"]:
            raise ValueError("Different checkpoint")
        with np.load(path) as model:
            delta = model["specialist"] - model["incumbent"]
            specialist = model["specialist"]
        idx, _ = panel.indices(item["incumbent"], "old", "buffer")
        anchors, _ = panel.indices(item["expansion"], "new", "fit")
        old = panel.x[idx].astype(float)
        new = panel.x[anchors].astype(float)
        basis = row_basis(new)
        projected = remove_span(old, basis)
        wanted = -old @ delta
        fixed = remove_span(ridge(projected, wanted, 0.01).T, basis).T
        leak = float(abs(new @ fixed).max())
        if leak > 1e-6:
            raise ValueError("New prefix scores changed")
        save = dest / f"pair_{i:02}.npz"
        np.savez_compressed(
            save, full=specialist + fixed, unrestricted=specialist + ridge(old, wanted, 0.01)
        )
        records.append(dict(weights=digest(save), leak=leak, old_prefixes=len(old)))
        print(directory.name, "prefix", i, flush=True)
    write(
        dest / "frozen.json",
        dict(
            releases=records,
            protocol=digest(PLAN),
            primary=digest(directory / "frozen.json"),
            code=digest(Path(__file__)),
        ),
    )


def score(directory):
    dest = directory / "prefix"
    lock = read(dest / "frozen.json")
    if (
        lock["protocol"] != digest(PLAN)
        or lock["primary"] != digest(directory / "frozen.json")
        or lock["code"] != digest(Path(__file__))
    ):
        raise ValueError("Changed control inputs")
    panel = Panel(directory, "test")
    controls = []
    for i, item in enumerate(lock["releases"]):
        path = dest / f"pair_{i:02}.npz"
        if digest(path) != item["weights"]:
            raise ValueError("Changed control weights")
        data = read(directory / f"held_{i:02}.json")
        if data["lock"] != lock["primary"]:
            raise ValueError("Different evaluation panel")
        idx = np.asarray(data["tokens"])
        with np.load(directory / f"pair_{i:02}.npz") as pair, np.load(path) as archive:
            pred = {
                a: panel.predictions(idx, archive[a], pair["basis"])[0].tolist()
                for a in archive.files
            }
        write(dest / f"held_{i:02}.json", pred)
        data["predictions"].update(pred)
        old, _, _ = calls(panel.target, data, "incumbent")
        results = {}
        for a in ("specialist", "repair", "full", "unrestricted", "replay"):
            current, new, first = calls(panel.target, data, a)
            results[a] = dict(
                retained=int((current & old).sum()),
                old_correct=int(current.sum()),
                first_kept=int((first[: len(old)] & old).sum()),
                new_correct=int(new.sum()),
            )
        controls.append(results)
        print(directory.name, "control", i, flush=True)
    total = {
        a: {key: sum(r[a][key] for r in controls) for key in metrics}
        for a, metrics in controls[0].items()
    }
    write(dest / "results.json", dict(total=total, releases=controls))
    print(total)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("fit", "score"))
    parser.add_argument("model", choices=("smol", "qwen"))
    args = parser.parse_args()
    with threadpool_limits(limits=2):
        (fit if args.stage == "fit" else score)(ROOT / args.model)
