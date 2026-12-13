"""Fit both minimum-cost corrections on labeled validation calls, evaluate on test."""

import argparse
from pathlib import Path

import numpy as np
from io_utils import digest, read, write
from repair_benchmark import ROOT, Panel, matches, ridge
from repair_benchmark_report import calls
from repair_call_bound import solve
from threadpoolctl import threadpool_limits

PLAN = Path("protocols/repair_transfer_cost_protocol.md")


def select(panel, domain, pair):
    selected = []
    for side, arm in [("old", "incumbent"), ("new", "specialist")]:
        idx, lens = panel.indices(domain, side, "val")
        order = np.arange(64).reshape(4, -1).T.flatten()
        calls = np.split(idx, lens.cumsum()[:-1])
        p = panel.predictions(idx, pair[arm], pair["basis"])[0]
        correct = matches(p, panel.target[idx], lens)
        selected.append([calls[i] for i in order[correct[order]][:8]])
    return selected


def fit(panel, domain, pair, dest):
    panel.specialist = panel.delta(pair["specialist"], pair["basis"])
    blocks = select(panel, domain, pair)
    result = dict(domain=domain, indices=[[a.tolist() for a in b] for b in blocks], solves={})
    if not all(blocks):
        return dict(**result, status="empty")
    changes = {}
    for mode in ("states", "choices"):
        info, proof = solve(panel, blocks, mode == "states")
        result["solves"][mode] = info
        np.savez(dest / f"{domain}_{mode}.npz", **proof)
        if info["status"] == "feasible" and info["fp32_failed_positions"] == 0:
            changes[mode] = proof["change"]
    if len(changes) < 2:
        return dict(**result, status="unresolved")
    x, y = [panel.x[np.concatenate(b)].astype(float) for b in blocks]
    target = x @ (panel.delta(pair["incumbent"], pair["basis"]) - panel.specialist)
    weights = (len(x) + len(y)) * np.r_[
        np.full(len(x), 0.5 / len(x)), np.full(len(y), 0.5 / len(y))
    ]
    changes["joint"] = ridge(
        np.vstack([x, y]), np.vstack([target, np.zeros((len(y), target.shape[1]))]), 0.001, weights
    )
    path = dest / f"joint_{domain}.npy"
    np.save(path, changes["joint"])
    files = [path, dest / f"{domain}_states.npz", dest / f"{domain}_choices.npz"]
    result["ratio"] = result["solves"]["states"]["upper"] / max(
        1e-30, result["solves"]["choices"]["upper"]
    )
    result["unchanged_feasible"] = result["solves"]["states"]["upper"] == 0
    return dict(**result, status="ok", files={p.name: digest(p) for p in files})


def test(panel, record, pair, dest):
    d = panel.directory
    domain = record["domain"]
    file = d / f"held_{2 * domain:02}.json"
    assert digest(file) == read(d / "complete.json")["records"][2 * domain]
    data = read(file)
    idx = np.array(data["tokens"])
    old = calls(panel.target, data, "incumbent")[0]
    prior, added, _ = calls(panel.target, data, "specialist")
    spec = panel.delta(pair["specialist"], pair["basis"])
    predictions = {}
    outcomes = {}
    for name in ("specialist", "states", "choices", "joint"):
        if name == "specialist" or record["status"] != "ok":
            p = data["predictions"]["specialist"]
        else:
            if name == "joint":
                change = np.load(dest / f"joint_{domain}.npy")
            else:
                with np.load(dest / f"{domain}_{name}.npz") as a:
                    change = a["change"]
            delta = panel.original + (spec + change).astype("f") - panel.original
            h = (panel.h[idx] + panel.x[idx] @ delta) * panel.norm
            p = np.concatenate(
                [(h[j : j + 96] @ panel.readout.T).argmax(1) for j in range(0, len(h), 96)]
            ).tolist()
        predictions[name] = p
        data["predictions"][name] = p
        a, b, _ = calls(panel.target, data, name)
        outcomes[name] = dict(
            retained=int((a & old).sum()),
            new=int(b.sum()),
            lost=int((added & ~b).sum()),
            gained=int((~added & b).sum()),
            healed=int((old & ~prior & a).sum()),
            broken=int((old & prior & ~a).sum()),
        )
    write(
        dest / f"held_{domain}.json",
        dict(predictions=predictions, primary=digest(file), lock=digest(dest / "frozen.json")),
    )
    return dict(old=int(old.sum()), outcomes=outcomes)


def run(model):
    d = ROOT / model
    out = d / "transfer_cost"
    out.mkdir(exist_ok=True)
    inputs = dict(
        plan=digest(PLAN),
        code=digest(Path(__file__)),
        solver=digest(Path(__file__).with_name("repair_call_bound.py")),
        source=digest(d / "frozen.json"),
    )
    lock = out / "frozen.json"

    def pair(domain):
        file = d / f"pair_{2 * domain:02}.npz"
        rec = read(d / "frozen.json")["releases"][domain * 2]
        assert rec["incumbent"] == rec["expansion"] == domain and digest(file) == rec["weights"]
        return np.load(file)

    if not lock.exists():
        train = Panel(d, "train")
        records = []
        for domain in range(10):
            file = out / f"record_{domain}.json"
            if file.exists():
                value = read(file)
                assert value["inputs"] == inputs
                item = value["item"]
            else:
                with pair(domain) as p:
                    item = fit(train, domain, p, out)
                write(file, dict(inputs=inputs, item=item))
            records.append(item)
            print(model, "validation", domain, item["status"], item.get("ratio"), flush=True)
        write(lock, dict(inputs=inputs, records=records))
        del train
    frozen = read(lock)
    assert frozen["inputs"] == inputs
    held = Panel(d, "test")
    results = []
    for domain, item in enumerate(frozen["records"]):
        assert item["domain"] == domain
        for file, sha in item.get("files", {}).items():
            assert digest(out / file) == sha
        with pair(domain) as p:
            results.append(test(held, item, p, out))
        print(model, "transfer", domain, flush=True)
    total = {
        k: {j: sum(r["outcomes"][k][j] for r in results) for j in v}
        for k, v in results[0]["outcomes"].items()
    }
    write(
        out / "report.json",
        dict(lock=digest(lock), records=results, old=sum(r["old"] for r in results), total=total),
    )
    print(model, total, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=("smol", "qwen"))
    with threadpool_limits(limits=2):
        run(parser.parse_args().model)
