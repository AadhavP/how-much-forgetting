"""Independently recount transfer results and retain all release comparisons."""

import numpy as np
from io_utils import digest, read, write
from repair_benchmark import ROOT
from repair_transfer_cost import PLAN


def report(name):
    d = ROOT / name
    p = d / "transfer_cost"
    frozen = read(p / "frozen.json")
    results = read(p / "report.json")
    assert results["lock"] == digest(p / "frozen.json") and frozen["inputs"]["plan"] == digest(PLAN)
    assert frozen["inputs"]["source"] == digest(d / "frozen.json")
    with np.load(d / "test.npz") as data:
        truth = data["target"]
    with np.load(d / "train.npz") as data:
        starts, lens = data["starts"], data["lengths"]
    by_id = {r["id"]: r for r in read(ROOT / "panels.json")["rows"]}
    fit = [by_id[k] for k in read(d / "train.json")["ids"]]
    valid = {
        int(starts[i]): (r["domain"], r["side"], int(lens[i]))
        for i, r in enumerate(fit)
        if r["role"] == "val"
    }
    stats = []
    for i, item in enumerate(frozen["records"]):
        assert item["domain"] == i
        for side, blocks in zip(("old", "new"), item["indices"]):
            for t in blocks:
                assert valid[t[0]] == (i, side, len(t)) and t == list(range(t[0], t[0] + len(t)))
        file = d / f"held_{2 * i:02}.json"
        primary = read(file)
        held = read(p / f"held_{i}.json")
        assert held["lock"] == results["lock"] and held["primary"] == digest(file)
        target = truth[primary["tokens"]]
        splits = np.cumsum(primary["old_lengths"] + primary["new_lengths"])[:-1]
        hit = lambda seq: np.array([a.all() for a in np.split(np.array(seq) == target, splits)])
        good = hit(primary["predictions"]["incumbent"])[:64]
        assert good.sum() == results["records"][i]["old"]
        point = dict(domain=i, status=item["status"], old_n=int(good.sum()))
        if item["status"] == "ok":
            for info in item["solves"].values():
                assert info["fp32_failed_positions"] == 0 and info["upper"] + 1e-6 >= info["lower"]
            point["gap"] = max(info["upper"] - info["lower"] for info in item["solves"].values())
            point["ratio"] = None if item["unchanged_feasible"] else item["ratio"]
            assert item["solves"]["choices"]["lower"] <= item["solves"]["states"]["upper"] + 1e-6
        for arm, pred in held["predictions"].items():
            outcome = hit(pred)
            x = (int((outcome[:64] & good).sum()), int(outcome[64:].sum()))
            r = results["records"][i]["outcomes"][arm]
            assert x == (r["retained"], r["new"])
            point[arm] = x
        stats.append(point)
    assert len(stats) == 10
    ratios = [r["ratio"] for r in stats if r.get("ratio") is not None]
    pairs = [p for p in stats if p["status"] == "ok"]
    net = np.array([r["choices"] for r in pairs]) - np.array([r["states"] for r in pairs])
    summary = dict(
        solved=len(pairs),
        old=results["old"],
        n_ratio=len(ratios),
        min_ratio=min(ratios),
        median_ratio=float(np.median(ratios)),
        max_ratio=max(ratios),
        max_gap=max(p["gap"] for p in pairs),
        higher_old=int((net[:, 0] > 0).sum()),
        lower_old=int((net[:, 0] < 0).sum()),
        higher_new=int((net[:, 1] > 0).sum()),
        lower_new=int((net[:, 1] < 0).sum()),
        both_higher=int((net > 0).all(1).sum()),
        old_up_new_no_worse=int(((net[:, 0] > 0) & (net[:, 1] >= 0)).sum()),
    )
    print(name, summary, flush=True)
    write(p / "checks.json", dict(report=digest(p / "report.json"), summary=summary, records=stats))


if __name__ == "__main__":
    for name in ("smol", "qwen"):
        report(name)
