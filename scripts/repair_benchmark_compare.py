"""Pair every call across all releases and ablations, preserving shared request blocks."""

import argparse

import numpy as np
from io_utils import digest, read, write
from repair_benchmark import ROOT


def compare(name):
    d = ROOT / name
    primary = read(d / "report.json")
    labels = {r["id"]: r for r in read(ROOT / "panels.json")["rows"]}
    cases = [labels[i] for i in read(d / "test.json")["ids"]]
    with np.load(d / "test.npz") as data:
        truth = data["target"]
        lookup = {int(start): r for start, r in zip(data["starts"], cases)}
    records = []
    samples = {}
    totals = {}
    for i, record in enumerate(primary["records"]):
        held = read(d / f"held_{i:02}.json")
        pred = held["predictions"]
        pred["reference_prefix"] = read(d / "prefix" / f"held_{i:02}.json")["full"]
        pred["generated"] = read(d / "generated" / f"held_{i:02}.json")["generated"]
        pred.update(read(d / "replay_audit" / f"held_{i:02}.json"))
        indices = np.array(held["tokens"])
        lengths = held["old_lengths"] + held["new_lengths"]
        old_n = len(held["old_lengths"])
        starts = np.r_[0, np.cumsum(lengths)[:-1]]
        old = np.arange(len(starts)) < old_n
        hit = {}
        for k, v in pred.items():
            hits = truth[indices] == v
            hit[k] = np.array([hits[j : j + n].all() for j, n in zip(starts, lengths)])
            if k in record["arms"]:
                assert hit[k][old].sum() == record["arms"][k]["old_correct"]
                assert hit[k][~old].sum() == record["arms"][k]["new_correct"]
        good = old & hit["incumbent"]
        contrasts = {}
        for a, b in (
            ("generated", "repair"),
            ("generated", "reference_prefix"),
            ("generated", "replay"),
            ("generated", "soft_unlabeled"),
            ("after_replay", "replay"),
            ("generated", "specialist"),
        ):
            key = f"{a}_vs_{b}"
            contrasts[key] = dict(
                gain=int((good & hit[a] & ~hit[b]).sum()),
                loss=int((good & ~hit[a] & hit[b]).sum()),
                new_gain=int((~old & hit[a] & ~hit[b]).sum()),
                new_loss=int((~old & ~hit[a] & hit[b]).sum()),
            )
        first = np.asarray(pred["repair"])[starts] == truth[indices[starts]]
        for category, mask in (
            ("later_token_recovered", good & first & ~hit["repair"] & hit["generated"]),
            ("old_regression", good & hit["repair"] & ~hit["generated"]),
            ("new_regression", ~old & hit["specialist"] & ~hit["generated"]),
        ):
            if mask.any() and category not in samples:
                j = np.flatnonzero(mask)[0]
                samples[category] = dict(release=i, **lookup[int(indices[starts[j]])])
        for key in pred:
            counts = np.array(
                [
                    int((good & hit[key]).sum()),
                    int((old & hit[key]).sum()),
                    int((~old & hit[key]).sum()),
                ]
            )
            totals[key] = totals.get(key, np.zeros(3, dtype=int)) + counts
        records.append(contrasts)
    summary = {}
    for key in records[0]:
        values = [r[key] for r in records]
        net = np.array([v["gain"] - v["loss"] for v in values])
        new = np.array([v["new_gain"] - v["new_loss"] for v in values])
        # Each paired incumbent and its counterpart five domains away use
        # the same four sets of calls. Keep the four releases together.
        summary[key] = dict(
            healed=sum(v["gain"] for v in values),
            broken=sum(v["loss"] for v in values),
            additional_correct_new=sum(v["new_gain"] for v in values),
            lost_correct_new=sum(v["new_loss"] for v in values),
            improved=int((net > 0).sum()),
            worse=int((net < 0).sum()),
            matched_improvement=int(((net > 0) & (new >= 0)).sum()),
            net_old_by_block=net.reshape(2, 5, 2).sum((0, 2)).tolist(),
            net_new_by_block=new.reshape(2, 5, 2).sum((0, 2)).tolist(),
        )
    results = dict(
        columns=["old_retained", "all_old_correct", "all_new_correct"],
        totals={k: v.tolist() for k, v in totals.items()},
        summary=summary,
        samples=samples,
        paired=records,
        primary=digest(d / "report.json"),
    )
    write(d / "comparison.json", results)
    print(name, results["totals"], summary["generated_vs_repair"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=("smol", "qwen"))
    compare(parser.parse_args().model)
