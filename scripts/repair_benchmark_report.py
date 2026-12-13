"""Recount held call outcomes and evaluate locked recovery forecasts by release."""

import argparse

import numpy as np
from io_utils import digest, read, write
from repair_benchmark import ARMS, ROOT
from scipy.stats import rankdata


def calls(panel, data, arm):
    ids = np.asarray(data["tokens"])
    lengths = np.array(data["old_lengths"] + data["new_lengths"])
    result = np.array(data["predictions"][arm]) == panel[ids]
    assert lengths.sum() == len(result)
    first = np.r_[0, lengths.cumsum()[:-1]]
    exact = np.array([v.all() for v in np.split(result, first[1:])])
    old_count = len(data["old_lengths"])
    return exact[:old_count], exact[old_count:], result[first]


def count(data, targets):
    arms = {a: calls(targets, data, a) for a in ARMS}
    incumbent = arms["incumbent"][0]
    old, new, _ = arms["specialist"]
    outcomes = {}
    for name, (english, added, first) in arms.items():
        outcomes[name] = dict(
            old_correct=int(english.sum()),
            new_correct=int(added.sum()),
            first_correct=int(first.sum()),
            retained=int((english & incumbent).sum()),
            rescued=int((english & ~incumbent).sum()),
            healed=int((english & incumbent & ~old).sum()),
            damaged=int((~english & incumbent & old).sum()),
            new_lost=int((new & ~added).sum()),
            new_gained=int((~new & added).sum()),
        )
    repair = outcomes["repair"]
    gain = repair["healed"] - repair["damaged"]
    return dict(
        old_count=len(incumbent),
        new_count=len(new),
        arms=outcomes,
        retained_gain=gain,
        retention_rate=float(gain / incumbent.sum()) if incumbent.any() else None,
        acquisition=int(new.sum() - arms["incumbent"][1].sum()),
    )


def rank_corr(pairs):
    valid = [(a, b) for a, b in pairs if a is not None and b is not None]
    if len(valid) < 3:
        return None
    x, y = np.array(valid).T
    if np.ptp(x) == 0 or np.ptp(y) == 0:
        return None
    return float(np.corrcoef(rankdata(x), rankdata(y))[0, 1])


def association(records, key):
    def corr(rows):
        return rank_corr([(r["forecasts"][key], r["retention_rate"]) for r in rows])

    omit = [
        corr([r for r in records if i not in (r["incumbent"], r["expansion"])]) for i in range(10)
    ]
    return dict(
        spearman=corr(records),
        excluding_each_domain=omit,
        n=sum(r["forecasts"][key] is not None and r["retention_rate"] is not None for r in records),
    )


def describe(records):
    arms = {}
    for arm in ARMS:
        arms[arm] = {k: sum(r["arms"][arm][k] for r in records) for k in records[0]["arms"][arm]}
    return dict(
        arms=arms,
        old_count=sum(r["old_count"] for r in records),
        new_count=sum(r["new_count"] for r in records),
        update_count=len(records),
        new_task_improved=sum(r["acquisition"] > 0 for r in records),
        repair_helped=sum(r["retained_gain"] > 0 for r in records),
        repair_hurt=sum(r["retained_gain"] < 0 for r in records),
        helped_no_accuracy_cost=sum(
            r["retained_gain"] > 0
            and r["arms"]["repair"]["new_correct"] >= r["arms"]["specialist"]["new_correct"]
            for r in records
        ),
    )


def main(name):
    directory = ROOT / name
    lock = read(directory / "frozen.json")
    completion = read(directory / "complete.json")
    meta = read(directory / "test.json")
    if completion["test"] != digest(directory / "test.json") or meta["features"] != digest(
        directory / "test.npz"
    ):
        raise ValueError("Held features changed")
    panels = read(ROOT / "panels.json")
    rows = {r["id"]: r for r in panels["rows"]}
    seen = {rows[i]["text"].casefold().strip() for i in read(directory / "train.json")["ids"]}
    assert not seen.intersection(rows[i]["text"].casefold().strip() for i in meta["ids"])
    with np.load(directory / "test.npz") as data:
        targets, starts, lengths = (data[k] for k in ("target", "starts", "lengths"))
    records = []
    assert len(lock["releases"]) == len(completion["records"]) == 20
    for i, item in enumerate(lock["releases"]):
        path = directory / f"held_{i:02}.json"
        data = read(path)
        if digest(path) != completion["records"][i] or data["lock"] != digest(
            directory / "frozen.json"
        ):
            raise ValueError("Held scores changed")
        expected = []
        for side, domain in (("old", item["incumbent"]), ("new", item["expansion"])):
            idx = [
                j
                for j, rid in enumerate(meta["ids"])
                if rows[rid]["side"] == side and rows[rid]["domain"] == domain
            ]
            assert data[side + "_lengths"] == lengths[idx].tolist()
            for j in idx:
                expected.extend(range(starts[j], starts[j] + lengths[j]))
        assert data["tokens"] == expected
        row = count(data, targets)
        row.update({k: item[k] for k in ("incumbent", "expansion", "forecasts")})
        records.append(row)
    estimates = {
        k: association(records, k) for k in records[0]["forecasts"] if k != "preview_successes"
    }
    pairs = []
    for near, far in zip(records[::2], records[1::2]):
        assert near["incumbent"] == far["incumbent"] == near["expansion"]
        assert near["arms"]["incumbent"]["old_correct"] == far["arms"]["incumbent"]["old_correct"]
        if None not in (near["retention_rate"], far["retention_rate"]):
            pairs.append(near["retention_rate"] - far["retention_rate"])
    comparison = dict(
        same_domain=describe(records[::2]),
        distant_domain=describe(records[1::2]),
        same_minus_distant_by_incumbent=pairs,
    )
    summary = describe(records)
    write(
        directory / "report.json",
        dict(summary=summary, estimates=estimates, paired=comparison, records=records),
    )
    for name, row in summary["arms"].items():
        print(name, row["retained"], row["old_correct"], row["new_correct"])
    print({k: v["spearman"] for k, v in estimates.items()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=("smol", "qwen"))
    main(parser.parse_args().model)
