"""Use integer validation counts to handle exact ties in the frozen previews."""

from fractions import Fraction
from pathlib import Path

import numpy as np
from io_utils import digest, read, write
from repair_benchmark_report import rank_corr

d = Path("runs/repair_benchmark/profile")
frozen, report = read(d / "frozen.json"), read(d / "report.json")
assert report["lock"] == digest(d / "frozen.json")
results = {}
for placement in ("last", "two"):
    rows = []
    for i, raw in enumerate(frozen["records"]):
        r = raw[placement]
        scores = {"free_fraction": float(Fraction(1536 - r["rank"], 1536))}
        for role, data in r["validation"].items():
            y = np.array(data["truth"])
            starts = np.r_[0, np.cumsum(data["lengths"])[:-1]]
            steps = {k: y == p for k, p in data["pred"].items()}
            hits = {k: np.logical_and.reduceat(a, starts) for k, a in steps.items()}

            def change(a, mask):
                n = int(mask.sum())
                diff = int(a["generated"][mask].sum()) - int(a["specialist"][mask].sum())
                return float(Fraction(diff, n)) if n else None

            if role == "gval":
                assert hits["incumbent"].all()
                scores["full"] = change(hits, hits["incumbent"])
                scores["first"] = change(
                    {k: a[starts] for k, a in steps.items()}, hits["incumbent"]
                )
            else:
                scores["labeled"] = change(hits, hits["incumbent"])
        for k, v in scores.items():
            given = r["forecasts"][k]
            assert (given is None and v is None) or abs(given - v) < 1e-14
        rows.append((scores, report["records"][i][placement]["rate"]))
    estimates = {}
    for key in scores:
        pairs = [(r[key], v) for r, v in rows]
        estimates[key] = dict(
            spearman=rank_corr(pairs),
            n=sum(None not in p for p in pairs),
            leave_one_out=[rank_corr(pairs[:j] + pairs[j + 1 :]) for j in range(10)],
        )
    results[placement] = dict(estimates=estimates, records=rows)
    print(placement, {k: v["spearman"] for k, v in estimates.items()})
write(d / "ranks.json", dict(results=results, report=digest(d / "report.json")))
