"""Reconstruct the main table and paired outcomes from domain-level counts."""

import argparse
import json
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ARMS = ("specialist", "states", "choices", "joint")


def load_rows(model, from_runs):
    if not from_runs:
        return json.loads((ROOT / "reference" / f"{model}.json").read_bytes())
    directory = ROOT / "runs" / "repair_benchmark" / model / "transfer_cost"
    results = json.loads((directory / "report.json").read_bytes())["records"]
    frozen = json.loads((directory / "frozen.json").read_bytes())["records"]
    rows = []
    for r, f in zip(results, frozen, strict=True):
        if f["status"] != "ok":
            raise ValueError(
                f"Domain {f['domain']} was unresolved. Inspect report.json before comparing."
            )
        rows.append(
            dict(
                domain=f["domain"],
                old_successes=r["old"],
                outcomes=r["outcomes"],
                norm_bounds={k: [v["lower"], v["upper"]] for k, v in f["solves"].items()},
            )
        )
    return rows


def summarize(rows):
    if [r["domain"] for r in rows] != list(range(10)):
        raise ValueError("Expected each of the ten domains once")
    ratios = []
    total = {name: [0, 0] for name in ARMS}
    improved = joint_gain = eligible = old = 0
    for r in rows:
        scores = r["outcomes"]
        n = r["old_successes"]
        old += n
        eligible += int(n > 0)
        if not 0 <= n <= 64:
            raise ValueError("Invalid denominator")
        base = scores["specialist"]
        for name in ARMS:
            s = scores[name]
            if not (0 <= s["retained"] <= n and 0 <= s["new"] <= 64):
                raise ValueError("Invalid count")
            if (
                base["new"] + s["gained"] - s["lost"] != s["new"]
                or base["retained"] + s["healed"] - s["broken"] != s["retained"]
            ):
                raise ValueError("Paired gains and losses do not reconcile")
            total[name][0] += s["retained"]
            total[name][1] += s["new"]
        for lower, upper in r["norm_bounds"].values():
            if not (0 < lower <= upper + 1e-6 and 0 < upper and upper - lower < 1e-6):
                raise ValueError("Check optimization interval")
        ratios.append(r["norm_bounds"]["states"][1] / r["norm_bounds"]["choices"][1])
        win = scores["choices"]["retained"] > scores["states"]["retained"]
        improved += int(win)
        joint_gain += int(win and scores["choices"]["new"] >= scores["states"]["new"])
    return dict(
        old=old,
        new=64 * len(rows),
        counts=total,
        median=statistics.median(ratios),
        eligible=eligible,
        improved=improved,
        joint_gain=joint_gain,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--runs", action="store_true", help="Check fresh runs against the archived counts"
    )
    parser.add_argument("--model", choices=("smol", "qwen", "both"), default="both")
    opts = parser.parse_args()
    for model in ("smol", "qwen") if opts.model == "both" else (opts.model,):
        result = summarize(load_rows(model, opts.runs))
        print(f"\n{model}  median state / choice cost = {result['median']:.3f}")
        print(f"{'Method':14} {'Old kept':>12} {'New correct':>14}")
        for name, (kept, new) in result["counts"].items():
            print(f"{name:14} {kept:8}/{result['old']} {new:10}/{result['new']}")
        print(
            f"Old improved in {result['improved']}/{result['eligible']} evaluable domains, "
            f"{result['joint_gain']} also matched or improved new accuracy."
        )
        if opts.runs:
            reference = summarize(load_rows(model, False))
            if (
                result["counts"] != reference["counts"]
                or abs(result["median"] - reference["median"]) > 0.005
            ):
                raise SystemExit(
                    "Reference totals or median differ. Inspect individual domains and runtime versions."
                )


if __name__ == "__main__":
    main()
