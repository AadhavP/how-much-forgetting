"""Rebuild the first SmolLM banking update from raw inputs in a temporary directory."""

import argparse
import tempfile
from pathlib import Path

import numpy as np
import repair_benchmark as bench
import repair_benchmark_data as data
from io_utils import read, write
from prepare_inputs import prepare
from repair_benchmark_report import count
from repair_call_bound import selected_calls, solve
from threadpoolctl import threadpool_limits


def smoke(offline):
    for name in ("smol", "clinc"):
        prepare(name, offline)
    data.prepare()
    subset = read(data.ROOT / "panels.json")
    subset["rows"] = [r for r in subset["rows"] if r["domain"] == 0]
    with tempfile.TemporaryDirectory(dir="runs") as tmp:
        bench.ROOT = data.ROOT = Path(tmp)
        write(data.ROOT / "panels.json", subset)
        d = data.ROOT / "smol"
        data.cache("smol", "train")
        train = bench.Panel(d, "train")
        arms, basis, _, _, checks = bench.fit(train, 0, 0, 20261211)
        write(d / "frozen.json", dict(smoke=True, checks=checks))
        data.cache("smol", "test")
        test = bench.Panel(d, "test")
        old, a = test.indices(0, "old", "test")
        new, b = test.indices(0, "new", "test")
        idx = np.r_[old, new]
        held = dict(
            old_lengths=a.tolist(),
            new_lengths=b.tolist(),
            tokens=idx.tolist(),
            predictions={k: test.predictions(idx, w, basis)[0].tolist() for k, w in arms.items()},
        )
        result = count(held, test.target)
        observed = {k: [v["retained"], v["new_correct"]] for k, v in result["arms"].items()}
        print("Old retained and new correct", observed)
        expected = {
            "incumbent": [6, 0],
            "specialist": [0, 57],
            "repair": [0, 37],
            "replay": [2, 42],
        }
        for arm, values in expected.items():
            if observed[arm] != values:
                raise ValueError(
                    f"Reference mismatch for {arm}: expected {values}, got {observed[arm]}"
                )
        test.specialist = test.delta(arms["specialist"], basis)
        blocks = selected_calls(held, test.target)
        for fixed, norm in ((True, 12.95045), (False, 0.96960)):
            stats, _ = solve(test, blocks, fixed)
            print(stats, flush=True)
            if stats["status"] != "feasible" or stats["fp32_failed_positions"]:
                raise ValueError("Failed witness verification")
            np.testing.assert_allclose(stats["upper"], norm, rtol=0.005)
        # Release the readout memory maps before TemporaryDirectory cleanup on Windows.
        del test, train
    print("Banking smoke check passed.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--offline", action="store_true")
    with threadpool_limits(limits=2):
        smoke(parser.parse_args().offline)
