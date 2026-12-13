"""Minimum shared correction on complete greedy tool calls, full vocabulary."""

import argparse
from pathlib import Path

import numpy as np
from io_utils import digest, read, write
from repair_benchmark import ROOT, Panel
from repair_benchmark_report import calls
from threadpoolctl import threadpool_limits

from forgetting import RepairError, minimum_repair
from forgetting.core import strongest

PLAN = Path("protocols/repair_call_bound_protocol.md")


def selected_calls(data, targets):
    old, _, _ = calls(targets, data, "incumbent")
    _, new, _ = calls(targets, data, "specialist")
    groups = np.split(
        np.array(data["tokens"]), np.cumsum(data["old_lengths"] + data["new_lengths"])[:-1]
    )

    def interleave(mask):
        order = np.arange(len(mask)).reshape(4, -1).T.flatten()
        return order[mask[order]][:8]

    return ([groups[j] for j in interleave(old)], [groups[len(old) + j] for j in interleave(new)])


def solve(panel, blocks, fixed):
    old, new = blocks
    old_len = sum(map(len, old))
    idx = np.concatenate(old + new)
    truth = panel.target[idx]
    x = panel.x[idx].astype(float)
    state = panel.h[idx] + x @ panel.specialist
    report = dict(status="unresolved", old_calls=len(old), new_calls=len(new), prefixes=len(idx))
    try:
        result = minimum_repair(
            x,
            state,
            panel.readout,
            truth,
            n_old=old_len,
            preserve="states" if fixed else "choices",
            gain=panel.norm,
            rms_eps=panel.eps,
        )
    except RepairError as exc:
        return dict(**report, reason=str(exc)), dict(idx=idx)
    installed = (panel.original + (panel.specialist + result.change).astype("f")) - panel.original
    actual = panel.h[idx] + panel.x[idx] @ installed
    _, fp_gap = strongest(panel.readout, panel.norm, actual, truth, 1)
    report.update(
        status="feasible",
        lower=result.lower,
        upper=result.upper,
        iterations=result.iterations,
        active=len(result.pairs),
        max_new_state_shift=result.max_state_shift,
        slack=result.slack,
        fp32_failed_positions=int((fp_gap <= 0).sum()),
        fp32_min_gap=float(fp_gap.min()),
    )
    return report, dict(
        change=result.change,
        idx=idx,
        margin=result.margins,
        pairs=result.pairs,
        multipliers=result.multipliers,
    )


def main(model):
    directory = ROOT / model
    output = directory / "call_bounds"
    output.mkdir(exist_ok=True)
    panel = Panel(directory, "test")
    manifest = read(directory / "frozen.json")
    report = {}
    for i in (0, 19):
        data = read(directory / f"held_{i:02}.json")
        assert data["lock"] == digest(directory / "frozen.json")
        path = directory / f"pair_{i:02}.npz"
        assert digest(path) == manifest["releases"][i]["weights"]
        with np.load(path) as w:
            panel.specialist = panel.delta(w["specialist"], w["basis"])
        selected = selected_calls(data, panel.target)
        if not all(selected):
            report[i] = dict(
                status="empty_panel", old_calls=len(selected[0]), new_calls=len(selected[1])
            )
            continue
        report[i] = {}
        for mode in ("states", "choices"):
            result, arrays = solve(panel, selected, mode == "states")
            np.savez_compressed(output / f"{i}_{mode}.npz", **arrays)
            report[i][mode] = result
            print(model, i, mode, result, flush=True)
    write(
        output / "results.json",
        dict(protocol=digest(PLAN), code=digest(Path(__file__)), cases=report),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=("smol", "qwen"))
    with threadpool_limits(limits=2):
        main(parser.parse_args().model)
