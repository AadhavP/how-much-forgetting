"""Run one part of the paper from the repository root. No paid services."""

import argparse
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def stages(study, model, offline):
    def fetch(source):
        return "prepare_inputs " + source + (" --offline" if offline else "")

    if study == "smoke":
        yield "smoke" + (" --offline" if offline else "")
        return
    if study == "figures":
        yield from (
            "repair_transfer_report",
            "repair_transfer_plot",
            "repair_failure_location",
            "repair_outcomes_plot",
        )
        return
    if study == "capacity":
        yield fetch("smol")
        yield fetch("massive")
        yield from (
            "lm_update_features train",
            "lm_update_repair fit",
            "lm_update_features test",
            "lm_update_repair score",
            "lm_update_bound",
            "repair_capacity_data",
            "repair_capacity",
            "repair_capacity_verify",
            "repair_decision_cost",
            "repair_action_verify",
            "repair_capacity_plot",
            "repair_layer_transfer fit",
            "repair_layer_transfer score",
        )
        return
    yield fetch("clinc")
    yield fetch(model)
    yield "repair_benchmark_data prepare"
    if study == "profile":
        yield from (
            "repair_profile_data",
            "repair_profile fit",
            "repair_profile score",
            "repair_profile_verify",
            "repair_profile_ranks",
        )
        return
    if study == "primary":
        yield from (
            f"repair_benchmark_data train --model {model}",
            f"repair_benchmark freeze {model}",
            f"repair_benchmark_data test --model {model}",
            f"repair_benchmark score {model}",
            f"repair_benchmark_report {model}",
            f"repair_release {model}",
            f"repair_benchmark_generate {model}",
        )
    elif study == "transfer":
        yield f"repair_transfer_cost {model}"
        yield f"recount --runs --model {model}"
    elif study == "bounds":
        yield f"repair_call_bound {model}"
        yield f"repair_call_verify {model}"
    elif study == "responses":
        for item in (
            "repair_prefix_control fit",
            "repair_prefix_control score",
            "repair_generated_prefix generate",
            "repair_generated_prefix fit",
            "repair_generated_prefix score",
            "repair_replay_audit",
            "repair_benchmark_compare",
            "repair_examples",
            "repair_release",
        ):
            yield item + " " + model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "study",
        choices=(
            "smoke",
            "primary",
            "transfer",
            "bounds",
            "responses",
            "profile",
            "capacity",
            "figures",
            "all",
        ),
    )
    parser.add_argument("--model", choices=("smol", "qwen"), default="smol")
    parser.add_argument("--offline", action="store_true")
    parser.add_argument(
        "--plan", action="store_true", help="Print exact commands without running them"
    )
    args = parser.parse_args()
    if args.study in ("profile", "capacity", "smoke", "figures", "all") and args.model == "qwen":
        parser.error("Use --model only for primary, transfer, responses or bounds")
    if sys.flags.optimize or os.environ.get("PYTHONOPTIMIZE"):
        parser.error("Reproduction requires Python assertions")
    jobs = [(args.study, args.model)]
    if args.study == "all":
        jobs = [
            (stage, model)
            for model in ("smol", "qwen")
            for stage in ("primary", "transfer", "bounds", "responses")
        ]
        jobs.extend((stage, "smol") for stage in ("profile", "capacity", "figures"))
    env = dict(os.environ, PYTHONPATH=str(ROOT / "src"), TOKENIZERS_PARALLELISM="false")
    for study, model in jobs:
        for command in stages(study, model, args.offline):
            name, *args_list = command.split()
            argv = [f"scripts/{name}.py", *args_list]
            print("+ python -B", " ".join(argv), flush=True)
            if not args.plan:
                subprocess.run([sys.executable, "-B", *argv], cwd=ROOT, env=env, check=True)


if __name__ == "__main__":
    main()
