"""Locate first errors on previously correct calls. Never read past the first error."""

import numpy as np
from io_utils import digest, read, write
from repair_benchmark import ROOT
from tokenizers import Tokenizer


def report(name, model_path):
    d = ROOT / name
    tok = Tokenizer.from_file(model_path + "/tokenizer.json")
    encode = lambda s: tok.encode(s, add_special_tokens=False).ids
    suffix = encode("()")
    assert len(suffix) == 1
    for label in read(ROOT / "panels.json")["labels"]:
        assert encode(" " + label + "()") == encode(" " + label) + suffix
    with np.load(d / "test.npz") as test:
        truth = test["target"]
    cmp = read(d / "comparison.json")
    categories = ["first", "inside_service", "parentheses", "success"]
    transitions = np.zeros((4, 4), dtype=int)
    counts = {}
    blocks = []
    for i in range(20):
        file = f"held_{i:02}.json"
        row = read(d / file)
        assert digest(d / file) == read(d / "complete.json")["records"][i]
        pred = row["predictions"]
        pred["generated"] = read(d / "generated" / file)["generated"]
        pred["reference_prefix"] = read(d / "prefix" / file)["full"]
        pred.update(read(d / "replay_audit" / file))
        idx = row["tokens"]
        start = 0
        block = np.zeros_like(transitions)
        for n in row["old_lengths"]:
            span = slice(start, start + n)
            start += n
            y = truth[idx[span]]
            assert y[-1] == suffix[0] and n >= 2
            if not np.array_equal(pred["incumbent"][span], y):
                continue
            codes = {}
            for k, p in pred.items():
                errors = np.flatnonzero(y != p[span])
                code = (
                    3
                    if not len(errors)
                    else 0
                    if errors[0] == 0
                    else 2
                    if errors[0] == n - 1
                    else 1
                )
                codes[k] = code
                counts.setdefault(k, [0] * 4)[code] += 1
            block[codes["repair"], codes["generated"]] += 1
        blocks.append(block.tolist())
        transitions += block
    for k, values in counts.items():
        assert values[-1] == cmp["totals"][k][0]
    write(
        d / "location.json",
        dict(
            categories=categories,
            counts=counts,
            prompt_rows_generated_columns=transitions.tolist(),
            by_release=blocks,
            comparison=digest(d / "comparison.json"),
        ),
    )
    print(name, counts["repair"], counts["generated"], transitions, flush=True)


if __name__ == "__main__":
    report("smol", "cache/smol/model")
    report("qwen", "cache/qwen")
