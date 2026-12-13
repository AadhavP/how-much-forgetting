"""Check cached greedy-match indicators with actual free generation on stored pairs."""

import argparse

import numpy as np
import torch
from io_utils import digest, read, write
from repair_benchmark_data import ROOT, encode, get_model


@torch.inference_mode()
def verify(name):
    directory = ROOT / name
    lock = read(directory / "frozen.json")
    test = read(directory / "test.json")
    done = read(directory / "complete.json")
    panels = read(ROOT / "panels.json")
    model, tok, revision = get_model(name)
    assert revision == test["revision"]
    original = model.model.layers[-1].mlp.down_proj.weight.detach().clone()
    index = {identifier: i for i, identifier in enumerate(test["ids"])}
    examples = [r for r in panels["rows"] if r["role"] == "test"]
    with np.load(directory / "test.npz") as features:
        starts = features["starts"]
    checks = []
    for release in (0, 19):
        item = lock["releases"][release]
        path = directory / f"pair_{release:02}.npz"
        record = directory / f"held_{release:02}.json"
        assert digest(path) == item["weights"] and digest(record) == done["records"][release]
        saved = read(record)
        selected = {}
        for row in examples:
            expected = item["incumbent"] if row["side"] == "old" else item["expansion"]
            if expected == row["domain"]:
                selected.setdefault(row["label"], row)
        assert len(selected) == 8
        rows = list(selected.values())
        requests = [encode(tok, r) for r in rows]
        length = max(len(prompt) for prompt, _ in requests)
        ids = torch.full((len(rows), length), tok.eos_token_id, dtype=torch.long)
        mask = torch.zeros_like(ids)
        for j, (prompt, _) in enumerate(requests):
            ids[j, -len(prompt) :] = torch.tensor(prompt)
            mask[j, -len(prompt) :] = 1
        with np.load(path) as weights:
            for arm in ("incumbent", "specialist", "repair", "replay"):
                change = torch.tensor((weights[arm] @ weights["basis"]).T, dtype=original.dtype)
                model.model.layers[-1].mlp.down_proj.weight.copy_(original + change)
                generated = model.generate(
                    input_ids=ids,
                    attention_mask=mask,
                    do_sample=False,
                    num_beams=1,
                    max_new_tokens=max(len(t) for _, t in requests),
                    pad_token_id=tok.eos_token_id,
                    top_p=1.0,
                    temperature=1.0,
                    top_k=50,
                    repetition_penalty=1.0,
                    use_cache=True,
                )[:, length:]
                for row, (_, target), output in zip(rows, requests, generated.tolist()):
                    pos = saved["tokens"].index(int(starts[index[row["id"]]]))
                    cached = saved["predictions"][arm][pos : pos + len(target)]
                    first_mismatch = next(
                        (j for j, (a, b) in enumerate(zip(target, cached)) if a != b), len(target)
                    )
                    compare = min(len(target), first_mismatch + 1)
                    checks.append(
                        dict(
                            release=release,
                            arm=arm,
                            id=row["id"],
                            target=row["label"],
                            response=tok.decode(output[: len(target)]),
                            match=output[: len(target)] == target,
                            cached_match=cached == target,
                            prefix_matches=output[:compare] == cached[:compare],
                        )
                    )
        print(name, release, len(checks), "checks", flush=True)
    mismatch = sum(r["match"] != r["cached_match"] for r in checks)
    disagree = sum(not r["prefix_matches"] for r in checks)
    write(
        directory / "generation_check.json",
        dict(exact_match_discrepancies=mismatch, token_discrepancies=disagree, checks=checks),
    )
    print(name, "match differences", mismatch, "token differences", disagree)
    if mismatch or disagree:
        raise ValueError("Free generation disagrees with cached predictions. Inspect generation_check.json.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=("smol", "qwen"))
    verify(parser.parse_args().model)
