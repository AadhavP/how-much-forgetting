"""Rehearse old requests with the incumbent's own unrestricted greedy completions."""

import argparse
from pathlib import Path

import numpy as np
from io_utils import digest, read, write
from repair_benchmark import ROOT, Panel, ridge
from repair_benchmark_report import calls
from threadpoolctl import threadpool_limits

from forgetting import projected_repair

PLAN = Path("protocols/repair_generated_prefix_protocol.md")


def generate(directory):
    import torch
    from repair_benchmark_data import get_model

    panels = read(ROOT / "panels.json")
    dest = directory / "generated"
    dest.mkdir(exist_ok=True)
    model, tok, rev = get_model(directory.name)
    tok.padding_side = "left"
    layer = model.model.layers[-1].mlp.down_proj
    original = layer.weight.detach().clone()
    frozen = read(directory / "frozen.json")
    cache = []

    def last(module, args):
        cache.append(args[0][:, -1, :].detach().clone())

    layer.register_forward_pre_hook(last)
    for domain in range(10):
        record = dest / f"incumbent_{domain}.json"
        path = dest / f"incumbent_{domain}.npz"
        if record.exists():
            if read(record)["data"] != digest(path) or read(record)["lock"] != digest(
                directory / "frozen.json"
            ):
                raise ValueError("Different buffer cache")
            continue
        prompts = [
            (r["id"], "Request: " + r["text"] + "\nCall:")
            for r in panels["rows"]
            if r["role"] == "buffer" and r["domain"] == domain and r["side"] == "old"
        ]
        assert len(prompts) == 64
        for i in (2 * domain, 2 * domain + 1):
            pair = directory / f"pair_{i:02}.npz"
            assert digest(pair) == frozen["releases"][i]["weights"]
            with np.load(pair) as archive:
                edit = (archive["incumbent"] @ archive["basis"]).astype("f")
                if i % 2 == 0:
                    deployed = original + torch.from_numpy(edit.T)
                else:
                    torch.testing.assert_close(
                        deployed, original + torch.from_numpy(edit.T), atol=1e-6, rtol=1e-5
                    )
        rows, blocks = [], []
        with torch.inference_mode():
            layer.weight.copy_(deployed)
            for start in range(0, len(prompts), 32):
                subset = prompts[start : start + 32]
                batch = tok(
                    [p for _, p in subset],
                    padding=True,
                    return_tensors="pt",
                    add_special_tokens=False,
                )
                cache.clear()
                answer = model.generate(
                    **batch,
                    do_sample=False,
                    num_beams=1,
                    max_new_tokens=10,
                    pad_token_id=tok.eos_token_id,
                    top_p=1.0,
                    temperature=1.0,
                    top_k=50,
                    repetition_penalty=1.0,
                    use_cache=True,
                )[:, batch.input_ids.shape[1] :]
                traces = torch.stack(cache, dim=1).numpy()
                assert traces.shape[:2] == tuple(answer.shape)
                for (source, _), output, trace in zip(subset, answer.tolist(), traces):
                    length = len(output)
                    for j, token in enumerate(output):
                        if token == tok.eos_token_id or ")" in tok.decode([token]):
                            length = j + 1
                            break
                    blocks.append(trace[:length].copy())
                    rows.append(
                        dict(
                            id=source,
                            tokens=output[:length],
                            completion=tok.decode(output[:length]),
                        )
                    )
        np.savez_compressed(path, x=np.vstack(blocks))
        write(
            record,
            dict(
                rows=rows,
                data=digest(path),
                protocol=digest(PLAN),
                revision=rev,
                lock=digest(directory / "frozen.json"),
                code=digest(Path(__file__)),
            ),
        )
        print(directory.name, "generated", domain, sum(len(r["tokens"]) for r in rows), flush=True)


def fit(directory):
    panel = Panel(directory, "train")
    dest = directory / "generated"
    if (dest / "frozen.json").exists():
        raise ValueError("Existing generated-prefix fit")
    records = []
    for i, item in enumerate(read(directory / "frozen.json")["releases"]):
        path = directory / f"pair_{i:02}.npz"
        if digest(path) != item["weights"]:
            raise ValueError("Changed primary")
        with np.load(path) as pair:
            delta = pair["specialist"] - pair["incumbent"]
            specialist = pair["specialist"]
        key = item["incumbent"]
        info = read(dest / f"incumbent_{key}.json")
        features = dest / f"incumbent_{key}.npz"
        if info["protocol"] != digest(PLAN) or info["data"] != digest(features):
            raise ValueError("Changed prefix trace")
        with np.load(features) as data:
            x = data["x"].astype(float)
        indices, _ = panel.indices(item["expansion"], "new", "fit")
        new = panel.x[indices].astype(float)
        fixed = projected_repair(x, x @ delta, new)
        leak = float(abs(new @ fixed).max())
        if leak > 1e-6:
            raise ValueError("New-service training scores changed")
        save = dest / f"pair_{i:02}.npz"
        np.savez_compressed(
            save, generated=specialist + fixed, unrestricted=specialist + ridge(x, -x @ delta, 0.01)
        )
        records.append(dict(weights=digest(save), leak=leak, old_prefixes=len(x)))
        print(directory.name, "fitted", i, flush=True)
    write(
        dest / "frozen.json",
        dict(
            releases=records,
            protocol=digest(PLAN),
            primary=digest(directory / "frozen.json"),
            code=digest(Path(__file__)),
        ),
    )


def score(directory):
    dest = directory / "generated"
    lock = read(dest / "frozen.json")
    if (
        lock["protocol"] != digest(PLAN)
        or lock["primary"] != digest(directory / "frozen.json")
        or lock["code"] != digest(Path(__file__))
    ):
        raise ValueError("Changed control inputs")
    panel = Panel(directory, "test")
    controls = []
    for i, item in enumerate(lock["releases"]):
        path = dest / f"pair_{i:02}.npz"
        if digest(path) != item["weights"]:
            raise ValueError("Changed control weights")
        data = read(directory / f"held_{i:02}.json")
        assert data["lock"] == lock["primary"]
        with np.load(directory / f"pair_{i:02}.npz") as pair, np.load(path) as archive:
            pred = {
                a: panel.predictions(np.asarray(data["tokens"]), archive[a], pair["basis"])[
                    0
                ].tolist()
                for a in archive.files
            }
        write(dest / f"held_{i:02}.json", pred)
        data["predictions"].update(pred)
        old, _, _ = calls(panel.target, data, "incumbent")
        _, target, _ = calls(panel.target, data, "specialist")
        results = {}
        for a in ("specialist", "repair", "generated", "unrestricted", "replay"):
            current, new, first = calls(panel.target, data, a)
            results[a] = dict(
                retained=int((current & old).sum()),
                old_correct=int(current.sum()),
                first_kept=int((first[: len(old)] & old).sum()),
                new_correct=int(new.sum()),
                new_lost=int((target & ~new).sum()),
                new_gained=int((~target & new).sum()),
            )
        controls.append(results)
        print(directory.name, "scored", i, flush=True)
    total = {
        a: {key: sum(r[a][key] for r in controls) for key in metrics}
        for a, metrics in controls[0].items()
    }
    write(dest / "results.json", dict(total=total, releases=controls))
    print(total)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("generate", "fit", "score"))
    parser.add_argument("model", choices=("smol", "qwen"))
    args = parser.parse_args()
    with threadpool_limits(limits=2):
        {"generate": generate, "fit": fit, "score": score}[args.stage](ROOT / args.model)
