"""Pin CLINC requests and cache per-prefix inputs for full-vocabulary model updates."""

import argparse
from hashlib import sha256
from pathlib import Path

import numpy as np
import torch
from io_utils import digest, read, write
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path("runs/repair_benchmark")
PLAN = Path("protocols/repair_benchmark_protocol.md")
MODELS = {"smol": Path("cache/smol/model"), "qwen": Path("cache/qwen")}


def normalized(text):
    return " ".join(text.casefold().split())


def hash_key(row):
    return sha256(("repair-benchmark-v1/" + normalized(row["text"])).encode()).digest()


def prepare():
    src = ROOT / "source"
    for name, entry in read(src / "sources.json").items():
        if digest(src / name) != entry["sha256"]:
            raise ValueError("Changed CLINC source")
    domains = read(src / "domains.json")
    labels = [intent for group in domains.values() for intent in group[:8]]
    assert len(set(labels)) == 80
    data = read(src / "data_full.json")
    seen = set()
    rows = []
    for split in ("train", "val", "test"):
        groups = {label: [] for label in labels}
        for i, (text, label) in enumerate(data[split]):
            key = normalized(text)
            if key in seen:
                continue
            seen.add(key)
            if label in groups:
                groups[label].append(dict(id=f"{split}/{i}", text=text, label=label))
        for label, group in groups.items():
            idx = labels.index(label)
            plan = [("fit", 0, 40), ("buffer", 40, 56)] if split == "train" else [(split, 0, 16)]
            for role, start, end in plan:
                if len(group) < end:
                    print("Shortfall", label, role, len(group), flush=True)
                for row in sorted(group, key=hash_key)[start:end]:
                    rows.append(
                        dict(
                            **row, role=role, domain=idx // 8, side="old" if idx % 8 < 4 else "new"
                        )
                    )
    record = dict(
        domains=list(domains),
        labels=labels,
        protocol=digest(PLAN),
        source=digest(src / "sources.json"),
        rows=rows,
    )
    path = ROOT / "panels.json"
    if path.exists() and read(path) != record:
        raise ValueError("Panel already exists and differs")
    write(path, record)
    print(len(rows), "requests", flush=True)


def get_model(name):
    torch.set_num_threads(4)
    path = MODELS[name]
    receipt = read(path / "receipt.json" if name == "qwen" else path.parent / "model_info.json")
    expected = receipt["files" if name == "qwen" else "files_sha256"]
    for item in ("model.safetensors", "config.json", "tokenizer.json"):
        if digest(path / item) != expected[item]:
            raise ValueError(f"Changed checkpoint file {item}")
    tok = AutoTokenizer.from_pretrained(path, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        path, local_files_only=True, dtype=torch.float32
    ).eval()
    return model, tok, receipt["revision"]


def encode(tok, row):
    request = tok.encode("Request: " + row["text"] + "\nCall:", add_special_tokens=False)
    tool = tok.encode(" " + row["label"] + "()", add_special_tokens=False)
    return request, tool


@torch.inference_mode()
def cache(name, phase):
    directory = ROOT / name
    directory.mkdir(exist_ok=True)
    info = read(ROOT / "panels.json")
    if digest(PLAN) != info["protocol"]:
        raise ValueError("Design changed")
    if phase == "test" and not (directory / "frozen.json").is_file():
        raise ValueError("Freeze forecast and edits before scoring held requests")
    model, tok, rev = get_model(name)
    layer = model.model.layers[-1].mlp.down_proj
    capture = {}

    def before_layer(module, args):
        capture["x"] = args[0]

    def before_norm(module, args):
        capture["h"] = args[0]

    layer.register_forward_pre_hook(before_layer)
    model.model.norm.register_forward_pre_hook(before_norm)
    if phase == "train":
        np.save(directory / "readout.npy", model.lm_head.weight.numpy())
        np.save(directory / "norm.npy", model.model.norm.weight.numpy())
        np.save(directory / "original.npy", layer.weight.numpy().T)
    rows = [r for r in info["rows"] if (r["role"] == "test") == (phase == "test")]
    pairs = [encode(tok, r) for r in rows]
    lengths = np.array([len(t) for _, t in pairs])
    ends = lengths.cumsum()
    starts = ends - lengths
    values = {
        "x": np.empty((ends[-1], layer.in_features), dtype="f"),
        "h": np.empty((ends[-1], layer.out_features), dtype="f"),
    }
    order = np.argsort([len(p) + len(t) for p, t in pairs])
    for start in range(0, len(rows), 24):
        group = order[start : start + 24]
        texts = [pairs[i][0] + pairs[i][1][:-1] for i in group]
        ids = torch.full((len(group), max(map(len, texts))), tok.eos_token_id, dtype=torch.long)
        mask = torch.zeros_like(ids)
        for j, seq in enumerate(texts):
            ids[j, : len(seq)] = torch.tensor(seq)
            mask[j, : len(seq)] = 1
        model.model(input_ids=ids, attention_mask=mask, use_cache=False)
        for j, i in enumerate(group):
            token = len(pairs[i][0]) - 1
            for key in values:
                values[key][starts[i] : ends[i]] = capture[key][
                    j, token : token + lengths[i]
                ].numpy()
        if start % 480 == 0:
            print(name, phase, start + len(group), len(rows), flush=True)
    path = directory / f"{phase}.npz"
    np.savez(
        path, **values, starts=starts, lengths=lengths, target=np.concatenate([t for _, t in pairs])
    )
    write(
        directory / f"{phase}.json",
        dict(
            features=digest(path),
            revision=rev,
            panels=digest(ROOT / "panels.json"),
            ids=[r["id"] for r in rows],
            eps=model.model.norm.variance_epsilon,
            code=digest(Path(__file__)),
        ),
    )
    print(name, phase, len(rows), "requests,", int(ends[-1]), "prefixes", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", "train", "test"))
    parser.add_argument("--model", choices=MODELS, default="smol")
    args = parser.parse_args()
    if args.stage == "prepare":
        prepare()
    else:
        cache(args.model, args.stage)
