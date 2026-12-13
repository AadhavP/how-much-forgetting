"""Cache the inputs to the last MLP of the local instruction model."""

import argparse
from hashlib import sha256
from pathlib import Path

import numpy as np
import torch
from io_utils import digest, read, write
from transformers import AutoModelForCausalLM, AutoTokenizer

D = Path("runs/lm_update_pilot")
DATA = Path("runs/massive")
SOURCE = Path("cache/smol")
PROTOCOL = Path("protocols/lm_update_pilot_protocol.md")
LABELS = [
    "weather_query",
    "play_music",
    "alarm_set",
    "email_sendemail",
    "calendar_query",
    "calendar_set",
    "play_radio",
    "news_query",
]


def panel(held):
    split = "test" if held else "train"
    meta = read(DATA / "features.json")
    path = DATA / f"{split}_pairs.json"
    if digest(path) != meta["splits"][split]["pairs_hash"]:
        raise ValueError("Changed MASSIVE pairs")
    rows = read(path)
    groups = []
    for intent in LABELS:
        subset = [r for r in rows if meta["labels"][r["y"]] == intent]
        groups.append(
            sorted(subset, key=lambda r: sha256(f"last-mlp-v1/{r['id']}".encode()).digest())
        )
    plan = (
        [("english", "en", 0, 24), ("spanish", "es", 0, 24)]
        if held
        else [("english", "en", 0, 64), ("spanish", "es", 64, 112), ("buffer", "en", 112, 144)]
    )
    result = []
    for role, lang, start, end in plan:
        for label, group in enumerate(groups):
            if len(group) < end:
                raise ValueError("Not enough paired requests")
            for r in group[start:end]:
                result.append(dict(role=role, id=r["id"], label=label, text=r[lang]))
    return result


def prompt(row):
    return "Request: " + row["text"] + "\nTool:"


def model_and_tokens():
    torch.set_num_threads(4)
    path = SOURCE / "model"
    if (
        digest(path / "model.safetensors")
        != read(SOURCE / "model_info.json")["files_sha256"]["model.safetensors"]
    ):
        raise ValueError("Model checkpoint changed")
    tok = AutoTokenizer.from_pretrained(path, local_files_only=True)
    tok.pad_token = tok.eos_token
    tok.padding_side = "right"
    options = [tok.encode(" " + a, add_special_tokens=False) for a in "ABCDEFGH"]
    if any(len(ids) != 1 for ids in options):
        raise ValueError(f"Non-single tool tokens {options}")
    model = AutoModelForCausalLM.from_pretrained(
        path, local_files_only=True, dtype=torch.float32
    ).eval()
    return model, tok, [ids[0] for ids in options]


@torch.inference_mode()
def run(held):
    if held and not (D / "freeze.json").exists():
        raise ValueError("Freeze models before encoding held requests")
    split = "test" if held else "train"
    D.mkdir(exist_ok=True)
    rows = panel(held)
    model, tok, ids = model_and_tokens()
    last = model.model.layers[-1].mlp.down_proj
    norm = model.model.norm
    capture = {}

    def inputs(module, args):
        capture["activation"] = args[0]

    def before_norm(module, args):
        capture["residual"] = args[0]

    last.register_forward_pre_hook(inputs)
    norm.register_forward_pre_hook(before_norm)
    encoded = tok([prompt(r) for r in rows], add_special_tokens=False)
    order = np.argsort([len(v) for v in encoded.input_ids])
    arrays = {key: [] for key in ("activation", "residual", "logits")}
    for start in range(0, len(rows), 24):
        ix = order[start : start + 24]
        batch = tok(
            [prompt(rows[j]) for j in ix],
            padding=True,
            return_tensors="pt",
            add_special_tokens=False,
        )
        result = model.model(**batch, use_cache=False).last_hidden_state
        idx = (torch.arange(len(ix)), batch.attention_mask.sum(1) - 1)
        for k in capture:
            arrays[k].append(capture[k][idx].numpy())
        arrays["logits"].append((result[idx] @ model.lm_head.weight[ids].T).numpy())
        if start % 240 == 0:
            print(split, start + len(ix), len(rows), flush=True)
    np.savez(
        D / f"{split}.npz",
        **{k: np.concatenate(v)[np.argsort(order)] for k, v in arrays.items()},
        readout=(model.lm_head.weight[ids] * norm.weight).numpy(),
        eps=norm.variance_epsilon,
    )
    write(
        D / f"{split}.json",
        dict(
            rows=rows,
            token_ids=ids,
            protocol=digest(PROTOCOL),
            features=digest(D / f"{split}.npz"),
            model=read(SOURCE / "model_info.json")["revision"],
            code=digest(Path(__file__)),
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("split", choices=("train", "test"))
    run(parser.parse_args().split == "test")
