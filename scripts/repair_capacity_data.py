"""Extra protected Spanish activations for the finite-panel cost curve."""

from hashlib import sha256
from pathlib import Path

import numpy as np
import torch
from io_utils import digest, read, write
from lm_update_features import DATA, LABELS, D, model_and_tokens, prompt

OUTPUT = D / "capacity"
PLAN = Path("protocols/repair_capacity_protocol.md")


def order(row):
    return sha256(f"cost-curve-v1/{row['id']}".encode()).digest()


@torch.inference_mode()
def main():
    OUTPUT.mkdir(exist_ok=True)
    meta = read(DATA / "features.json")
    source = DATA / "train_pairs.json"
    if digest(source) != meta["splits"]["train"]["pairs_hash"]:
        raise ValueError("Source pairs changed")
    exclude = {r["id"] for split in ("train", "test") for r in read(D / f"{split}.json")["rows"]}
    pool = [r for r in read(source) if r["id"] not in exclude and meta["labels"][r["y"]] in LABELS]
    rows = [dict(id=r["id"], text=r["es"]) for r in sorted(pool, key=order)[:1024]]
    assert len(set(r["id"] for r in rows)) == 1024
    model, tokenizer, ids = model_and_tokens()
    capture = {}

    def hook(module, args):
        capture["input"] = args[0]

    model.model.layers[-1].mlp.down_proj.register_forward_pre_hook(hook)

    def final(module, args):
        capture["residual"] = args[0]

    model.model.norm.register_forward_pre_hook(final)
    texts = [prompt(r) for r in rows]
    indices = np.argsort([len(s) for s in tokenizer(texts, add_special_tokens=False).input_ids])
    batches = {"input": [], "residual": []}
    for start in range(0, len(indices), 24):
        batch = tokenizer(
            [texts[i] for i in indices[start : start + 24]],
            add_special_tokens=False,
            padding=True,
            return_tensors="pt",
        )
        model.model(**batch, use_cache=False)
        last = batch.attention_mask.sum(1) - 1
        for key in batches:
            batches[key].append(capture[key][torch.arange(len(last)), last].numpy())
        if start % 240 == 0:
            print(start + len(last), "/", len(rows), flush=True)
    path = OUTPUT / "extra.npz"
    np.savez(path, **{key: np.concatenate(v)[np.argsort(indices)] for key, v in batches.items()})
    write(
        OUTPUT / "data.json",
        dict(
            rows=rows,
            features=digest(path),
            protocol=digest(PLAN),
            token_ids=ids,
            source=digest(source),
            code=digest(Path(__file__)),
        ),
    )


if __name__ == "__main__":
    main()
