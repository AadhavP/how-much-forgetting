"""Fit a final-MLP language-model update, repair it, and test the frozen alternatives."""

import argparse
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from io_utils import digest, read, write
from lm_update_features import PROTOCOL, D, model_and_tokens, prompt
from scipy.linalg import null_space, solve
from threadpoolctl import threadpool_limits


def features(split):
    record = read(D / f"{split}.json")
    if record["features"] != digest(D / f"{split}.npz") or record["protocol"] != digest(PROTOCOL):
        raise ValueError("Inputs changed")
    rows = record["rows"]
    x = dict(np.load(D / f"{split}.npz"))
    x["label"] = np.array([r["label"] for r in rows])
    x["role"] = np.array([r["role"] for r in rows])
    np.testing.assert_allclose(logits(x, x["residual"]), x["logits"], atol=5e-5)
    return x, rows


def logits(data, residual):
    denom = np.sqrt((residual**2).mean(1, keepdims=True) + data["eps"])
    return (residual / denom) @ data["readout"].T


def finetune(data, base, roles):
    x = torch.from_numpy(data["activation"])
    z = torch.from_numpy(data["residual"]) + x @ torch.from_numpy(base)
    head = torch.from_numpy(data["readout"])
    y = torch.tensor(data["label"], dtype=torch.long)
    eps = float(data["eps"])
    masks = [torch.from_numpy(data["role"] == role) for role in roles]
    delta = torch.zeros_like(torch.from_numpy(base), requires_grad=True)
    optimizer = torch.optim.Adam([delta], lr=0.001)
    for _ in range(80):
        optimizer.zero_grad(set_to_none=True)
        losses = []
        for mask in masks:
            h = z[mask] + x[mask] @ delta
            normalized = h * torch.rsqrt(h.square().mean(1, keepdim=True) + eps)
            losses.append(F.cross_entropy(normalized @ head.T, y[mask]))
        torch.stack(losses).mean().backward()
        torch.nn.utils.clip_grad_norm_([delta], 1.0)
        optimizer.step()
    return delta.detach().numpy()


def fit():
    if (D / "freeze.json").exists():
        raise ValueError("Existing frozen models")
    data, rows = features("train")
    if len({r["id"] for r in rows}) != len(rows):
        raise ValueError("Shared training pairs")
    blank = np.zeros((data["activation"].shape[1], data["residual"].shape[1]), dtype=np.float32)
    en = finetune(data, blank, ["english"])
    delta = finetune(data, en, ["spanish"]).astype(float)
    joint = finetune(data, en, ["spanish", "buffer"])
    spanish = data["activation"][data["role"] == "spanish"].astype(float)
    buffer = data["activation"][data["role"] == "buffer"].astype(float)
    free = null_space(spanish, rcond=1e-10)
    minimum = delta - free @ (free.T @ delta)
    projected = buffer @ free
    penalty = 0.01 * np.mean((projected**2).sum(1))
    dual = solve(
        projected @ projected.T + penalty * np.eye(len(buffer)), -buffer @ delta, assume_a="pos"
    )
    repair = delta + free @ (projected.T @ dual)
    rng = np.random.default_rng(20261211)
    rotation, r = np.linalg.qr(rng.standard_normal((free.shape[1], free.shape[1])))
    rotation *= np.where(np.diag(r) < 0, -1.0, 1.0)
    random = minimum + free @ (rotation @ (free.T @ repair))
    np.testing.assert_allclose(repair.T @ repair, random.T @ random, atol=1e-8)
    candidates = dict(
        incumbent=blank,
        spanish=delta,
        minimum=minimum,
        repair=repair,
        random=random,
        quarter=0.25 * delta,
        half=0.5 * delta,
        three_quarters=0.75 * delta,
        joint=joint,
    )
    errors = {a: float(abs(spanish @ (v - delta)).max()) for a, v in candidates.items()}
    if max(errors[a] for a in ("minimum", "repair", "random")) > 1e-8:
        raise ValueError("Spanish anchors changed")
    weights = {a: v + en.astype(float) for a, v in candidates.items()}
    np.savez_compressed(D / "weights.npz", **weights)
    accuracy = {}
    for a, w in weights.items():
        actions = logits(data, data["residual"] + data["activation"] @ w).argmax(1)
        accuracy[a] = {
            role: int(((actions == data["label"]) & (data["role"] == role)).sum())
            for role in ("english", "spanish", "buffer")
        }
    write(
        D / "freeze.json",
        dict(
            code=digest(Path(__file__)),
            protocol=digest(PROTOCOL),
            weights=digest(D / "weights.npz"),
            train=digest(D / "train.json"),
            free_dim=free.shape[1],
            spanish_anchor_max_error=errors,
            training_correct=accuracy,
            penalty=penalty,
            update_norm={a: float(np.linalg.norm(v)) for a, v in candidates.items()},
        ),
    )
    print("Frozen", accuracy, flush=True)


def score():
    lock = read(D / "freeze.json")
    for key, path in [
        ("code", Path(__file__)),
        ("weights", D / "weights.npz"),
        ("train", D / "train.json"),
        ("protocol", PROTOCOL),
    ]:
        if digest(path) != lock[key]:
            raise ValueError("Frozen input has changed")
    test, rows = features("test")
    train, train_rows = features("train")
    if {r["id"] for r in rows} & {r["id"] for r in train_rows}:
        raise ValueError("Source pair overlap")
    weights = dict(np.load(D / "weights.npz"))
    model, tok, ids = model_and_tokens()
    layer = model.model.layers[-1].mlp.down_proj
    original = layer.weight.detach().clone()
    surface = {}
    predictions = {}
    # Run full forward checks on one example of each intent and language.
    sample = list(range(0, len(rows), 24))
    batch = tok(
        [prompt(rows[i]) for i in sample],
        return_tensors="pt",
        padding=True,
        add_special_tokens=False,
    )
    last = (torch.arange(len(sample)), batch.attention_mask.sum(1) - 1)
    anchor = train["role"] == "spanish"
    target = train["activation"][anchor] @ weights["spanish"]
    with torch.inference_mode():
        for a, w in weights.items():
            layer.weight.copy_(original + torch.tensor(w.T, dtype=original.dtype))
            effective = (layer.weight.double() - original.double()).numpy().T
            out = logits(test, test["residual"] + test["activation"] @ effective)
            native = (
                model.model(**batch, use_cache=False).last_hidden_state[last]
                @ model.lm_head.weight[ids].T
            )
            gap = float(abs(out[sample] - native.numpy()).max())
            if gap > 0.001 or not np.array_equal(out[sample].argmax(1), native.argmax(1).numpy()):
                raise ValueError(f"Folded logits differ for {a}: {gap}")
            predictions[a] = out.argmax(1)
            surface[a] = dict(
                native_probe_error=gap,
                training_mlp_error=float(
                    abs(train["activation"][anchor] @ effective - target).max()
                ),
            )
    en = test["role"] == "english"
    es = ~en
    y = test["label"]
    old = en & (predictions["incumbent"] == y)
    ref = predictions["spanish"]
    outcomes = {}
    for a, p in predictions.items():
        correct = p == y
        outcomes[a] = dict(
            english=int((correct & en).sum()),
            spanish=int((correct & es).sum()),
            retained=int((correct & old).sum()),
            rescued=int((correct & en & ~old).sum()),
            healed=int((old & (ref != y) & correct).sum()),
            new_losses=int((old & (ref == y) & ~correct).sum()),
            spanish_changed=int((es & (p != ref)).sum()),
        )
        print(a, outcomes[a], flush=True)
    write(
        D / "results.json",
        dict(
            lock=digest(D / "freeze.json"),
            test=digest(D / "test.json"),
            pairs=int(en.sum()),
            outcomes=outcomes,
            checks=surface,
            predictions={a: p.tolist() for a, p in predictions.items()},
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("fit", "score"))
    torch.set_num_threads(3)
    with threadpool_limits(limits=3):
        (fit if parser.parse_args().stage == "fit" else score)()
