"""Move a Spanish language update upstream, then repair the downstream block."""

import argparse
from pathlib import Path

import numpy as np
import torch
from io_utils import digest, read, write
from lm_update_features import D, model_and_tokens, prompt
from lm_update_repair import features, logits
from repair_benchmark import remove_span, ridge, row_basis
from threadpoolctl import threadpool_limits

OUT = D / "layer_transfer"
PLAN = Path("protocols/repair_layer_transfer_protocol.md")
PLACEMENTS = {"upstream": 1.0, "two_block": 0.5}


class Capture:
    def __init__(self):
        self.model, self.tokenizer, self.tokens = model_and_tokens()
        self.layers = self.model.model.layers
        self.down = self.layers[-2].mlp.down_proj
        self.base = self.down.weight.detach().clone()
        self.values = {}
        for module, key in [
            (self.down, "early"),
            (self.layers[-1], "stream"),
            (self.layers[-1].mlp.down_proj, "x"),
            (self.model.model.norm, "h"),
        ]:

            def capture(module, args, key=key):
                self.values[key] = args[0]

            module.register_forward_pre_hook(capture)

    def batches(self, rows):
        prompts = [prompt(r) for r in rows]
        order = np.argsort(
            [len(s) for s in self.tokenizer(prompts, add_special_tokens=False).input_ids]
        )
        for j in range(0, len(rows), 24):
            ids = order[j : j + 24]
            batch = self.tokenizer(
                [prompts[i] for i in ids],
                add_special_tokens=False,
                padding=True,
                return_tensors="pt",
            )
            yield ids, batch, (torch.arange(len(ids)), batch.attention_mask.sum(1) - 1)

    def trace(self, rows, keep_stream=False):
        stored = []
        last = {}
        for ids, batch, index in self.batches(rows):
            self.model.model(**batch, use_cache=False)
            for key in ("early", "x", "h"):
                value = self.values[key][index].numpy()
                if key not in last:
                    last[key] = np.empty((len(rows), value.shape[1]), dtype="f")
                last[key][ids] = value
            if keep_stream:
                stored.append(
                    (ids, batch.attention_mask, index, self.values["stream"], self.values["early"])
                )
        return last, stored

    def change(self, up):
        self.down.weight.copy_(self.base + torch.tensor(up.T, dtype=self.base.dtype))

    def last_block(self, stored, up, count):
        rounded = (self.base + torch.tensor(up.T, dtype=self.base.dtype)) - self.base
        last = {}
        self.model.model.layers = torch.nn.ModuleList([self.layers[-1]])
        try:
            for ids, mask, index, stream, early in stored:
                updated = stream + early @ rounded.T
                self.model.model(inputs_embeds=updated, attention_mask=mask, use_cache=False)
                for key in ("x", "h"):
                    v = self.values[key][index].numpy()
                    if key not in last:
                        last[key] = np.empty((count, v.shape[1]), dtype="f")
                    last[key][ids] = v
        finally:
            self.model.model.layers = self.layers
        return last


def effective(original, w):
    return (original + w.astype("f")).astype(float) - original


@torch.inference_mode()
def fit():
    if (OUT / "freeze.json").exists():
        raise ValueError("Layer-transfer fits already frozen")
    OUT.mkdir(exist_ok=True)
    data, rows = features("train")
    indices = np.flatnonzero(data["role"] != "english")
    spanish = data["role"][indices] == "spanish"
    buffer = ~spanish
    capture = Capture()
    raw, stored = capture.trace([rows[i] for i in indices], True)
    original = capture.layers[-1].mlp.down_proj.weight.numpy().T
    with np.load(D / "weights.npz") as prior:
        incumbent = prior["incumbent"]
        teacher = prior["spanish"]
    initial = raw["h"] + raw["x"] @ effective(original, incumbent)
    target = raw["h"] + raw["x"] @ effective(original, teacher)
    first = ridge(raw["early"][spanish].astype(float), (target - initial)[spanish], 0.001)
    check = capture.last_block(stored, 0 * first, len(indices))
    for k in ("x", "h"):
        np.testing.assert_allclose(raw[k], check[k], atol=1e-5, rtol=1e-5)
    records = {}
    for name, strength in PLACEMENTS.items():
        up = strength * first
        last = capture.last_block(stored, up, len(indices))
        x = last["x"].astype(float)
        new, old = x[spanish], x[buffer]
        baseline = last["h"] + x @ effective(original, incumbent)
        downstream = incumbent.copy()
        if name == "two_block":
            downstream += ridge(new, (target - baseline)[spanish], 0.001)
        after = last["h"] + x @ effective(original, downstream)
        wanted = (initial - after)[buffer]
        protected = row_basis(new)
        free = remove_span(old, protected)
        corr = remove_span(ridge(free, wanted, 0.01).T, protected).T
        rng = np.random.default_rng(20261211)
        _, s, v = np.linalg.svd(corr, full_matrices=False)
        gaussian = rng.standard_normal((len(s), len(corr)))
        frame, r = np.linalg.qr(remove_span(gaussian, protected).T)
        frame *= np.where(r.diagonal() < 0, -1.0, 1.0)
        random = (frame * s) @ v
        np.testing.assert_allclose(corr.T @ corr, random.T @ random, atol=1e-7)
        replay_x = np.vstack([new, old])
        replay_y = np.vstack([np.zeros_like(after[spanish]), wanted])
        weights = (
            len(x) * np.r_[np.full(len(new), 0.5 / len(new)), np.full(len(old), 0.5 / len(old))]
        )
        arms = dict(
            specialist=downstream,
            repair=downstream + corr,
            random=downstream + random,
            unrestricted=downstream + ridge(old, wanted, 0.01),
            soft_replay=downstream + ridge(replay_x, replay_y, 0.01, weights),
        )
        path = OUT / (name + ".npz")
        np.savez_compressed(path, up=up, **arms)
        predicted = logits(data, after[spanish]).argmax(1)
        fixed = last["h"][spanish] + new @ effective(original, arms["repair"])
        changed = int((logits(data, fixed).argmax(1) != predicted).sum())
        exact = float(abs(new @ corr).max())
        if exact > 1e-6:
            raise ValueError("Protected states changed")
        records[name] = dict(
            weights=digest(path),
            anchor_error=exact,
            rounded_anchor_changes=changed,
            training_correct=int((predicted == data["label"][indices][spanish]).sum()),
            teacher_agreement=int((predicted == logits(data, target[spanish]).argmax(1)).sum()),
        )
        print(name, records[name], flush=True)
    write(
        OUT / "freeze.json",
        dict(
            placements=records,
            source=digest(D / "weights.npz"),
            code=digest(Path(__file__)),
            protocol=digest(PLAN),
            training=digest(D / "train.json"),
        ),
    )


@torch.inference_mode()
def score():
    lock = read(OUT / "freeze.json")
    for key, path in (
        ("source", D / "weights.npz"),
        ("code", Path(__file__)),
        ("protocol", PLAN),
        ("training", D / "train.json"),
    ):
        if lock[key] != digest(path):
            raise ValueError("Layer transfer inputs changed")
    data, rows = features("test")
    en = data["role"] == "english"
    y = data["label"]
    pilot = read(D / "results.json")["predictions"]
    old = en & (y == pilot["incumbent"])
    capture = Capture()
    layer = capture.layers[-1].mlp.down_proj
    baseline = layer.weight.numpy().T.copy()
    summary = {}
    for name, rec in lock["placements"].items():
        path = OUT / (name + ".npz")
        if digest(path) != rec["weights"]:
            raise ValueError("Different placement checkpoint")
        arms = dict(np.load(path))
        capture.change(arms.pop("up"))
        layer.weight.copy_(torch.tensor(baseline.T))
        # The upstream change is applied to all prompt tokens in the original model.
        last, _ = capture.trace(rows)
        predictions = {}
        outcomes = {}
        for arm, w in arms.items():
            h = last["h"] + last["x"] @ effective(baseline, w)
            p = logits(data, h).argmax(1)
            predictions[arm] = p.tolist()
            ref = np.array(predictions["specialist"])
            outcomes[arm] = dict(
                english=int((en & (p == y)).sum()),
                retained=int((old & (p == y)).sum()),
                spanish=int((~en & (p == y)).sum()),
                changed=int((~en & (p != ref)).sum()),
                versus_teacher=int((~en & (p != pilot["spanish"])).sum()),
            )
            layer.weight.copy_(torch.tensor((baseline + w.astype("f")).T))
            probe = list(range(0, len(rows), 24))
            batch = capture.tokenizer(
                [prompt(rows[i]) for i in probe],
                padding=True,
                return_tensors="pt",
                add_special_tokens=False,
            )
            native = capture.model.model(**batch, use_cache=False).last_hidden_state
            native = native[torch.arange(len(probe)), batch.attention_mask.sum(1) - 1]
            probe_scores = native @ capture.model.lm_head.weight[capture.tokens].T
            np.testing.assert_array_equal(probe_scores.argmax(1).numpy(), p[probe])
        summary[name] = dict(outcomes=outcomes, predictions=predictions)
        print(name, outcomes, flush=True)
    write(OUT / "results.json", dict(choices=digest(OUT / "freeze.json"), placements=summary))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("fit", "score"))
    with threadpool_limits(limits=3):
        (fit if parser.parse_args().stage == "fit" else score)()
