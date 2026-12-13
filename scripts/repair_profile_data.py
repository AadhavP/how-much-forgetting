"""Unused CLINC services, with a required synthetic profile argument."""

from pathlib import Path

import numpy as np
import torch
from io_utils import digest, read, write
from repair_benchmark import ridge
from repair_benchmark_data import ROOT, get_model, hash_key, normalized
from threadpoolctl import threadpool_limits

OUT = ROOT / "profile"
PLAN = Path("protocols/repair_profile_protocol.md")


def panel():
    data = read(ROOT / "source/data_full.json")
    groups = list(read(ROOT / "source/domains.json").values())
    seen = {normalized(r["text"]) for r in read(ROOT / "panels.json")["rows"]}
    records = []
    for split in ("train", "val", "test"):
        by_label = {}
        for j, (text, label) in enumerate(data[split]):
            if normalized(text) in seen:
                continue
            seen.add(normalized(text))
            by_label.setdefault(label, []).append(dict(id=f"{split}/{j}", text=text, label=label))
        roles = {
            "train": [("fit", 0, 40), ("buffer", 40, 8)],
            "val": [("val", 0, 8)],
            "test": [("test", 0, 16)],
        }
        for d, labels in enumerate(groups):
            for i, label in enumerate(labels[8:14]):
                for role, start, n in roles[split]:
                    if i >= 3 and role in ("buffer", "val"):
                        continue
                    subset = sorted(by_label[label], key=hash_key)[start : start + n]
                    assert len(subset) == n
                    for k, r in enumerate(subset):
                        records.append(
                            dict(
                                **r,
                                domain=d,
                                side="old" if i < 3 else "new",
                                role=role,
                                profile=1 + k % 2,
                            )
                        )
    assert len({normalized(r["text"]) for r in records}) == len(records)
    return records


def prompt(r):
    return f"Request: {r['text']}\nProfile: {r['profile']}\nCall:"


class Engine:
    def __init__(self):
        self.model, self.tok, self.rev = get_model("smol")
        self.tok.padding_side = "left"
        self.layers = self.model.model.layers
        self.down = self.layers[-1].mlp.down_proj
        self.base = self.down.weight.detach().clone()
        self.original = self.base.numpy().T
        self.readout = self.model.lm_head.weight.numpy()
        self.norm = self.model.model.norm.weight.numpy()
        self.eps = self.model.model.norm.variance_epsilon
        self.cache = {}
        for module, key in [
            (self.layers[-2].mlp.down_proj, "early"),
            (self.layers[-1], "stream"),
            (self.down, "x"),
            (self.model.model.norm, "h"),
        ]:

            def before(module, args, key=key):
                self.cache[key] = args[0]

            module.register_forward_pre_hook(before)

    def wanted(self, data):
        vec = self.readout[data["y"]].astype(float) * self.norm
        scale = 32 * np.sqrt(np.mean(data["h"].astype(float) ** 2, axis=1) + self.eps)
        return vec * (scale / np.sum(vec**2, axis=1))[:, None]

    def trace(self, rows):
        encode = lambda s: self.tok.encode(s, add_special_tokens=False)
        prompts = [encode(prompt(r)) for r in rows]
        answers = [
            r["generated"] if "generated" in r else encode(f" {r['label']}({r['profile']})")
            for r in rows
        ]
        texts = [p + t[:-1] for p, t in zip(prompts, answers)]
        lens = np.array(list(map(len, answers)))
        starts = lens.cumsum() - lens
        stored = []
        data = dict(y=np.concatenate(answers), starts=starts, lengths=lens)
        order = np.argsort(list(map(len, texts)))
        for i in range(0, len(rows), 24):
            group = order[i : i + 24]
            ids = torch.full(
                (len(group), max(len(texts[k]) for k in group)),
                self.tok.eos_token_id,
                dtype=torch.long,
            )
            mask = torch.zeros_like(ids)
            index, out = [], []
            for j, k in enumerate(group):
                ids[j, : len(texts[k])] = torch.tensor(texts[k])
                mask[j, : len(texts[k])] = 1
                index.extend((j, len(prompts[k]) - 1 + t) for t in range(lens[k]))
                out.extend(range(starts[k], starts[k] + lens[k]))
            idx = tuple(torch.tensor(v) for v in zip(*index))
            self.model.model(input_ids=ids, attention_mask=mask, use_cache=False)
            for key in ("x", "h", "early"):
                value = self.cache[key][idx].numpy()
                if key not in data:
                    data[key] = np.empty((len(data["y"]), value.shape[1]), dtype="f")
                data[key][out] = value
            stored.append((out, idx, mask, self.cache["stream"], self.cache["early"]))
        return data, stored

    def downstream(self, stored, data, up):
        base = self.layers[-2].mlp.down_proj.weight
        delta = (base + torch.tensor(up.T, dtype=base.dtype)) - base
        result = {key: np.empty_like(data[key]) for key in ("h", "x")}
        self.model.model.layers = torch.nn.ModuleList([self.layers[-1]])
        try:
            for out, index, mask, stream, early in stored:
                self.model.model(
                    inputs_embeds=stream + early @ delta.T, attention_mask=mask, use_cache=False
                )
                for key in result:
                    result[key][out] = self.cache[key][index].numpy()
        finally:
            self.model.model.layers = self.layers
        return result

    def generate(self, rows, inc):
        self.down.weight.copy_(self.base + torch.tensor(inc.T, dtype=self.base.dtype))
        try:
            batch = self.tok(
                [prompt(r) for r in rows],
                padding=True,
                return_tensors="pt",
                add_special_tokens=False,
            )
            seq = self.model.generate(
                **batch,
                do_sample=False,
                num_beams=1,
                max_new_tokens=10,
                pad_token_id=self.tok.eos_token_id,
                temperature=1.0,
                top_p=1.0,
                top_k=50,
                repetition_penalty=1.0,
                use_cache=True,
            )[:, batch.input_ids.shape[1] :]
        finally:
            self.down.weight.copy_(self.base)
        result = []
        for r, tokens in zip(rows, seq.tolist()):
            for j, t in enumerate(tokens):
                if t == self.tok.eos_token_id or ")" in self.tok.decode([t]):
                    tokens = tokens[: j + 1]
                    break
            result.append(dict(id=r["id"], generated=tokens, completion=self.tok.decode(tokens)))
        return result


@torch.inference_mode()
def prepare():
    OUT.mkdir(exist_ok=True)
    rows = panel()
    e = Engine()
    inputs = dict(
        plan=digest(PLAN),
        code=digest(Path(__file__)),
        revision=e.rev,
        source=digest(ROOT / "source/data_full.json"),
        domains=digest(ROOT / "source/domains.json"),
        initial=digest(ROOT / "panels.json"),
    )
    info = dict(rows=rows, inputs=inputs)
    path = OUT / "panel.json"
    if path.exists():
        assert read(path) == info
    else:
        write(path, info)
    for d in range(10):
        archive = OUT / f"inc_{d}.npy"
        output = OUT / f"inc_{d}.json"
        if output.exists():
            assert read(output)["weights"] == digest(archive) and read(output)["panel"] == digest(
                path
            )
            continue
        old = [r for r in rows if r["domain"] == d and r["side"] == "old"]
        raw, _ = e.trace([r for r in old if r["role"] == "fit"])
        inc = ridge(raw["x"].astype(float), e.wanted(raw), 0.001)
        generated = e.generate([r for r in old if r["role"] in ("buffer", "val")], inc)
        np.save(archive, inc)
        write(output, dict(panel=digest(path), weights=digest(archive), generated=generated))
        print("profile incumbent", d, len(generated), flush=True)


if __name__ == "__main__":
    with threadpool_limits(limits=3):
        prepare()
