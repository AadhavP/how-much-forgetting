"""Verify model placement, frozen validation receipts and profile test comparisons."""

from pathlib import Path

import numpy as np
import torch
from io_utils import digest, read, write
from repair_profile_data import OUT, ROOT, get_model, normalized, prompt


@torch.inference_mode()
def verify():
    result = read(OUT / "report.json")
    frozen = read(OUT / "frozen.json")
    assert result["lock"] == digest(OUT / "frozen.json")
    assert frozen["inputs"]["panel"] == digest(OUT / "panel.json")
    assert frozen["inputs"]["code"] == digest(Path(__file__).with_name("repair_profile.py"))
    panel = read(OUT / "panel.json")
    old = read(ROOT / "panels.json")
    assert not {normalized(r["text"]) for r in old["rows"]} & {
        normalized(r["text"]) for r in panel["rows"]
    }
    assert not {r["label"] for r in old["rows"]} & {r["label"] for r in panel["rows"]}
    model, tok, rev = get_model("smol")
    assert rev == panel["inputs"]["revision"]
    layers = [m.mlp.down_proj for m in model.model.layers[-2:]]
    bases = [m.weight.detach().clone() for m in layers]
    encode = lambda s: tok.encode(s, add_special_tokens=False)
    checked = []
    files = {}
    for domain, item in enumerate(frozen["records"]):
        rows = [r for r in panel["rows"] if r["domain"] == domain and r["role"] == "test"]
        for place in ("last", "two"):
            file = OUT / f"test_{place}_{domain}.json"
            files[file.name] = digest(file)
            data = read(file)
            assert data["lock"] == result["lock"] and data["ids"] == [r["id"] for r in rows]
            assert item[place]["forecasts"] == result["records"][domain][place]["forecasts"]
            old_side = np.array([r["side"] == "old" for r in rows])
            y = np.array(data["targets"])
            starts = np.r_[0, np.cumsum(data["lengths"])[:-1]]
            hits = {
                k: np.logical_and.reduceat(y == p, starts) for k, p in data["predictions"].items()
            }
            for k, mask in hits.items():
                values = result["records"][domain][place]["counts"][k]
                assert values["old"] == sum(mask & old_side)
                assert values["new"] == sum(mask & ~old_side)
                assert values["retained"] == sum(mask & old_side & hits["incumbent"])
            path = OUT / f"{place}_{domain}.npz"
            assert digest(path) == item[place]["weights"]
            if domain not in (0, 9):
                continue
            which = range(0, 96, 16)
            ids, positions = [], []
            for i in which:
                r = rows[i]
                src = encode(prompt(r))
                tgt = encode(f" {r['label']}({r['profile']})")
                assert tgt == y[starts[i] : starts[i] + len(tgt)].tolist()
                ids.append(src + tgt[:-1])
                positions.append((len(src) - 1, len(tgt)))
            batch = torch.full((len(ids), max(map(len, ids))), tok.eos_token_id, dtype=torch.long)
            mask = torch.zeros_like(batch)
            for i, seq in enumerate(ids):
                batch[i, : len(seq)] = torch.tensor(seq)
                mask[i, : len(seq)] = 1
            with np.load(path) as a:
                layers[0].weight.copy_(bases[0] + torch.tensor(a["up"].T, dtype=torch.float32))
                for k in ("specialist", "generated", "replay"):
                    layers[1].weight.copy_(bases[1] + torch.tensor(a[k].T, dtype=torch.float32))
                    states = model.model(
                        input_ids=batch, attention_mask=mask, use_cache=False
                    ).last_hidden_state
                    for j, i in enumerate(which):
                        pos, n = positions[j]
                        pred = model.lm_head(states[j, pos : pos + n]).argmax(-1).tolist()
                        cached = data["predictions"][k][starts[i] : starts[i] + n]
                        checked.append(
                            dict(
                                id=rows[i]["id"],
                                place=place,
                                arm=k,
                                positions=n,
                                discrepancies=sum(a != b for a, b in zip(pred, cached)),
                            )
                        )
        print("checked domain", domain, flush=True)
    report = dict(
        request_checks=len(checked),
        positions=sum(r["positions"] for r in checked),
        discrepancies=sum(r["discrepancies"] for r in checked),
        files=files,
        checks=checked,
        report=digest(OUT / "report.json"),
    )
    write(OUT / "verification.json", report)
    print("model checks", report["request_checks"], report["positions"], report["discrepancies"])
    assert report["discrepancies"] == 0


if __name__ == "__main__":
    verify()
