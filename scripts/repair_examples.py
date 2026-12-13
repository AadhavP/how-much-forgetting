"""Decode paired wins and regressions from the comparison in the original model."""

import argparse

import numpy as np
import torch
from io_utils import digest, read, write
from repair_benchmark_data import ROOT, encode, get_model


@torch.inference_mode()
def run(name):
    d = ROOT / name
    m, tok, rev = get_model(name)
    layer = m.model.layers[-1].mlp.down_proj
    original = layer.weight.detach().clone()
    report = read(d / "comparison.json")
    assert report["primary"] == digest(d / "report.json")
    rows = []
    meta = read(d / "test.json")
    with np.load(d / "test.npz") as f:
        starts = f["starts"]
    for category, r in report["samples"].items():
        i = r["release"]
        prompts, target = encode(tok, r)
        result = dict(type=category, request=r, expected=tok.decode(target), responses={})
        key = f"pair_{i:02}.npz"
        held = read(d / f"held_{i:02}.json")
        position = held["tokens"].index(int(starts[meta["ids"].index(r["id"])]))
        saved = held["predictions"]
        saved.update(read(d / "generated" / f"held_{i:02}.json"))
        for path in (d, d / "generated"):
            assert digest(path / key) == read(path / "frozen.json")["releases"][i]["weights"]
        with np.load(d / key) as pair, np.load(d / "generated" / key) as extra:
            for k in ("incumbent", "specialist", "repair", "generated", "replay"):
                factors = extra[k] if k == "generated" else pair[k]
                layer.weight.copy_(
                    original + torch.tensor((factors @ pair["basis"]).T, dtype=original.dtype)
                )
                tokens = torch.tensor([prompts])
                seq = m.generate(
                    input_ids=tokens,
                    attention_mask=torch.ones_like(tokens),
                    do_sample=False,
                    max_new_tokens=10,
                    num_beams=1,
                    pad_token_id=tok.eos_token_id,
                    top_p=1.0,
                    temperature=1.0,
                    top_k=50,
                    repetition_penalty=1.0,
                    use_cache=True,
                )[0, len(prompts) :].tolist()
                for j, t in enumerate(seq):
                    if ")" in tok.decode([t]) or t == tok.eos_token_id:
                        seq = seq[: j + 1]
                        break
                cached = saved[k][position : position + len(target)]
                assert (seq == target) == (cached == target)
                for a, b, c in zip(seq, cached, target):
                    assert a == b
                    if a != c:
                        break
                result["responses"][k] = tok.decode(seq)
        print(name, category, ascii(result["responses"]), flush=True)
        rows.append(result)
    write(
        d / "examples.json",
        dict(revision=rev, examples=rows, comparison=digest(d / "comparison.json")),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=("smol", "qwen"))
    run(parser.parse_args().model)
