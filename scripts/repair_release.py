"""Check local benchmark inputs or export one fitted down projection in safetensors format."""

import argparse
import json
from pathlib import Path

import numpy as np
from io_utils import digest, read
from repair_benchmark import ARMS, ROOT
from safetensors.numpy import load_file, save_file

EXTRA = {
    "generated": ("generated", "generated"),
    "reference_prefix": ("prefix", "full"),
    "generated_unrestricted": ("generated", "unrestricted"),
}


def verify(name):
    directory = ROOT / name
    frozen = read(directory / "frozen.json")
    complete = read(directory / "complete.json")
    panels = read(ROOT / "panels.json")
    ids = {row["id"]: row for row in panels["rows"]}
    assert len(ids) == len(panels["rows"])
    partitions = {}
    for split in ("train", "test"):
        data = read(directory / f"{split}.json")
        assert digest(directory / f"{split}.npz") == data["features"]
        assert digest(ROOT / "panels.json") == data["panels"]
        partitions[split] = {" ".join(ids[i]["text"].casefold().split()) for i in data["ids"]}
        assert len(partitions[split]) == len(data["ids"])
    assert not partitions["train"].intersection(partitions["test"])
    assert len(frozen["releases"]) == len(complete["records"]) == 20
    for i, pair in enumerate(frozen["releases"]):
        assert digest(directory / f"pair_{i:02}.npz") == pair["weights"]
        held = directory / f"held_{i:02}.json"
        assert digest(held) == complete["records"][i]
        assert read(held)["lock"] == digest(directory / "frozen.json")
        assert read(held)["test"] == digest(directory / "test.json")
    for filename in ("original.npy", "norm.npy", "readout.npy", "train.json", "panels.json"):
        path = ROOT / filename if filename == "panels.json" else directory / filename
        assert digest(path) == frozen["inputs"][filename]
    for sub in ("generated", "prefix"):
        path = directory / sub / "frozen.json"
        if path.exists():
            lock = read(path)
            assert (
                lock["primary"] == digest(directory / "frozen.json") and len(lock["releases"]) == 20
            )
            for i, item in enumerate(lock["releases"]):
                assert item["weights"] == digest(directory / sub / f"pair_{i:02}.npz")
            print(name, sub, "verified", len(lock["releases"]), "additional fits")
    print(
        name,
        len(frozen["releases"]),
        "verified pairs",
        len(partitions["test"]),
        "unique held request texts",
    )


def export(name, index, arm, path):
    directory = ROOT / name
    lock = read(directory / "frozen.json")
    record = lock["releases"][index]
    archive = directory / f"pair_{index:02}.npz"
    if (
        digest(archive) != record["weights"]
        or digest(directory / "original.npy") != lock["inputs"]["original.npy"]
    ):
        raise ValueError("Checkpoint digest mismatch")
    if path.exists():
        raise FileExistsError("Choose a new output path")
    if path.suffix != ".safetensors":
        raise ValueError("Destination should end in .safetensors")
    original = np.load(directory / "original.npy")
    factors, key = archive, arm
    if arm in EXTRA:
        folder, key = EXTRA[arm]
        additional = read(directory / folder / "frozen.json")
        factors = directory / folder / archive.name
        assert additional["primary"] == digest(directory / "frozen.json")
        assert additional["releases"][index]["weights"] == digest(factors)
    with np.load(archive) as pair, np.load(factors) as extra:
        w = original + (extra[key] @ pair["basis"]).astype("f")
    layer = 29 if name == "smol" else 23
    key = f"model.layers.{layer}.mlp.down_proj.weight"
    metadata = dict(
        revision=read(directory / "train.json")["revision"],
        arm=arm,
        pair=str(index),
        archive_sha256=record["weights"],
        factors_sha256=digest(factors),
    )
    save_file({key: np.ascontiguousarray(w.T)}, str(path), metadata=metadata)
    np.testing.assert_array_equal(load_file(str(path))[key], w.T)
    print(json.dumps(dict(parameter=key, shape=w.T.shape, **metadata)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=("smol", "qwen"))
    parser.add_argument("--export", type=Path)
    parser.add_argument("--pair", type=int, choices=range(20), default=0)
    parser.add_argument("--arm", choices=(*ARMS, *EXTRA), default="repair")
    args = parser.parse_args()
    if args.export:
        export(args.model, args.pair, args.arm, args.export)
    else:
        verify(args.model)
