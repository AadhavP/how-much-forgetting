"""Fetch pinned upstream files, or verify an existing local cache without network access."""

import argparse
from pathlib import Path

from io_utils import digest, read, write


def acquire(path, url, expected, offline):
    if path.exists():
        if digest(path) != expected:
            raise ValueError(f"Unexpected digest for {path}. Use a separate clean workspace.")
        return
    if offline:
        raise FileNotFoundError(f"Missing offline input {path}")
    import requests

    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".partial")
    print("Fetching", path, flush=True)
    with requests.get(url, stream=True, timeout=(30, 180)) as response:
        response.raise_for_status()
        with temp.open("wb") as stream:
            for block in response.iter_content(1024 * 1024):
                stream.write(block)
    if digest(temp) != expected:
        raise ValueError(f"Input digest mismatch for {path}. Download left at {temp}")
    temp.replace(path)


def prepare(name, offline=False):
    info = read(Path("inputs") / f"{name}.json")
    if name in ("smol", "qwen"):
        root = Path("cache") / name
        folder = root / "model" if name == "smol" else root
        repo = info["model" if name == "smol" else "repo"]
        for filename, expected in info["files_sha256" if name == "smol" else "files"].items():
            url = f"https://huggingface.co/{repo}/resolve/{info['revision']}/{filename}"
            acquire(folder / filename, url, expected, offline)
        write(root / ("model_info.json" if name == "smol" else "receipt.json"), info)
    else:
        folder = Path("runs/repair_benchmark/source" if name == "clinc" else "runs/massive/data")
        for filename, record in (info if name == "clinc" else info["files"]).items():
            acquire(folder / filename, record["url"], record["sha256"], offline)
        write(folder / "sources.json", info)
        if name == "massive":
            prepare_pairs(folder.parent)
    print("Verified", name, flush=True)


def prepare_pairs(root):
    """Deduplicate parallel utterances in train, validation, test order."""
    import json

    import pyarrow.parquet as pq

    expected = read(Path("inputs/pairs.json"))
    seen = {key: set() for key in ("en", "es")}
    source_ids = set()
    splits = {}
    names = None
    for split in ("train", "validation", "test"):
        locales = []
        for locale in ("en-US", "es-ES"):
            table = pq.read_table(
                root / "data" / f"{locale}_{split}.parquet", columns=["id", "intent", "utt"]
            )
            labels = json.loads(table.schema.metadata[b"huggingface"])["info"]["features"][
                "intent"
            ]["names"]
            if names is None:
                names = labels
            assert names == labels
            rows = {int(r["id"]): r for r in table.to_pylist()}
            assert len(rows) == table.num_rows
            locales.append(rows)
        en, es = locales
        assert set(en) == set(es) and not source_ids.intersection(en)
        source_ids.update(en)
        pairs = []
        for idx in sorted(en):
            assert en[idx]["intent"] == es[idx]["intent"]
            pair = dict(id=idx, y=en[idx]["intent"], en=en[idx]["utt"], es=es[idx]["utt"])
            norm = {lang: " ".join(pair[lang].casefold().split()) for lang in seen}
            if any(norm[lang] in seen[lang] for lang in seen):
                continue
            for lang in seen:
                seen[lang].add(norm[lang])
            pairs.append(pair)
        output = root / f"{split}_pairs.json"
        write(output, pairs)
        if digest(output) != expected[split]:
            raise ValueError(f"Changed deduplication output for {split}")
        splits[split] = dict(pairs_hash=expected[split], unique_pairs=len(pairs))
    write(root / "features.json", dict(labels=names, splits=splits))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", choices=["clinc", "massive", "smol", "qwen"])
    parser.add_argument("--offline", action="store_true")
    options = parser.parse_args()
    prepare(options.source, options.offline)
