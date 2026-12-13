"""Freeze transfer forecasts on untouched services. Score only after all fits."""

import argparse
from pathlib import Path

import numpy as np
import torch
from io_utils import digest, read, write
from repair_benchmark import matches, remove_span, ridge, row_basis
from repair_benchmark_report import rank_corr
from repair_profile_data import OUT, PLAN, Engine
from threadpoolctl import threadpool_limits

PLACES = ("last", "two")


def hidden(e, features, w):
    return features["h"] + features["x"] @ ((e.original + w.astype("f")) - e.original)


def predict(e, features, w):
    h = hidden(e, features, w) * e.norm
    return np.concatenate([(h[i : i + 96] @ e.readout.T).argmax(1) for i in range(0, len(h), 96)])


def joint(new, old, target, prior):
    both = np.vstack([new, old])
    weights = (
        len(both) * np.r_[np.full(len(new), 0.5 / len(new)), np.full(len(old), 0.5 / len(old))]
    )
    return ridge(both, np.vstack([target, prior]), 0.001, weights)


def fit(e, rows, d, inc):
    generated = {r["id"]: r["generated"] for r in read(OUT / f"inc_{d}.json")["generated"]}
    selected = [
        r for r in rows if r["role"] != "test" and (r["side"] == "new" or r["role"] != "fit")
    ]
    assert len(generated) == 48
    selected += [
        dict(r, generated=generated[r["id"]], role="g" + r["role"])
        for r in selected
        if r["id"] in generated
    ]
    raw, store = e.trace(selected)
    sections = {}
    for role in ("fit", "buffer", "val", "gbuffer", "gval"):
        mask = np.array([r["role"] == role for r in selected])
        sections[role] = np.flatnonzero(np.repeat(mask, raw["lengths"])), raw["lengths"][mask]
    new = sections["fit"][0]
    old = sections["gbuffer"][0]
    labeled = sections["buffer"][0]
    lengths = sections["gbuffer"][1]
    assert len(lengths) == 24
    starts = np.r_[0, lengths.cumsum()[:-1]]
    sample = starts + np.random.default_rng(120011 + d).integers(lengths)
    base = hidden(e, raw, inc).astype(float)
    want = raw["h"] + e.wanted(raw)
    up = 0.5 * ridge(raw["early"][new].astype(float), (want - base)[new], 0.001)
    if d == 0:
        check = e.downstream(store, raw, up * 0)
        for k in check:
            np.testing.assert_allclose(check[k], raw[k], atol=1e-5, rtol=1e-5)
    records = {}
    for place in PLACES:
        last = raw if place == "last" else e.downstream(store, raw, up)
        x = last["x"].astype(float)
        origin = hidden(e, last, inc).astype(float)
        target = (want - origin)[new]
        specialist = inc + ridge(x[new], target, 0.001)
        drift = base - hidden(e, last, specialist)
        span = row_basis(x[new])

        def project(idx):
            c = ridge(remove_span(x[idx], span), drift[idx], 0.01)
            return remove_span(c.T, span).T

        repair = project(old)
        leak = float(abs(x[new] @ repair).max())
        assert leak < 1e-6
        arms = dict(
            specialist=specialist,
            generated=specialist + repair,
            prompt=specialist + project(old[starts]),
            sample=specialist + project(old[sample]),
            unrestricted=specialist + ridge(x[old], drift[old], 0.01),
            soft=inc + joint(x[new], x[old], target, (base - origin)[old]),
            replay=inc + joint(x[new], x[labeled], target, (want - origin)[labeled]),
        )
        forecasts = dict(free_fraction=1 - len(span) / x.shape[1])
        validation = {}
        for role in ("gval", "val"):
            idx, lens = sections[role]
            first = np.r_[0, lens.cumsum()[:-1]]
            y = raw["y"][idx]
            small = lambda data: {k: data[k][idx] for k in ("x", "h")}
            pred = {"incumbent": predict(e, small(raw), inc)}
            pred.update({k: predict(e, small(last), arms[k]) for k in ("specialist", "generated")})
            validation[role] = dict(
                truth=y.tolist(),
                lengths=lens.tolist(),
                pred={k: v.tolist() for k, v in pred.items()},
            )
            hits = {k: matches(p, y, lens) for k, p in pred.items()}
            if role == "gval":
                assert hits["incumbent"].all()
                forecasts["full"] = float(hits["generated"].mean() - hits["specialist"].mean())
                forecasts["first"] = float(
                    np.mean(pred["generated"][first] == y[first])
                    - np.mean(pred["specialist"][first] == y[first])
                )
            else:
                good = hits["incumbent"]
                forecasts["labeled"] = (
                    float(hits["generated"][good].mean() - hits["specialist"][good].mean())
                    if good.any()
                    else None
                )
        file = OUT / f"{place}_{d}.npz"
        np.savez_compressed(file, up=up if place == "two" else up * 0, **arms)
        records[place] = dict(
            weights=digest(file),
            forecasts=forecasts,
            validation=validation,
            prefix_count=len(old),
            leak=leak,
            rank=len(span),
        )
        print(d, place, "locked", forecasts, flush=True)
    return records


def score(e, rows, d, inc, records):
    selected = [r for r in rows if r["role"] == "test"]
    raw, store = e.trace(selected)
    old = np.array([r["side"] == "old" for r in selected])
    assert old.sum() == 48 and (~old).sum() == 48
    incp = predict(e, raw, inc)
    y, lens = raw["y"], raw["lengths"]
    prefix = []
    for r in selected:
        tool = e.tok.encode(" " + r["label"] + "(", add_special_tokens=False)
        j = len(prefix)
        start = raw["starts"][j]
        assert y[start : start + len(tool)].tolist() == tool
        prefix.append(len(tool))
    results = {}
    for place in PLACES:
        path = OUT / f"{place}_{d}.npz"
        assert digest(path) == records[place]["weights"]
        with np.load(path) as archive:
            last = raw if place == "last" else e.downstream(store, raw, archive["up"])
            preds = {k: predict(e, last, archive[k]) for k in archive if k != "up"}
        preds["incumbent"] = incp
        hits = {k: matches(p, y, lens) for k, p in preds.items()}
        good = hits["incumbent"] & old
        counts = {}
        for k, p in preds.items():
            correct = hits[k]
            tools = np.array(
                [np.array_equal(p[i : i + n], y[i : i + n]) for i, n in zip(raw["starts"], prefix)]
            )
            counts[k] = dict(
                retained=int((correct & good).sum()),
                old=int((correct & old).sum()),
                new=int((correct & ~old).sum()),
                old_service=int((tools & old).sum()),
                new_service=int((tools & ~old).sum()),
                new_lost=int((~old & hits["specialist"] & ~correct).sum()),
                new_gained=int((~old & ~hits["specialist"] & correct).sum()),
            )
        gain = counts["generated"]["retained"] - counts["specialist"]["retained"]
        results[place] = dict(
            counts=counts,
            rate=float(gain / good.sum()) if good.any() else None,
            forecasts=records[place]["forecasts"],
        )
        write(
            OUT / f"test_{place}_{d}.json",
            dict(
                lock=digest(OUT / "frozen.json"),
                ids=[r["id"] for r in selected],
                lengths=lens.tolist(),
                targets=y.tolist(),
                predictions={k: p.tolist() for k, p in preds.items()},
            ),
        )
        print(
            d, place, "retained", counts["generated"]["retained"], "of", int(good.sum()), flush=True
        )
    return results


def summarize(records):
    summary = {}
    for place in PLACES:
        rows = [r[place] for r in records]
        total = {
            k: {j: sum(r["counts"][k][j] for r in rows) for j in v}
            for k, v in rows[0]["counts"].items()
        }
        estimates = {}
        for k in rows[0]["forecasts"]:
            pairs = [(r["forecasts"][k], r["rate"]) for r in rows]
            estimates[k] = dict(
                spearman=rank_corr(pairs),
                n=sum(None not in p for p in pairs),
                leave_one_out=[rank_corr(pairs[:i] + pairs[i + 1 :]) for i in range(10)],
            )
        improve = {
            k: sum(r["counts"][k]["retained"] > r["counts"]["prompt"]["retained"] for r in rows)
            for k in total
        }
        acquired = sum(
            r["counts"]["specialist"]["new"] > r["counts"]["incumbent"]["new"] for r in rows
        )
        summary[place] = dict(
            total=total, estimates=estimates, improved_vs_prompt=improve, acquired=acquired
        )
        print(place, total, {k: v["spearman"] for k, v in estimates.items()}, flush=True)
    write(
        OUT / "report.json",
        dict(lock=digest(OUT / "frozen.json"), summary=summary, records=records),
    )


@torch.inference_mode()
def main(stage):
    panel = read(OUT / "panel.json")
    assert panel["inputs"]["code"] == digest(Path(__file__).with_name("repair_profile_data.py"))
    assert panel["inputs"]["plan"] == digest(PLAN)
    inputs = dict(
        panel=digest(OUT / "panel.json"),
        code=digest(Path(__file__)),
        shared=digest(Path(__file__).with_name("repair_benchmark.py")),
        incumbents=[digest(OUT / f"inc_{d}.json") for d in range(10)],
    )
    lock = OUT / "frozen.json"
    if stage == "fit":
        assert not lock.exists()
    else:
        frozen = read(lock)
        assert frozen["inputs"] == inputs and len(frozen["records"]) == 10
    e = Engine()
    assert e.rev == panel["inputs"]["revision"]
    results = []
    for d in range(10):
        info = read(OUT / f"inc_{d}.json")
        path = OUT / f"inc_{d}.npy"
        assert info["panel"] == inputs["panel"] and info["weights"] == digest(path)
        rows = [r for r in panel["rows"] if r["domain"] == d]
        inc = np.load(path)
        if stage == "fit":
            results.append(fit(e, rows, d, inc))
        else:
            results.append(score(e, rows, d, inc, frozen["records"][d]))
    if stage == "fit":
        write(lock, dict(inputs=inputs, records=results))
    else:
        summarize(results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("fit", "score"))
    with threadpool_limits(limits=3):
        main(parser.parse_args().stage)
