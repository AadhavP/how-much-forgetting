"""Fit a correction from a portable activation archive without model dependencies."""

import argparse
from pathlib import Path

import numpy as np

from forgetting import minimum_repair


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("panel", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--preserve", choices=["states", "choices"], default="choices")
    parser.add_argument("--margin", type=float, default=0.01)
    opts = parser.parse_args()
    with np.load(opts.panel, allow_pickle=False) as a:
        fit = minimum_repair(
            a["inputs"],
            a["states"],
            a["readout"],
            a["targets"],
            n_old=int(a["n_old"].item()),
            gain=a.get("gain"),
            rms_eps=float(a["eps"].item()) if "eps" in a else None,
            preserve=opts.preserve,
            margin=opts.margin,
        )
    with opts.output.open("xb") as stream:
        np.savez_compressed(stream, **vars(fit), preserve=opts.preserve)
    print(
        f"Norm interval [{fit.lower:.9g}, {fit.upper:.9g}], protected shift {fit.max_state_shift:.4g}"
    )


if __name__ == "__main__":
    main()
