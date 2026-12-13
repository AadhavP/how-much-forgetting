"""Compare repairs trained on identical validation cases for each domain."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

root = Path("runs/repair_benchmark")
domains = [
    "Banking",
    "Credit cards",
    "Dining",
    "Home",
    "Auto & commute",
    "Travel",
    "Utility",
    "Work",
    "Small talk",
    "Meta",
]
fig, axes = plt.subplots(1, 4, figsize=(11, 6.7), sharey=True)
fig.subplots_adjust(left=0.16, right=0.965, top=0.725, bottom=0.205, wspace=0.19)
ink, muted, positive, negative = "#192F43", "#405464", "#006C71", "#B0543C"
fig.text(
    0.043,
    0.92,
    "What changes when we protect choices instead of internal outputs?",
    size=16.4,
    weight="bold",
    color=ink,
)
fig.text(
    0.043,
    0.862,
    "Difference in correct test calls per update, using the same validation examples for both repairs",
    size=11,
    color=muted,
)
for i, (name, title) in enumerate([("smol", "SmolLM2 135M"), ("qwen", "Qwen2.5 0.5B")]):
    data = json.loads((root / name / "transfer_cost/checks.json").read_text())["records"]
    for k in range(2):
        ax = axes[2 * i + k]
        values = [r["choices"][k] - r["states"][k] for r in data]
        if k == 0:
            ax.text(0, 1.136, title, transform=ax.transAxes, size=12.5, weight="bold", color=ink)
        ax.set_title(
            ["Old successes kept", "New calls correct"][k],
            fontsize=10,
            loc="left",
            color=muted,
            pad=8,
        )
        ax.axvline(0, color="#94A3B1", lw=1)
        ax.set_xlim(-16, 41)
        ax.set_ylim(9.55, -0.55)
        ax.set_yticks(range(10), domains)
        ax.set_xticks([])
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=8, labelsize=10, colors=muted)
        for j, v in enumerate(values):
            c = positive if v > 0 else negative if v < 0 else muted
            ax.barh(j, v, color=c, height=0.50)
            label = f"{v:+}" if v else "0" if k or data[j]["old_n"] else "n/a"
            ax.text(
                v + (1 if v >= 0 else -1),
                j,
                label,
                ha="left" if v >= 0 else "right",
                va="center",
                color=c,
                fontsize=9.4,
            )
        net = sum(values)
        ax.text(
            0,
            -0.085,
            f"Total   {net:+}",
            size=10.5,
            transform=ax.transAxes,
            weight="bold",
            color=positive if net > 0 else negative,
        )
fig.text(
    0.043,
    0.051,
    "64 old and 64 new requests per domain. Old retention counts only previously correct calls. SmolLM had none for credit cards.",
    color=muted,
    size=9.2,
)
fig.savefig(root / "transfer.png", dpi=140)
