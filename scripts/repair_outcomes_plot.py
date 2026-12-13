"""First failure and complete retention among the incumbent's correct calls."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

root = Path("runs/repair_benchmark")
colors = ["#006C71", "#D7A44D", "#B0543C", "#E3E8EE"]
labels = ["Complete call", "Wrong first token", "Wrong inside name", "Wrong parentheses"]
methods = ["specialist", "repair", "generated", "soft_unlabeled", "replay"]
titles = [
    "New tasks only",
    "Repair at prompt",
    "Repair with generated answers",
    "Joint fit with generated answers",
    "Joint fit with labels",
]
fig, axes = plt.subplots(2, 1, figsize=(10.5, 7.1))
fig.subplots_adjust(left=0.293, right=0.823, top=0.754, bottom=0.123, hspace=0.52)
fig.text(
    0.04, 0.925, "Where did the old tool calls break?", color="#192F43", weight="bold", size=20
)
fig.text(
    0.04,
    0.876,
    "Each bar tracks the calls the incumbent got right. A failure is counted at the first wrong token.",
    color="#405464",
    size=11,
)
fig.legend(
    [Patch(color=c) for c in colors],
    labels,
    loc="center left",
    ncol=4,
    frameon=False,
    fontsize=10,
    bbox_to_anchor=(0.03, 0.825),
    columnspacing=1.5,
)
for ax, name, title in zip(axes, ["smol", "qwen"], ["SmolLM2 135M", "Qwen2.5 0.5B"]):
    data = json.loads((root / name / "location.json").read_text())["counts"]
    totals = json.loads((root / name / "comparison.json").read_text())["totals"]
    size = data["incumbent"][-1]
    ax.text(
        0,
        1.085,
        f"{title}   /   {size:,} old successes",
        weight="bold",
        color="#192F43",
        size=12,
        transform=ax.transAxes,
    )
    for x, label in [(1.066, "Old kept"), (1.207, "New correct")]:
        ax.text(x, 1.085, label, color="#405464", size=9, ha="center", transform=ax.transAxes)
    for j, key in enumerate(methods):
        assert sum(data[key]) == size
        start = 0
        for c, idx in zip(colors, [3, 0, 1, 2]):
            frac = data[key][idx] / size
            ax.barh(j, frac, left=start, height=0.72, color=c)
            start += frac
        for x, val in [(1.066, totals[key][0] / size), (1.207, totals[key][2] / 1280)]:
            ax.text(
                x,
                j,
                f"{val:.1%}",
                ha="center",
                va="center",
                fontsize=10,
                weight="bold" if key == "generated" else "normal",
                color="#192F43",
                clip_on=False,
            )
    ax.set_xlim(0, 1)
    ax.set_ylim(4.5, -0.5)
    ax.set_yticks(range(5), titles)
    ax.set_xticks([])
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, labelsize=10, colors="#233A50", pad=9)
    ax.get_yticklabels()[2].set_weight("bold")
fig.text(
    0.04,
    0.05,
    "20 updates per model  ·  1,280 new call evaluations  ·  640 unique requests per side, each evaluated twice",
    color="#405464",
    size=9,
)
fig.savefig(root / "call_outcomes.png", dpi=150)
