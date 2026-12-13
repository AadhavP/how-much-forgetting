"""Plot verified upper bounds and show the scale change near the rank limit."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

ROOT = Path("runs/lm_update_pilot/capacity")


def main():
    hard = json.loads((ROOT / "verification.json").read_text())["results"]
    soft = json.loads((ROOT / "action_bounds.json").read_text())["bounds"]
    check = json.loads((ROOT / "action_verification.json").read_text())["records"]
    assert all(r["changed"] == 0 and r["retained"] == 165 for r in check.values())
    fig, ax = plt.subplots(figsize=(9.4, 5.2))
    fig.subplots_adjust(left=0.105, right=0.95, top=0.76, bottom=0.20)
    fig.text(
        0.105, 0.905, "What must the repair preserve?", fontsize=20, weight="bold", color="#192F43"
    )
    fig.text(
        0.105,
        0.837,
        "Cost to restore all 25 lost English decisions, as a percentage of the Spanish update norm",
        fontsize=11,
        color="#42566A",
    )
    for values, metric, color, title in [
        (hard, "relative_cost", "#A3432C", "Final MLP outputs"),
        (soft, "fraction", "#006C71", "Winning tool tokens"),
    ]:
        points = [(int(n), 100 * r[metric]) for n, r in values.items() if metric in r]
        ax.plot(*zip(*points), color=color, label=title, lw=2.3, marker="o", ms=4.2, zorder=4)
    ax.set_yscale("log")
    ax.set_yticks([2, 5, 10, 25, 50, 100, 250, 500, 1000])
    ax.set_ylim(1.4, 1680)
    ax.yaxis.set_major_formatter(FuncFormatter(lambda value, pos: f"{value:g}%"))
    ax.set_xlim(-15, 1630)
    ax.set_xticks([0, 384, 576, 768, 1024, 1280, 1600])
    ax.set_xlabel("Protected Spanish requests", labelpad=9)
    ax.axhline(100, color="#738495", ls="--", lw=1)
    ax.text(30, 112, "Same norm as the original update", fontsize=9, color="#53677B")
    ax.axvspan(1536, 1600, color="#F3E4DB", alpha=0.8)
    ax.annotate(
        "1,524 requests · 1,086%",
        xy=(1524, 1086),
        xytext=(980, 845),
        arrowprops={"arrowstyle": "-", "color": "#A3432C"},
        color="#A3432C",
        fontsize=10,
    )
    ax.annotate(
        "1,600 requests · 3.67%",
        xy=(1600, 3.67),
        xytext=(1030, 6.7),
        arrowprops={"arrowstyle": "-", "color": "#006C71"},
        color="#006C71",
        fontsize=10,
    )
    ax.spines[:].set_visible(False)
    ax.tick_params(which="both", length=0, labelsize=9, colors="#405464")
    ax.grid(axis="y", color="#E1E5EB", lw=0.7)
    ax.legend(loc="upper left", frameon=False, fontsize=10)
    fig.text(
        0.105,
        0.033,
        "Known-panel calculation · SmolLM2-135M · logarithmic y-axis · shaded region has full measured rank",
        fontsize=9,
        color="#53677B",
    )
    fig.savefig(ROOT / "cost_curve.png", dpi=180)


if __name__ == "__main__":
    main()
