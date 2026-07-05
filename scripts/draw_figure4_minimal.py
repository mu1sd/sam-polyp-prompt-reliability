from __future__ import annotations

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "figures"
SOURCE_DATA = ROOT / "results" / "source_data"


DATA = [
    {
        "panel": "A",
        "title": "Retained Dice improvement",
        "mean": 0.0861,
        "low": 0.0614,
        "high": 0.1075,
        "xlabel": r"$\Delta$ retained Dice",
        "color": "#2A7F7F",
        "xlim": (0.04, 0.12),
        "xticks": [0.04, 0.06, 0.08, 0.10, 0.12],
    },
    {
        "panel": "B",
        "title": "Failure-rate reduction",
        "mean": 0.1843,
        "low": 0.0870,
        "high": 0.2686,
        "xlabel": "Failure-rate reduction",
        "color": "#B45A45",
        "xlim": (0.05, 0.30),
        "xticks": [0.05, 0.10, 0.15, 0.20, 0.25, 0.30],
    },
]


def set_style() -> None:
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
            "font.size": 9.2,
            "axes.linewidth": 1.15,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.spines.left": False,
            "xtick.major.width": 1.05,
            "ytick.major.width": 1.05,
            "xtick.major.size": 4.0,
            "ytick.major.size": 4.0,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
        }
    )


def draw_panel(ax: plt.Axes, item: dict) -> None:
    y = 0.0
    mean = item["mean"]
    low = item["low"]
    high = item["high"]
    color = item["color"]

    ax.hlines(y, low, high, color=color, lw=3.0, zorder=3)
    ax.vlines([low, high], y - 0.07, y + 0.07, color=color, lw=2.1, zorder=3)
    ax.plot(mean, y, "o", ms=7.4, color=color, mec="white", mew=1.0, zorder=4)

    ax.text(mean, y + 0.155, f"mean {mean:.4f}", ha="center", va="bottom", fontsize=9.2, color="#222222")
    ax.text(
        (low + high) / 2,
        y - 0.155,
        f"range {low:.4f}-{high:.4f}",
        ha="center",
        va="top",
        fontsize=8.2,
        color="#666666",
    )

    ax.set_xlim(*item["xlim"])
    ax.set_xticks(item["xticks"])
    ax.set_ylim(-0.35, 0.35)
    ax.set_yticks([])
    ax.set_xlabel(item["xlabel"], fontsize=9.6, labelpad=5)
    ax.set_title(f"{item['panel']}  {item['title']}", loc="left", fontsize=10.0, fontweight="bold", pad=6)
    ax.grid(axis="x", color="#EAEAEA", lw=0.7)
    ax.tick_params(axis="x", labelsize=8.8, length=4)
    ax.spines["bottom"].set_color("#333333")
    ax.set_axisbelow(True)


def make_dataframe() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "outcome": "retained_dice_improvement",
                "mean": 0.0861,
                "range_low": 0.0614,
                "range_high": 0.1075,
                "coverage": 0.70,
                "n_comparisons": 12,
                "random_rejection_repeats": 500,
            },
            {
                "outcome": "failure_rate_reduction",
                "mean": 0.1843,
                "range_low": 0.0870,
                "range_high": 0.2686,
                "coverage": 0.70,
                "n_comparisons": 12,
                "random_rejection_repeats": 500,
            },
        ]
    )


def write_caption(path: Path) -> None:
    text = (
        "Figure 4. OIS-based selective rejection at 70% coverage. "
        "A, retained Dice improvement relative to random rejection. "
        "B, failure-rate reduction relative to random rejection. "
        "Points show the mean effect across 12 strata, and horizontal ranges show the observed stratum-level range. "
        "Random rejection was repeated 500 times. This analysis reflects retained-set risk triage, not mask correction.\n"
    )
    path.write_text(text, encoding="utf-8")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    SOURCE_DATA.mkdir(parents=True, exist_ok=True)
    set_style()

    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.6), dpi=600)
    for ax, item in zip(axes, DATA):
        draw_panel(ax, item)

    fig.text(
        0.5,
        0.055,
        "Coverage = 70%; n = 12 comparisons; random rejection repeated 500 times.",
        ha="center",
        va="bottom",
        fontsize=7.8,
        color="#555555",
    )
    fig.subplots_adjust(left=0.08, right=0.985, top=0.82, bottom=0.30, wspace=0.38)

    base = OUT / "fig4_selective_rejection"
    fig.savefig(base.with_suffix(".png"), dpi=600, bbox_inches="tight")
    fig.savefig(base.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(base.with_suffix(".svg"), bbox_inches="tight")
    plt.close(fig)

    make_dataframe().to_csv(SOURCE_DATA / "figure4_selective_rejection_data.csv", index=False)
    write_caption(OUT / "fig4_caption.md")
    print(OUT)


if __name__ == "__main__":
    main()
