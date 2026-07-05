from __future__ import annotations

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "figures"
SOURCE_DATA = ROOT / "results" / "source_data"


DATA = [
    ("ClinicDB", "MobileSAM", "scale", 2.073, 1.930, 2.226, 4.284, "<0.001"),
    ("ClinicDB", "MobileSAM", "shift", 1.816, 1.646, 2.004, 3.715, "<0.001"),
    ("ClinicDB", "SAM-B", "scale", 2.788, 2.515, 3.091, 15.256, "<0.001"),
    ("ClinicDB", "SAM-B", "shift", 2.414, 2.103, 2.771, 9.273, "<0.001"),
    ("ColonDB", "MobileSAM", "scale", 2.320, 2.014, 2.673, 5.488, "<0.001"),
    ("ColonDB", "MobileSAM", "shift", 2.047, 1.790, 2.342, 4.866, "<0.001"),
    ("ColonDB", "SAM-B", "scale", 2.613, 2.289, 2.983, 10.497, "<0.001"),
    ("ColonDB", "SAM-B", "shift", 2.132, 1.797, 2.530, 6.643, "<0.001"),
    ("Kvasir", "MobileSAM", "scale", 2.565, 2.300, 2.860, 4.277, "<0.001"),
    ("Kvasir", "MobileSAM", "shift", 1.637, 1.530, 1.752, 2.853, "<0.001"),
    ("Kvasir", "SAM-B", "scale", 2.476, 2.280, 2.688, 11.233, "<0.001"),
    ("Kvasir", "SAM-B", "shift", 2.187, 1.961, 2.439, 5.855, "<0.001"),
]


def build_dataframe() -> pd.DataFrame:
    df = pd.DataFrame(
        DATA,
        columns=["dataset", "model", "prompt_family", "OR0.1", "CI_low", "CI_high", "OR1SD", "p"],
    )
    df["label"] = df["dataset"] + " | " + df["model"] + " | " + df["prompt_family"]
    df["annotation"] = df.apply(
        lambda r: f"{r['OR0.1']:.3f} [{r['CI_low']:.3f}, {r['CI_high']:.3f}]",
        axis=1,
    )
    return df


def set_style() -> None:
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
            "font.size": 12,
            "axes.spines.right": False,
            "axes.spines.top": False,
            "axes.linewidth": 1.2,
            "xtick.major.width": 1.1,
            "ytick.major.width": 1.1,
            "xtick.major.size": 4.5,
            "ytick.major.size": 4.5,
            "legend.frameon": False,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
        }
    )


def plot_forest(df: pd.DataFrame, out_base: Path) -> None:
    set_style()

    # Reverse y positions so the first stratum appears at the top.
    y_pos = list(range(len(df)))[::-1]
    colors = {"MobileSAM": "#4C78A8", "SAM-B": "#595959"}

    fig, ax = plt.subplots(figsize=(11.2, 8.0), dpi=600)

    for i, row in df.iterrows():
        y = y_pos[i]
        x = row["OR0.1"]
        xerr_low = x - row["CI_low"]
        xerr_high = row["CI_high"] - x
        ax.errorbar(
            x,
            y,
            xerr=[[xerr_low], [xerr_high]],
            fmt="o",
            markersize=7.0,
            markerfacecolor=colors[row["model"]],
            markeredgecolor="white",
            markeredgewidth=1.0,
            ecolor=colors[row["model"]],
            elinewidth=2.2,
            capsize=4.5,
            capthick=1.9,
            zorder=3,
        )
        ax.text(3.42, y, row["annotation"], va="center", ha="left", fontsize=11.0, color="#222222")

    # Dataset separators between ClinicDB / ColonDB / Kvasir.
    for sep in [7.5, 3.5]:
        ax.axhline(sep, color="#D9D9D9", lw=1.1, zorder=1)

    ax.axvline(1.0, color="#8C8C8C", linestyle=(0, (4, 3)), lw=1.4, zorder=2)
    ax.set_xlim(0.9, 3.9)
    ax.set_ylim(-0.8, len(df) - 0.2)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(df["label"], fontsize=12)
    ax.set_xlabel("Odds ratio per 0.1 increase in OIS", fontsize=13)
    ax.set_ylabel("Dataset | Model | Prompt family", fontsize=13)
    ax.set_title(
        "Cluster-robust association between OIS and Dice-defined failure",
        fontsize=14.2,
        pad=12,
        weight="bold",
    )
    ax.text(3.42, len(df) - 0.15, "OR0.1 [95% CI]", ha="left", va="bottom", fontsize=11.2, weight="bold")

    handles = [
        mpl.lines.Line2D([0], [0], marker="o", color="none", markerfacecolor=colors["MobileSAM"], markeredgecolor="white", label="MobileSAM", markersize=7.8),
        mpl.lines.Line2D([0], [0], marker="o", color="none", markerfacecolor=colors["SAM-B"], markeredgecolor="white", label="SAM-B", markersize=7.8),
    ]
    ax.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.03, 0.98), fontsize=11.2)

    ax.tick_params(axis="x", labelsize=12)
    ax.grid(axis="x", color="#EEEEEE", lw=0.85)
    ax.set_axisbelow(True)

    fig.tight_layout()
    fig.savefig(out_base.with_suffix(".png"), dpi=600, bbox_inches="tight")
    fig.savefig(out_base.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(out_base.with_suffix(".svg"), bbox_inches="tight")
    plt.close(fig)


def write_caption(path: Path) -> None:
    caption = """Figure 3. Cluster-robust association between OIS and Dice-defined failure.
The forest plot shows the association between OIS and Dice < 0.7 failure across 12 dataset-model-prompt-family strata. Points indicate OR0.1, defined as the odds ratio for Dice-defined failure per 0.1 increase in OIS, and horizontal lines indicate 95% confidence intervals. The dashed vertical line denotes OR = 1. All logistic regression models were adjusted for standardized perturbation severity and standardized predicted mask area, with image-level cluster-robust standard errors.
"""
    path.write_text(caption, encoding="utf-8")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    SOURCE_DATA.mkdir(parents=True, exist_ok=True)
    df = build_dataframe()
    df.to_csv(SOURCE_DATA / "figure3_ois_failure_forest_data.csv", index=False)
    plot_forest(df, OUT / "fig3_ois_failure_forest")
    write_caption(OUT / "fig3_caption.md")
    print(OUT)


if __name__ == "__main__":
    main()
