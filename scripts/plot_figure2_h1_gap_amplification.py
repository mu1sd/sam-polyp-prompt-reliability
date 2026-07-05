from __future__ import annotations

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "figures"
SOURCE_DATA = ROOT / "results" / "source_data"

DATA = [
    ("Kvasir-SEG", 0.0485, 0.0859, 0.0374, 0.0287, 0.0460, 0.0001, 1000),
    ("CVC-ClinicDB", 0.0166, 0.0584, 0.0419, 0.0327, 0.0510, 0.0001, 612),
    ("CVC-ColonDB", 0.0167, 0.0322, 0.0155, 0.0032, 0.0284, 0.0087, 380),
]


def set_style() -> None:
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
            "font.size": 11,
            "axes.spines.right": False,
            "axes.spines.top": False,
            "axes.linewidth": 1.25,
            "xtick.major.width": 1.15,
            "ytick.major.width": 1.15,
            "xtick.major.size": 4.5,
            "ytick.major.size": 4.5,
            "legend.frameon": False,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
        }
    )


def build_dataframe() -> pd.DataFrame:
    return pd.DataFrame(
        DATA,
        columns=["dataset", "clean_gap", "perturbed_gap", "gap_delta", "ci_low", "ci_high", "p_value", "n"],
    )


def plot(df: pd.DataFrame, out_base: Path) -> None:
    set_style()
    colors = {
        "clean": "#5B8DB8",
        "perturbed": "#C65F3B",
        "delta": "#333333",
        "line": "#9A9A9A",
    }

    fig, axes = plt.subplots(1, 2, figsize=(7.8, 3.2), dpi=600, gridspec_kw={"width_ratios": [1.15, 1.0]})
    ax = axes[0]
    x_clean, x_pert = 0, 1
    jitter = [-0.035, 0.0, 0.035]
    for j, (_, row) in enumerate(df.iterrows()):
        x0 = x_clean + jitter[j]
        x1 = x_pert + jitter[j]
        ax.plot(
            [x0, x1],
            [row["clean_gap"], row["perturbed_gap"]],
            color=colors["line"],
            lw=2.0,
            alpha=0.95,
            zorder=1,
        )
        ax.scatter(x0, row["clean_gap"], s=54, color=colors["clean"], edgecolor="white", linewidth=1.1, zorder=3)
        ax.scatter(x1, row["perturbed_gap"], s=54, color=colors["perturbed"], edgecolor="white", linewidth=1.1, zorder=3)
        ax.text(x1 + 0.055, row["perturbed_gap"], row["dataset"].replace("CVC-", ""), va="center", fontsize=9.6)

    ax.set_xlim(-0.28, 1.45)
    ax.set_ylim(0.0, 0.10)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["Clean", "Perturbed"], fontsize=10.8)
    ax.set_ylabel("MobileSAM - SAM-B Dice gap", fontsize=11.2)
    ax.set_title("A  Clean-to-perturbed gap", loc="left", fontsize=11.8, fontweight="bold")
    ax.grid(axis="y", color="#E8E8E8", lw=0.8)
    ax.tick_params(axis="both", labelsize=10.4)

    ax = axes[1]
    y = list(range(len(df)))[::-1]
    xerr = [
        df["gap_delta"].to_numpy() - df["ci_low"].to_numpy(),
        df["ci_high"].to_numpy() - df["gap_delta"].to_numpy(),
    ]
    ax.errorbar(
        df["gap_delta"],
        y,
        xerr=xerr,
        fmt="o",
        markersize=7.2,
        color=colors["delta"],
        ecolor=colors["delta"],
        elinewidth=2.2,
        capsize=4.5,
        capthick=2.0,
        markeredgecolor="white",
        markeredgewidth=1.0,
        zorder=3,
    )
    ax.axvline(0, color="#777777", lw=1.35, linestyle=(0, (4, 3)), zorder=1)
    ax.set_yticks(y)
    ax.set_yticklabels(df["dataset"], fontsize=10.2)
    ax.set_xlim(-0.005, 0.070)
    ax.set_xlabel("Gap delta with 95% CI", fontsize=11.2)
    ax.set_title("B  Gap amplification", loc="left", fontsize=11.8, fontweight="bold")
    ax.grid(axis="x", color="#E8E8E8", lw=0.8)
    ax.tick_params(axis="both", labelsize=10.2)
    label_x = 0.057
    for yy, p in zip(y, df["p_value"]):
        label = "p=0.0001" if p <= 0.0001 else f"p={p:.4f}"
        ax.text(label_x, yy, label, va="center", ha="left", fontsize=9.3, color="#333333")

    fig.tight_layout(w_pad=2.0)
    fig.savefig(out_base.with_suffix(".png"), dpi=600, bbox_inches="tight")
    fig.savefig(out_base.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(out_base.with_suffix(".svg"), bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    SOURCE_DATA.mkdir(parents=True, exist_ok=True)
    df = build_dataframe()
    df.to_csv(SOURCE_DATA / "figure2_h1_gap_amplification_data.csv", index=False)
    plot(df, OUT / "fig2_h1_gap_amplification")
    print(OUT)


if __name__ == "__main__":
    main()
