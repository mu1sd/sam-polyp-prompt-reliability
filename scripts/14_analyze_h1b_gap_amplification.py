import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import _bootstrap  # noqa: F401

EPS = 1e-8


def load_metrics(path, model_name):
    df = pd.read_csv(path)
    df = df[(df["success"] == True) & df["dice"].notna()].copy()
    df["model"] = model_name
    df["stress_only"] = df["stress_only"].fillna(False).astype(bool)
    return df


def is_primary_perturbed(df):
    fam = df["prompt_family"].isin(["box_shift", "box_scale"])
    nonstress = ~df["stress_only"]
    not_identity_scale = ~((df["prompt_family"] == "box_scale") & (df["scale"].fillna(-999).astype(float) == 1.0))
    return fam & nonstress & not_identity_scale


def mean_dice(df, selector):
    sub = df[selector]
    return float(sub["dice"].mean()) if len(sub) else np.nan


def paired_diffs(mobile, sam):
    cols = ["image_id", "prompt_type", "prompt_family", "dice", "stress_only", "scale"]
    m = mobile[cols].rename(columns={"dice": "dice_mobilesam"})
    s = sam[cols].rename(columns={"dice": "dice_sam"})
    merged = m.merge(s, on=["image_id", "prompt_type", "prompt_family"], suffixes=("_m", "_s"))
    merged["diff"] = merged["dice_mobilesam"] - merged["dice_sam"]
    merged["is_clean"] = merged["prompt_family"] == "ideal_box"
    merged["is_perturbed_primary"] = is_primary_perturbed(
        pd.DataFrame(
            {
                "prompt_family": merged["prompt_family"],
                "stress_only": merged["stress_only_m"],
                "scale": merged["scale_m"],
            }
        )
    )
    return merged


def image_level_table(mobile, sam):
    clean_m = mobile[mobile["prompt_family"] == "ideal_box"].groupby("image_id")["dice"].mean()
    clean_s = sam[sam["prompt_family"] == "ideal_box"].groupby("image_id")["dice"].mean()
    pert_m = mobile[is_primary_perturbed(mobile)].groupby("image_id")["dice"].mean()
    pert_s = sam[is_primary_perturbed(sam)].groupby("image_id")["dice"].mean()
    out = pd.concat(
        [
            clean_m.rename("mobilesam_clean"),
            clean_s.rename("sam_clean"),
            pert_m.rename("mobilesam_perturbed"),
            pert_s.rename("sam_perturbed"),
        ],
        axis=1,
        join="inner",
    ).reset_index()
    out["clean_diff"] = out["mobilesam_clean"] - out["sam_clean"]
    out["perturbed_diff"] = out["mobilesam_perturbed"] - out["sam_perturbed"]
    return out


def summarize_from_image_table(img):
    clean_gap = float(img["clean_diff"].mean())
    perturbed_gap = float(img["perturbed_diff"].mean())
    gap_delta = perturbed_gap - clean_gap
    gap_ratio = perturbed_gap / (clean_gap + EPS)
    return {
        "n_images": int(len(img)),
        "mobilesam_clean_dice": float(img["mobilesam_clean"].mean()),
        "sam_clean_dice": float(img["sam_clean"].mean()),
        "clean_gap": clean_gap,
        "mobilesam_perturbed_dice": float(img["mobilesam_perturbed"].mean()),
        "sam_perturbed_dice": float(img["sam_perturbed"].mean()),
        "perturbed_gap": perturbed_gap,
        "gap_delta": gap_delta,
        "gap_ratio": gap_ratio,
    }


def bootstrap_ci(img, n_boot=1000, seed=42):
    rng = np.random.default_rng(seed)
    vals = []
    n = len(img)
    for _ in range(int(n_boot)):
        idx = rng.integers(0, n, size=n)
        sub = img.iloc[idx]
        vals.append(summarize_from_image_table(sub))
    rows = []
    for metric in ["clean_gap", "perturbed_gap", "gap_delta", "gap_ratio"]:
        arr = np.asarray([v[metric] for v in vals], dtype=float)
        rows.append(
            {
                "metric": metric,
                "ci_low": float(np.nanpercentile(arr, 2.5)),
                "ci_high": float(np.nanpercentile(arr, 97.5)),
                "bootstrap_n": int(n_boot),
            }
        )
    return pd.DataFrame(rows)


def h1b_status(summary, ci):
    delta_low = float(ci[ci["metric"] == "gap_delta"]["ci_low"].iloc[0])
    ratio = summary["gap_ratio"]
    delta = summary["gap_delta"]
    if summary["perturbed_gap"] > summary["clean_gap"] and delta_low > 0:
        return "supported"
    if ratio >= 1.5 and delta > 0:
        return "supported"
    if ratio >= 1.2 and delta > 0:
        return "weakly_supported"
    return "not_supported"


def save_figures(out_dir, img, paired, summary):
    plt.figure(figsize=(5, 4))
    plt.bar(["Clean gap", "Perturbed gap"], [summary["clean_gap"], summary["perturbed_gap"]], color=["#4C78A8", "#F58518"])
    plt.ylabel("MobileSAM Dice - SAM Dice")
    plt.title("Clean vs perturbed gap")
    plt.tight_layout()
    plt.savefig(out_dir / "figure_clean_vs_perturbed_gap.png", dpi=180)
    plt.close()

    plt.figure(figsize=(6, 4))
    data = [img["clean_diff"].dropna(), img["perturbed_diff"].dropna()]
    plt.boxplot(data, labels=["Ideal", "Perturbed"])
    plt.axhline(0, color="black", linewidth=0.8)
    plt.ylabel("Paired image-level Dice difference")
    plt.title("MobileSAM - SAM paired differences")
    plt.tight_layout()
    plt.savefig(out_dir / "figure_paired_diff_distribution.png", dpi=180)
    plt.close()

    plt.figure(figsize=(5, 4))
    plt.bar(["Gap ratio"], [summary["gap_ratio"]], color="#54A24B")
    plt.axhline(1.0, color="black", linewidth=0.8)
    plt.ylabel("Perturbed gap / clean gap")
    plt.title("Gap amplification ratio")
    plt.tight_layout()
    plt.savefig(out_dir / "figure_gap_amplification_by_sample_size.png", dpi=180)
    plt.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--metrics_mobilesam", required=True)
    parser.add_argument("--metrics_sam", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--bootstrap", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    mobile = load_metrics(args.metrics_mobilesam, "mobilesam")
    sam = load_metrics(args.metrics_sam, "sam")
    paired = paired_diffs(mobile, sam)
    img = image_level_table(mobile, sam)
    summary = summarize_from_image_table(img)
    ci = bootstrap_ci(img, n_boot=args.bootstrap, seed=args.seed)
    status = h1b_status(summary, ci)
    summary["h1b_status"] = status
    summary["bootstrap_n"] = int(args.bootstrap)

    paired_summary = []
    for label, sub in [("ideal_box", paired[paired["is_clean"]]), ("perturbed_primary", paired[paired["is_perturbed_primary"]])]:
        paired_summary.append(
            {
                "comparison": label,
                "n_pairs": int(len(sub)),
                "diff_mean": float(sub["diff"].mean()) if len(sub) else np.nan,
                "diff_median": float(sub["diff"].median()) if len(sub) else np.nan,
                "mobilesam_win_rate": float((sub["diff"] > 0).mean()) if len(sub) else np.nan,
                "sam_win_rate": float((sub["diff"] < 0).mean()) if len(sub) else np.nan,
                "tie_rate": float((sub["diff"] == 0).mean()) if len(sub) else np.nan,
            }
        )
    paired_summary = pd.DataFrame(paired_summary)

    pd.DataFrame([summary]).to_csv(out_dir / "h1b_gap_amplification.csv", index=False)
    paired_summary.to_csv(out_dir / "h1b_paired_comparison.csv", index=False)
    ci.to_csv(out_dir / "h1b_bootstrap_ci.csv", index=False)
    img.to_csv(out_dir / "h1b_image_level_values.csv", index=False)
    save_figures(out_dir, img, paired, summary)

    lines = [
        "# H1b Gap Amplification Summary",
        "",
        f"H1b status: **{status}**",
        "",
        f"- n_images: {summary['n_images']}",
        f"- MobileSAM clean Dice: {summary['mobilesam_clean_dice']:.4f}",
        f"- SAM clean Dice: {summary['sam_clean_dice']:.4f}",
        f"- clean gap: {summary['clean_gap']:.4f}",
        f"- MobileSAM perturbed Dice: {summary['mobilesam_perturbed_dice']:.4f}",
        f"- SAM perturbed Dice: {summary['sam_perturbed_dice']:.4f}",
        f"- perturbed gap: {summary['perturbed_gap']:.4f}",
        f"- gap delta: {summary['gap_delta']:.4f}",
        f"- gap ratio: {summary['gap_ratio']:.4f}",
        "",
        "## Bootstrap CI",
    ]
    for _, r in ci.iterrows():
        lines.append(f"- {r['metric']}: [{r['ci_low']:.4f}, {r['ci_high']:.4f}]")
    lines += [
        "",
        "## Interpretation",
        "H1b tests whether clean-prompt Dice underestimates the magnitude of SAM-vs-MobileSAM separation under perturbed box prompts. Ranking inversion is not required for H1b.",
    ]
    (out_dir / "h1b_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"H1b status: {status}")
    print(pd.DataFrame([summary]).to_string(index=False))


if __name__ == "__main__":
    main()
