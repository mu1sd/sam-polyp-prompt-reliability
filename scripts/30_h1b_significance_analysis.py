import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import _bootstrap  # noqa: F401

from experiments.scripts.stage_q_common import bh_fdr, ci, ensure_dir, h1b_image_table, load_metric, successful_metrics


def permutation_p(delta, n_perm=10000, seed=42):
    rng = np.random.default_rng(seed)
    x = np.asarray(delta, dtype=float)
    observed = x.mean()
    signs = rng.choice([-1, 1], size=(n_perm, len(x)))
    null = (signs * x).mean(axis=1)
    return float((np.sum(null >= observed) + 1) / (n_perm + 1))


def h1b_dataset(dataset, n_boot=1000, seed=42):
    tab = h1b_image_table(dataset)
    rng = np.random.default_rng(seed)
    boots = []
    n = len(tab)
    for i in range(n_boot):
        idx = rng.integers(0, n, n)
        b = tab.iloc[idx]
        clean_gap = b["clean_gap"].mean()
        pert_gap = b["perturbed_gap"].mean()
        boots.append(
            {
                "dataset": dataset,
                "iteration": i,
                "clean_gap": clean_gap,
                "perturbed_gap": pert_gap,
                "gap_delta": pert_gap - clean_gap,
                "gap_ratio": pert_gap / clean_gap if clean_gap != 0 else np.nan,
            }
        )
    boot = pd.DataFrame(boots)
    clean_gap = tab["clean_gap"].mean()
    pert_gap = tab["perturbed_gap"].mean()
    gap_delta = tab["gap_delta"].mean()
    gap_ratio = pert_gap / clean_gap if clean_gap != 0 else np.nan
    p_perm = permutation_p(tab["gap_delta"], seed=seed)
    try:
        from scipy.stats import wilcoxon

        p_wilcoxon = float(wilcoxon(tab["perturbed_gap"], tab["clean_gap"], alternative="greater").pvalue)
    except Exception:
        p_wilcoxon = np.nan
    row = {
        "dataset": dataset,
        "n_images": n,
        "clean_gap": clean_gap,
        "clean_gap_ci_low": ci(boot["clean_gap"])[0],
        "clean_gap_ci_high": ci(boot["clean_gap"])[1],
        "perturbed_gap": pert_gap,
        "perturbed_gap_ci_low": ci(boot["perturbed_gap"])[0],
        "perturbed_gap_ci_high": ci(boot["perturbed_gap"])[1],
        "gap_delta": gap_delta,
        "gap_delta_ci_low": ci(boot["gap_delta"])[0],
        "gap_delta_ci_high": ci(boot["gap_delta"])[1],
        "gap_ratio": gap_ratio,
        "gap_ratio_ci_low": ci(boot["gap_ratio"])[0],
        "gap_ratio_ci_high": ci(boot["gap_ratio"])[1],
        "permutation_p_one_sided": p_perm,
        "wilcoxon_p_one_sided": p_wilcoxon,
        "bootstrap_iterations": n_boot,
    }
    return row, boot


def severity_rows(dataset, seed=42):
    m = successful_metrics(load_metric(dataset, "mobilesam"))
    s = successful_metrics(load_metric(dataset, "sam_b"))
    rows = []
    for family, col, levels in [
        ("box_shift", "rho", [0.05, 0.10, 0.20, 0.30]),
        ("box_scale", "scale", [0.8, 1.0, 1.2, 1.5]),
    ]:
        for level in levels:
            mg = m[(m["prompt_family"] == family) & (pd.to_numeric(m[col], errors="coerce").round(2) == round(level, 2))]
            sg = s[(s["prompt_family"] == family) & (pd.to_numeric(s[col], errors="coerce").round(2) == round(level, 2))]
            pair = mg.groupby("image_id")["dice"].mean().to_frame("mobilesam").join(sg.groupby("image_id")["dice"].mean().to_frame("sam_b"), how="inner")
            if pair.empty:
                continue
            diff = pair["mobilesam"] - pair["sam_b"]
            rng = np.random.default_rng(seed)
            boot = [diff.iloc[rng.integers(0, len(diff), len(diff))].mean() for _ in range(1000)]
            try:
                from scipy.stats import wilcoxon

                raw_p = float(wilcoxon(pair["mobilesam"], pair["sam_b"], alternative="greater").pvalue)
            except Exception:
                raw_p = np.nan
            rows.append(
                {
                    "dataset": dataset,
                    "prompt_family": family,
                    "severity": level,
                    "n_images": len(pair),
                    "mobilesam_dice": float(pair["mobilesam"].mean()),
                    "sam_b_dice": float(pair["sam_b"].mean()),
                    "gap": float(diff.mean()),
                    "gap_ci_low": ci(boot)[0],
                    "gap_ci_high": ci(boot)[1],
                    "raw_p": raw_p,
                }
            )
    out = pd.DataFrame(rows)
    out["fdr_p"] = bh_fdr(out["raw_p"]) if len(out) else []
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output_dir", default="experiments/results/stage_q_significance/h1b")
    parser.add_argument("--bootstrap", type=int, default=1000)
    args = parser.parse_args()
    out = ensure_dir(args.output_dir)
    summaries, boots, sev = [], [], []
    for dataset in ["kvasir", "cvc"]:
        row, boot = h1b_dataset(dataset, n_boot=args.bootstrap)
        summaries.append(row)
        boots.append(boot)
        sev.append(severity_rows(dataset))
    summary = pd.DataFrame(summaries)
    summary.to_csv(out / "h1b_effect_size_ci_pvalues.csv", index=False)
    pd.concat(boots, ignore_index=True).to_csv(out / "h1b_image_level_bootstrap.csv", index=False)
    severity = pd.concat(sev, ignore_index=True)
    severity.to_csv(out / "h1b_severity_stratified.csv", index=False)
    plt.figure(figsize=(5.5, 4))
    x = np.arange(len(summary))
    y = summary["gap_delta"].values
    lo = y - summary["gap_delta_ci_low"].values
    hi = summary["gap_delta_ci_high"].values - y
    plt.errorbar(x, y, yerr=[lo, hi], fmt="o", capsize=4)
    plt.axhline(0, color="black", linewidth=1)
    plt.xticks(x, summary["dataset"])
    plt.ylabel("Gap delta: perturbed gap - clean gap")
    plt.tight_layout()
    plt.savefig(out / "figure_h1b_gap_delta_ci.png", dpi=220)
    plt.close()
    plt.figure(figsize=(8, 4))
    labels = severity["dataset"] + "-" + severity["prompt_family"] + "-" + severity["severity"].astype(str)
    plt.bar(labels, severity["gap"], color="#4C78A8")
    plt.xticks(rotation=70, ha="right", fontsize=7)
    plt.ylabel("MobileSAM - SAM-B Dice gap")
    plt.tight_layout()
    plt.savefig(out / "figure_h1b_severity_stratified.png", dpi=220)
    plt.close()
    lines = ["# H1b Significance Summary", ""]
    for _, r in summary.iterrows():
        lines.append(
            f"- {r['dataset']}: gap_delta={r['gap_delta']:.4f} "
            f"95% CI [{r['gap_delta_ci_low']:.4f}, {r['gap_delta_ci_high']:.4f}], "
            f"permutation p={r['permutation_p_one_sided']:.6g}."
        )
    (out / "h1b_significance_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
