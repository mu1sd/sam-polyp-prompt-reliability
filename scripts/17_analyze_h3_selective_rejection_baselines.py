import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

COVERAGES = [0.9, 0.8, 0.7, 0.6]


def strategy_scores(df, seed=42):
    rng = np.random.default_rng(seed)
    out = df.copy()
    out["uncertainty_rejection"] = out["uncertainty_proxy"]
    out["severity_rejection"] = out["severity_score"]
    out["predicted_mask_area_high_rejection"] = out["predicted_mask_area"]
    out["predicted_mask_area_low_rejection"] = -out["predicted_mask_area"]
    out["area_instability_rejection"] = out["area_instability"]
    out["oracle_dice_rejection"] = -out["family_mean_dice"]
    out["random_rejection"] = rng.random(len(out))
    return out


def retained_metrics(g, score_col, coverage):
    ordered = g.sort_values(score_col, ascending=True)
    n_keep = max(1, int(np.ceil(len(ordered) * coverage)))
    kept = ordered.iloc[:n_keep]
    all_dice = float(g["family_mean_dice"].mean())
    all_fail = float((g["family_mean_dice"] < 0.7).mean())
    return {
        "n_total": int(len(g)),
        "n_retained": int(len(kept)),
        "retained_dice": float(kept["family_mean_dice"].mean()),
        "retained_failure_rate": float((kept["family_mean_dice"] < 0.7).mean()),
        "dice_improvement_over_retain_all": float(kept["family_mean_dice"].mean() - all_dice),
        "failure_reduction_over_retain_all": float(all_fail - (kept["family_mean_dice"] < 0.7).mean()),
    }


def choose_area_direction(g):
    hi = retained_metrics(g, "predicted_mask_area_high_rejection", 0.7)
    lo = retained_metrics(g, "predicted_mask_area_low_rejection", 0.7)
    return "predicted_mask_area_high_rejection" if hi["retained_dice"] >= lo["retained_dice"] else "predicted_mask_area_low_rejection"


def random_summary(g, coverage, repeats=100, seed=42):
    vals = []
    for i in range(repeats):
        tmp = g.copy()
        rng = np.random.default_rng(seed + i)
        tmp["random_rejection"] = rng.random(len(tmp))
        vals.append(retained_metrics(tmp, "random_rejection", coverage))
    df = pd.DataFrame(vals)
    out = {f"{c}_mean": float(df[c].mean()) for c in df.columns if c.startswith(("retained", "dice_", "failure_"))}
    out.update({f"{c}_std": float(df[c].std()) for c in df.columns if c.startswith(("retained", "dice_", "failure_"))})
    out["n_total"] = int(vals[0]["n_total"]) if vals else 0
    out["n_retained"] = int(vals[0]["n_retained"]) if vals else 0
    return out


def analyze(df, repeats=100, seed=42):
    df = strategy_scores(df, seed=seed)
    rows = []
    for (model, family), g in df.groupby(["model", "prompt_family"]):
        area_col = choose_area_direction(g)
        strategies = {
            "uncertainty": "uncertainty_rejection",
            "severity": "severity_rejection",
            "predicted_mask_area_auto": area_col,
            "area_instability": "area_instability_rejection",
            "oracle_dice_upper_bound": "oracle_dice_rejection",
        }
        for coverage in COVERAGES:
            rand = random_summary(g, coverage, repeats=repeats, seed=seed)
            rows.append(
                {
                    "model": model,
                    "prompt_family": family,
                    "strategy": "random",
                    "coverage": coverage,
                    "oracle": False,
                    "area_direction": "",
                    **rand,
                    "retained_dice": rand["retained_dice_mean"],
                    "retained_failure_rate": rand["retained_failure_rate_mean"],
                    "dice_improvement_over_retain_all": rand["dice_improvement_over_retain_all_mean"],
                    "failure_reduction_over_retain_all": rand["failure_reduction_over_retain_all_mean"],
                }
            )
            for name, col in strategies.items():
                m = retained_metrics(g, col, coverage)
                rows.append(
                    {
                        "model": model,
                        "prompt_family": family,
                        "strategy": name,
                        "coverage": coverage,
                        "oracle": name.startswith("oracle"),
                        "area_direction": area_col if name == "predicted_mask_area_auto" else "",
                        **m,
                    }
                )
    out = pd.DataFrame(rows)
    for (model, family, coverage), idx in out.groupby(["model", "prompt_family", "coverage"]).groups.items():
        sub = out.loc[idx]
        rand = sub[sub["strategy"] == "random"]["retained_dice"].iloc[0]
        oracle = sub[sub["strategy"] == "oracle_dice_upper_bound"]["retained_dice"].iloc[0]
        out.loc[idx, "improvement_over_random"] = out.loc[idx, "retained_dice"] - rand
        out.loc[idx, "distance_to_oracle"] = oracle - out.loc[idx, "retained_dice"]
    return out


def status_from_table(tab):
    verdicts = []
    for (model, family), g in tab.groupby(["model", "prompt_family"]):
        u = g[(g["strategy"] == "uncertainty") & (g["coverage"].isin([0.8, 0.7]))]
        if not len(u):
            continue
        better_random = (u["improvement_over_random"] > 0).mean() >= 0.5
        better_baselines = []
        for cov in [0.8, 0.7]:
            sub = g[g["coverage"] == cov]
            u_dice = sub[sub["strategy"] == "uncertainty"]["retained_dice"].iloc[0]
            non_oracle = sub[~sub["strategy"].isin(["uncertainty", "random", "oracle_dice_upper_bound"])]
            better_baselines.append(bool(len(non_oracle) and u_dice >= non_oracle["retained_dice"].max() - 0.01))
        if better_random and any(better_baselines):
            verdicts.append("supported")
        elif better_random:
            verdicts.append("weakly_supported")
        else:
            verdicts.append("not_supported")
    if any(v == "supported" for v in verdicts):
        return "supported"
    if any(v == "weakly_supported" for v in verdicts):
        return "weakly_supported"
    return "not_supported"


def make_figures(tab, out_dir):
    for y, fname, ylabel in [
        ("retained_dice", "figure_retained_dice_vs_coverage.png", "Retained Dice"),
        ("retained_failure_rate", "figure_failure_rate_vs_coverage.png", "Retained failure rate"),
    ]:
        plt.figure(figsize=(8, 5))
        for (model, family, strategy), g in tab.groupby(["model", "prompt_family", "strategy"]):
            if strategy not in ["uncertainty", "random", "severity", "predicted_mask_area_auto", "oracle_dice_upper_bound"]:
                continue
            g = g.sort_values("coverage")
            plt.plot(g["coverage"], g[y], marker="o", label=f"{model}-{family}-{strategy}")
        plt.xlabel("Coverage")
        plt.ylabel(ylabel)
        plt.legend(fontsize=6)
        plt.tight_layout()
        plt.savefig(out_dir / fname, dpi=180)
        plt.close()

    plt.figure(figsize=(8, 5))
    for (model, family, strategy), g in tab.groupby(["model", "prompt_family", "strategy"]):
        if strategy not in ["uncertainty", "random", "oracle_dice_upper_bound"]:
            continue
        g = g.sort_values("coverage")
        plt.plot(g["coverage"], 1 - g["retained_dice"], marker="o", label=f"{model}-{family}-{strategy}")
    plt.xlabel("Coverage")
    plt.ylabel("Risk = 1 - retained Dice")
    plt.legend(fontsize=7)
    plt.tight_layout()
    plt.savefig(out_dir / "figure_risk_coverage_curve.png", dpi=180)
    plt.savefig(out_dir / "figure_uncertainty_vs_random_vs_oracle.png", dpi=180)
    plt.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--h2_image_level_csv", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--random_repeats", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(args.h2_image_level_csv)
    tab = analyze(df, repeats=args.random_repeats, seed=args.seed)
    tab.to_csv(out_dir / "h3_rejection_baselines.csv", index=False)
    tab.to_csv(out_dir / "h3_selective_rejection_curve.csv", index=False)
    make_figures(tab, out_dir)
    status = status_from_table(tab)
    lines = [
        "# H3 Selective Rejection Baseline Summary",
        "",
        f"H3 status: **{status}**",
        "",
        "Strategies compared: uncertainty, random, severity, predicted mask area, area instability, and oracle Dice upper bound.",
        "",
        "Oracle Dice rejection is marked `oracle=true` and is not a deployable method.",
        "",
        "## Files",
        "- `h3_rejection_baselines.csv`",
        "- `figure_risk_coverage_curve.png`",
        "- `figure_retained_dice_vs_coverage.png`",
        "- `figure_failure_rate_vs_coverage.png`",
        "- `figure_uncertainty_vs_random_vs_oracle.png`",
    ]
    (out_dir / "h3_selective_rejection_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"H3 status: {status}")


if __name__ == "__main__":
    main()
