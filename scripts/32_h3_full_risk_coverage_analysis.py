import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import _bootstrap  # noqa: F401

from experiments.scripts.stage_q_common import bh_fdr, ensure_dir, load_h2_with_ois


COVERAGES = [1.0, 0.9, 0.8, 0.7, 0.6, 0.5]


def retained(g, score_col, coverage):
    if coverage >= 1:
        kept = g
    else:
        kept = g.sort_values(score_col, ascending=True).iloc[: max(1, int(np.ceil(len(g) * coverage)))]
    all_dice = g["family_mean_dice"].mean()
    all_fail = (g["family_mean_dice"] < 0.7).mean()
    kd = kept["family_mean_dice"].mean()
    kf = (kept["family_mean_dice"] < 0.7).mean()
    return {
        "n_total": int(len(g)),
        "n_retained": int(len(kept)),
        "retained_dice": float(kd),
        "retained_failure_rate": float(kf),
        "failure_reduction_vs_retain_all": float(all_fail - kf),
        "dice_improvement_vs_retain_all": float(kd - all_dice),
    }


def random_retained(g, coverage, repeats=100, seed=42):
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(repeats):
        tmp = g.copy()
        tmp["random"] = rng.random(len(tmp))
        vals.append(retained(tmp, "random", coverage))
    tab = pd.DataFrame(vals)
    out = {c: float(tab[c].mean()) for c in ["retained_dice", "retained_failure_rate", "failure_reduction_vs_retain_all", "dice_improvement_vs_retain_all"]}
    out["retained_dice_std"] = float(tab["retained_dice"].std(ddof=0))
    out["retained_failure_rate_std"] = float(tab["retained_failure_rate"].std(ddof=0))
    out["n_total"] = int(vals[0]["n_total"])
    out["n_retained"] = int(vals[0]["n_retained"])
    return out, tab


def analyze_dataset(dataset):
    df = load_h2_with_ois(dataset)
    df["severity"] = df["severity_score"]
    df["predicted_area_low"] = -df["predicted_mask_area"]
    df["predicted_area_high"] = df["predicted_mask_area"]
    df["oracle_dice"] = -df["family_mean_dice"]
    rows, random_tabs = [], []
    strategies = {
        "OIS": "OIS_pairwise_dice",
        "severity": "severity",
        "predicted_area_low": "predicted_area_low",
        "predicted_area_high": "predicted_area_high",
        "area_instability": "area_instability",
        "oracle_dice": "oracle_dice",
    }
    for (model, family), g in df.groupby(["model", "prompt_family"]):
        for cov in COVERAGES:
            if cov == 1.0:
                base = retained(g, "OIS_pairwise_dice", cov)
                rows.append({"dataset": dataset, "model": model, "prompt_family": family, "coverage": cov, "strategy": "retain_all", "oracle": False, **base})
                continue
            rand, rand_tab = random_retained(g, cov)
            random_tabs.append(rand_tab.assign(dataset=dataset, model=model, prompt_family=family, coverage=cov))
            rows.append({"dataset": dataset, "model": model, "prompt_family": family, "coverage": cov, "strategy": "random", "oracle": False, **rand})
            for name, col in strategies.items():
                rows.append({"dataset": dataset, "model": model, "prompt_family": family, "coverage": cov, "strategy": name, "oracle": name == "oracle_dice", **retained(g, col, cov)})
    out = pd.DataFrame(rows)
    for idx, g in out[out["coverage"] < 1].groupby(["dataset", "model", "prompt_family", "coverage"]):
        rand = float(g[g["strategy"] == "random"]["retained_dice"].iloc[0])
        oracle = float(g[g["strategy"] == "oracle_dice"]["retained_dice"].iloc[0])
        ix = g.index
        out.loc[ix, "improvement_over_random"] = out.loc[ix, "retained_dice"] - rand
        out.loc[ix, "distance_to_oracle"] = oracle - out.loc[ix, "retained_dice"]
        ois = float(g[g["strategy"] == "OIS"]["retained_dice"].iloc[0])
        if random_tabs:
            rt = pd.concat(random_tabs, ignore_index=True)
            rr = rt[(rt["dataset"] == idx[0]) & (rt["model"] == idx[1]) & (rt["prompt_family"] == idx[2]) & (rt["coverage"] == idx[3])]
            p = float((np.sum(rr["retained_dice"] >= ois) + 1) / (len(rr) + 1)) if len(rr) else np.nan
        else:
            p = np.nan
        out.loc[(out["dataset"] == idx[0]) & (out["model"] == idx[1]) & (out["prompt_family"] == idx[2]) & (out["coverage"] == idx[3]) & (out["strategy"] == "OIS"), "p_random_ge_ois"] = p
    out["p_random_ge_ois_fdr"] = bh_fdr(out["p_random_ge_ois"])
    return out


def aurc(tab):
    rows = []
    for keys, g in tab.groupby(["dataset", "model", "prompt_family", "strategy"]):
        gg = g.sort_values("coverage")
        risk = 1 - gg["retained_dice"].values
        cov = gg["coverage"].values
        area = float(np.trapz(risk, cov))
        oracle = tab[(tab["dataset"] == keys[0]) & (tab["model"] == keys[1]) & (tab["prompt_family"] == keys[2]) & (tab["strategy"] == "oracle_dice")].sort_values("coverage")
        oracle_area = float(np.trapz(1 - oracle["retained_dice"].values, oracle["coverage"].values)) if len(oracle) else np.nan
        rows.append({**dict(zip(["dataset", "model", "prompt_family", "strategy"], keys)), "AURC": area, "E_AURC": area - oracle_area if not np.isnan(oracle_area) else np.nan})
    return pd.DataFrame(rows)


def make_figures(tab, out):
    for y, fname, ylabel in [
        ("retained_dice", "figure_h3_retained_dice_vs_coverage.png", "Retained Dice"),
        ("retained_failure_rate", "figure_h3_failure_rate_vs_coverage.png", "Retained failure rate"),
    ]:
        plt.figure(figsize=(8, 5))
        for (dataset, strategy), g in tab[tab["strategy"].isin(["OIS", "random", "severity", "oracle_dice"])].groupby(["dataset", "strategy"]):
            gg = g.groupby("coverage")[y].mean().reset_index().sort_values("coverage")
            plt.plot(gg["coverage"], gg[y], marker="o", label=f"{dataset}-{strategy}")
        plt.xlabel("Coverage")
        plt.ylabel(ylabel)
        plt.legend(fontsize=7)
        plt.tight_layout()
        plt.savefig(out / fname, dpi=220)
        plt.close()
    plt.figure(figsize=(8, 5))
    for (dataset, strategy), g in tab[tab["strategy"].isin(["OIS", "random", "oracle_dice"])].groupby(["dataset", "strategy"]):
        gg = g.groupby("coverage")["retained_dice"].mean().reset_index().sort_values("coverage")
        plt.plot(gg["coverage"], 1 - gg["retained_dice"], marker="o", label=f"{dataset}-{strategy}")
    plt.xlabel("Coverage")
    plt.ylabel("Risk = 1 - retained Dice")
    plt.legend(fontsize=7)
    plt.tight_layout()
    plt.savefig(out / "figure_h3_risk_coverage_curve.png", dpi=220)
    plt.close()
    og = tab[(tab["strategy"].isin(["OIS", "oracle_dice"])) & (tab["coverage"] < 1)]
    pivot = og.pivot_table(index=["dataset", "model", "prompt_family", "coverage"], columns="strategy", values="retained_dice").reset_index()
    pivot["oracle_gap"] = pivot["oracle_dice"] - pivot["OIS"]
    plt.figure(figsize=(7, 4))
    labels = pivot["dataset"] + "-" + pivot["coverage"].astype(str)
    plt.bar(labels, pivot["oracle_gap"], color="#E45756")
    plt.xticks(rotation=70, ha="right", fontsize=7)
    plt.ylabel("Oracle Dice - OIS retained Dice")
    plt.tight_layout()
    plt.savefig(out / "figure_h3_oracle_gap.png", dpi=220)
    plt.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output_dir", default="experiments/results/stage_q_significance/h3")
    args = parser.parse_args()
    out = ensure_dir(args.output_dir)
    tab = pd.concat([analyze_dataset("kvasir"), analyze_dataset("cvc")], ignore_index=True)
    tab.to_csv(out / "h3_full_risk_coverage_table.csv", index=False)
    aur = aurc(tab)
    aur.to_csv(out / "h3_aurc_eaurc.csv", index=False)
    pvals = tab[(tab["strategy"] == "OIS") & (tab["coverage"] < 1)][["dataset", "model", "prompt_family", "coverage", "p_random_ge_ois", "p_random_ge_ois_fdr", "improvement_over_random"]]
    pvals.to_csv(out / "h3_uncertainty_vs_random_pvalues.csv", index=False)
    tab.to_csv(out / "h3_strategy_comparison.csv", index=False)
    make_figures(tab, out)
    sig = pvals["p_random_ge_ois_fdr"].dropna()
    text = "# H3 Full Risk-Coverage Summary\n\n"
    text += "Full risk-coverage curves were computed at coverage levels 1.0, 0.9, 0.8, 0.7, 0.6, and 0.5. OIS is selective rejection only and does not correct masks.\n\n"
    text += f"OIS-vs-random FDR p-value range: {sig.min():.6g} to {sig.max():.6g}.\n" if len(sig) else "OIS-vs-random p-values were not evaluable.\n"
    (out / "h3_risk_coverage_summary.md").write_text(text, encoding="utf-8")
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
